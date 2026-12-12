"""
Project Aether V3 — Subprocess-Spawned VRAM Orchestrator

Guarantees 100% VRAM reclamation between pipeline phases via process-level
isolation using multiprocessing.spawn. Each phase runs in a dedicated child
process with its own CUDA context, and all GPU memory is reclaimed by the
OS when the process terminates.

Lifecycle:
    1. Parent spawns child process for each phase
    2. Child loads models, runs inference, serializes results to Pipe
    3. Child exits → OS reclaims all GPU memory (guaranteed)
    4. Parent runs driver-level sanitization (empty_cache + ipc_collect)
    5. Next phase starts with a clean VRAM slate
"""

import gc
import json
import os
import time
import logging
import threading
import urllib.request
import warnings
from contextlib import contextmanager
import multiprocessing as mp
from typing import Optional, Dict, Any, List, Tuple, Set

logger = logging.getLogger("AetherVRAMOrchestrator")

# Hard device-wide VRAM ceiling (R4).
VRAM_BUDGET_MB = 16384
NVML_SAMPLE_INTERVAL_S = 0.1
_TERMINATE_GRACE_S = 5.0


def _configure_model_cache_dirs() -> None:
    """Directs HuggingFace/Torch/XDG/temp caches strictly onto M: (or container bind mounts)."""
    from shared.paths import configure_m_drive_isolation
    configure_m_drive_isolation()


def _vllm_sleep(timeout_s: float = 10.0) -> bool:
    """Puts vllm-brain into level-1 sleep to reclaim VRAM for ASR/Vision/Render."""
    if os.getenv("AETHER_VLLM_PHASE_SLEEP", "1") != "1":
        return False
    base = os.getenv("VLLM_BRAIN_URL", "http://vllm-brain:8000").rstrip("/")
    try:
        req = urllib.request.Request(f"{base}/sleep?level=1", data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            logger.info(f"vllm-brain entered sleep mode (HTTP {resp.status}).")
            return resp.status == 200
    except Exception as e:
        logger.debug(f"vllm-brain sleep skipped: {type(e).__name__}: {e}")
        return False


def _vllm_wake(timeout_s: float = 15.0) -> bool:
    """Wakes vllm-brain prior to Phase 2 multimodal editorial inference."""
    if os.getenv("AETHER_VLLM_PHASE_SLEEP", "1") != "1":
        return False
    base = os.getenv("VLLM_BRAIN_URL", "http://vllm-brain:8000").rstrip("/")
    try:
        req = urllib.request.Request(f"{base}/wake_up", data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            logger.info(f"vllm-brain woken up for VLM inference (HTTP {resp.status}).")
            return resp.status == 200
    except Exception as e:
        logger.debug(f"vllm-brain wake skipped: {type(e).__name__}: {e}")
        return False

# Phase VRAM budget annotations (informational)
PHASE_BUDGETS = {
    'phase1_asr': {
        'description': 'Faster-Whisper distil-large-v3 INT8 + PyAnnote 3.3 + CTC alignment',
        'estimated_gb': 3.5,
    },
    'phase2_vlm_editorial': {
        'description': 'Kornia GPU SceneDet + YOLO11-Pose TRT + VLM Editorial (vLLM sidecar)',
        'estimated_gb': 8.5,
    },
    'phase3_render': {
        'description': 'NVDEC + OSQP Trajectory + GPU Glyph Atlas + NVENC',
        'estimated_gb': 4.2,
    },
}


# ═════════════════════════════════════════════════════════════════════════════
# IN-PROCESS PHASE-SEQUENTIAL VRAM LIFECYCLE CONTEXT MANAGERS
# ═════════════════════════════════════════════════════════════════════════════

class VRAMOrchestrator:
    """Phase-sequential VRAM lifecycle manager.

    Provides context managers that govern model loading/unloading across
    the three pipeline phases. Ensures each phase starts with a clean
    CUDA memory state.
    """

    def __init__(self):
        self._current_phase: Optional[str] = None
        self._phase_history: list = []
        self._registered_objects: list = []

    def _get_gpu_memory_stats(self) -> Dict[str, float]:
        """Returns current GPU memory usage in GB."""
        try:
            import torch
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated() / (1024 ** 3)
                reserved = torch.cuda.memory_reserved() / (1024 ** 3)
                total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                return {
                    'allocated_gb': round(allocated, 2),
                    'reserved_gb': round(reserved, 2),
                    'total_gb': round(total, 2),
                    'free_gb': round(total - allocated, 2),
                }
        except Exception:
            pass
        return {'allocated_gb': 0, 'reserved_gb': 0, 'total_gb': 0, 'free_gb': 0}

    def _purge_vram(self):
        """Aggressively frees all GPU memory."""
        for obj in self._registered_objects:
            try:
                del obj
            except Exception:
                pass
        self._registered_objects.clear()
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass
        gc.collect()

    @contextmanager
    def phase(self, name: str):
        """Context manager for a VRAM lifecycle phase."""
        if self._current_phase is not None:
            raise RuntimeError(
                f"Cannot enter phase '{name}' while phase '{self._current_phase}' is active. "
                f"Phases must be strictly sequential."
            )

        budget = PHASE_BUDGETS.get(name, {})
        desc = budget.get('description', 'Unknown phase')
        est_gb = budget.get('estimated_gb', 0)

        self._current_phase = name
        self._registered_objects.clear()
        phase_start = time.time()

        mem_before = self._get_gpu_memory_stats()
        logger.info(
            f"═══ VRAM Phase '{name}' ENTER ═══ "
            f"({desc}, est. {est_gb:.1f}GB) | "
            f"GPU: {mem_before['allocated_gb']:.2f}GB allocated, "
            f"{mem_before['free_gb']:.2f}GB free"
        )

        ctx = PhaseContext(self)
        try:
            yield ctx
        finally:
            elapsed = time.time() - phase_start
            mem_during = self._get_gpu_memory_stats()
            self._purge_vram()
            mem_after = self._get_gpu_memory_stats()
            freed = mem_during['allocated_gb'] - mem_after['allocated_gb']

            self._phase_history.append({
                'name': name,
                'elapsed_s': round(elapsed, 2),
                'peak_gb': mem_during['allocated_gb'],
                'freed_gb': round(freed, 2),
            })
            self._current_phase = None

    def get_phase_report(self) -> list:
        """Returns a summary of all completed phases."""
        return list(self._phase_history)


class PhaseContext:
    """Helper object yielded by VRAMOrchestrator.phase() context manager."""

    def __init__(self, orchestrator: VRAMOrchestrator):
        self._orchestrator = orchestrator

    def register(self, *objects):
        self._orchestrator._registered_objects.extend(objects)

    @property
    def phase_name(self) -> str:
        return self._orchestrator._current_phase or "unknown"


# ═════════════════════════════════════════════════════════════════════════════
# PROCESS TREE + TELEMETRY HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def _snapshot_descendants(pid: int) -> Set[int]:
    """Returns PIDs of all live descendants of `pid` (empty if unavailable)."""
    try:
        import psutil
        return {c.pid for c in psutil.Process(pid).children(recursive=True)}
    except Exception:
        return set()


def _kill_pids(pids: Set[int], grace_s: float = _TERMINATE_GRACE_S) -> List[int]:
    """Terminates then force-kills the given PIDs. Returns PIDs that survived."""
    if not pids:
        return []
    try:
        import psutil
    except ImportError:
        logger.warning("psutil unavailable; cannot reap descendant processes %s", sorted(pids))
        return sorted(pids)
    procs = []
    for pid in pids:
        try:
            procs.append(psutil.Process(pid))
        except psutil.NoSuchProcess:
            continue
    for p in procs:
        try:
            p.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(procs, timeout=grace_s)
    for p in alive:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    _, still = psutil.wait_procs(alive, timeout=grace_s)
    survivors = [p.pid for p in still]
    if survivors:
        logger.error("Processes survived SIGKILL: %s", survivors)
    return survivors


def _kill_process_tree(proc, extra_pids: Optional[Set[int]] = None) -> None:
    """Kills a multiprocessing.Process and every descendant it spawned."""
    pids = _snapshot_descendants(proc.pid) | set(extra_pids or ())
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=_TERMINATE_GRACE_S)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=_TERMINATE_GRACE_S)
    reaped = _kill_pids(pids)
    if pids:
        logger.info("Reaped %d descendant process(es); survivors=%s", len(pids), reaped)


class PeakVRAMSampler:
    """Background thread sampling device-wide GPU memory via NVML every 100 ms.

    `peak_mb` is None when NVML is unavailable (CPU-only hosts).
    """

    def __init__(self, interval_s: float = NVML_SAMPLE_INTERVAL_S, device_index: int = 0):
        self._interval = interval_s
        self._device_index = device_index
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._nvml = None
        self._handle = None
        self.peak_mb: Optional[float] = None
        self.samples = 0

    def _init_nvml(self) -> bool:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                import pynvml
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self._device_index)
            self._nvml = pynvml
            return True
        except Exception as e:
            logger.debug(f"NVML unavailable: {e}")
            return False

    def _sample(self) -> None:
        used_mb = self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used / (1024 ** 2)
        self.samples += 1
        if self.peak_mb is None or used_mb > self.peak_mb:
            self.peak_mb = used_mb

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._sample()
            except Exception as e:
                logger.debug(f"NVML sample failed: {e}")
            self._stop.wait(self._interval)

    def start(self) -> "PeakVRAMSampler":
        if self._init_nvml():
            self._sample()
            self._thread = threading.Thread(target=self._loop, name="aether-nvml", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> Optional[float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            try:
                self._sample()
            except Exception:
                pass
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
        return self.peak_mb


def _worker_cuda_cleanup() -> None:
    """Child-side GPU teardown before exit: sync, drop caches, collect garbage."""
    gc.collect()
    try:
        import sys
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception as e:
        logging.getLogger("AetherWorkerCleanup").warning(f"CUDA cleanup warning: {e}")
    gc.collect()


class SubprocessPhaseRunner:
    """Manages subprocess lifecycle for a single pipeline phase.

    Handles:
        - Process spawning via an explicit 'spawn' multiprocessing context
        - Result transfer via Pipe
        - Exit code assertion
        - Recursive process-tree teardown (no orphaned ffmpeg / grandchildren)
        - 100 ms NVML peak-VRAM telemetry with a hard 16,384 MB budget check
        - Driver-level VRAM sanitization after process termination
    """

    def __init__(self, phase_name: str, vram_budget_mb: float = VRAM_BUDGET_MB):
        self.phase_name = phase_name
        self.vram_budget_mb = vram_budget_mb
        self._ctx = mp.get_context("spawn")
        self._history: List[Dict[str, Any]] = []

    def run_phase(self, target_func, args: tuple,
                  timeout: float = 1800.0,
                  kwargs: Optional[Dict[str, Any]] = None) -> Any:
        """Runs a phase function in an isolated subprocess.

        Args:
            target_func: The worker function to execute. Must accept
                (*args, result_pipe) as its arguments and write the
                JSON-serializable result to result_pipe.
            args: Arguments to pass to target_func (before the pipe).
            timeout: Maximum time to wait for the process (seconds).

        Returns:
            The deserialized result from the worker.

        Raises:
            RuntimeError: If the subprocess fails, times out, or the
                device-wide peak VRAM exceeds the budget.
        """
        budget = PHASE_BUDGETS.get(self.phase_name, {})
        desc = budget.get('description', 'Unknown')
        est_gb = budget.get('estimated_gb', 0)

        parent_conn, child_conn = self._ctx.Pipe(duplex=False)

        logger.info(
            f"═══ SUBPROCESS PHASE '{self.phase_name}' SPAWN ═══ "
            f"({desc}, est. {est_gb:.1f}GB)"
        )
        phase_start = time.time()
        sampler = PeakVRAMSampler().start()

        proc = self._ctx.Process(
            target=target_func,
            args=(*args, child_conn),
            kwargs=kwargs or {},
            name=f"aether-{self.phase_name}"
        )
        try:
            proc.start()
            child_conn.close()  # Parent doesn't write to child conn
            result = self._await_result(proc, parent_conn, timeout)
        finally:
            parent_conn.close()
            if proc.is_alive() or proc.exitcode is None:
                _kill_process_tree(proc)
            peak_mb = sampler.stop()

        elapsed = time.time() - phase_start

        if proc.exitcode != 0:
            raise RuntimeError(
                f"Phase '{self.phase_name}' subprocess exited with code {proc.exitcode} "
                f"after {elapsed:.1f}s"
            )

        self._sanitize_vram()

        peak_str = f"{peak_mb:.0f}MB" if peak_mb is not None else "n/a"
        self._history.append({
            'phase': self.phase_name,
            'elapsed_s': round(elapsed, 2),
            'exitcode': proc.exitcode,
            'peak_vram_mb': round(peak_mb, 1) if peak_mb is not None else None,
            'nvml_samples': sampler.samples,
        })

        if peak_mb is not None and peak_mb > self.vram_budget_mb:
            raise RuntimeError(
                f"Phase '{self.phase_name}' peak VRAM {peak_mb:.0f}MB exceeded "
                f"budget {self.vram_budget_mb:.0f}MB"
            )

        logger.info(
            f"═══ SUBPROCESS PHASE '{self.phase_name}' COMPLETE ═══ "
            f"(ran {elapsed:.1f}s, exitcode=0, peak VRAM {peak_str}, VRAM sanitized)"
        )
        return result

    def _await_result(self, proc, parent_conn, timeout: float) -> Any:
        """Waits for the worker result, then for exit; reaps the tree on timeout."""
        result = None
        try:
            if parent_conn.poll(timeout):
                result = parent_conn.recv()
            elif proc.is_alive():
                logger.error(f"Phase '{self.phase_name}' timed out after {timeout}s")
                _kill_process_tree(proc)
                raise RuntimeError(f"Phase '{self.phase_name}' timed out after {timeout}s")
        except EOFError:
            logger.warning(f"Phase '{self.phase_name}' pipe closed without sending result")

        # Snapshot descendants while the worker is still our child, so any
        # ffmpeg / helper processes it leaves behind can be reaped after exit.
        lingering = _snapshot_descendants(proc.pid) if proc.is_alive() else set()
        proc.join(timeout=30)
        if proc.is_alive():
            logger.error(f"Phase '{self.phase_name}' did not exit after sending result; killing tree")
            _kill_process_tree(proc, extra_pids=lingering)
        else:
            _kill_pids(lingering)
        return result

    def _sanitize_vram(self):
        """Driver-level VRAM sanitization after subprocess termination.

        Even though the child process's CUDA context is destroyed on exit,
        the parent process may hold cached allocator state. This ensures
        the parent's view of GPU memory is clean.
        """
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
                gc.collect()  # Second pass for cyclic refs
                torch.cuda.empty_cache()

                allocated = torch.cuda.memory_allocated() / (1024 ** 3)
                reserved = torch.cuda.memory_reserved() / (1024 ** 3)
                logger.info(
                    f"Post-sanitization: {allocated:.2f}GB allocated, "
                    f"{reserved:.2f}GB reserved"
                )
        except Exception as e:
            logger.warning(f"VRAM sanitization warning: {e}")

    @property
    def history(self) -> List[Dict[str, Any]]:
        return list(self._history)

    def reset_history(self) -> None:
        """Clears accumulated phase telemetry between jobs."""
        self._history.clear()


# ═════════════════════════════════════════════════════════════════════════════
# PHASE WORKER FUNCTIONS (run in spawned child processes)
# ═════════════════════════════════════════════════════════════════════════════

def run_phase1_asr_worker(video_path: str, nats_url: str, result_pipe,
                          task: str = "transcribe",
                          language: Optional[str] = None):
    """Phase 1 Worker: ASR Transcription (~3.5GB peak VRAM).

    Loads Faster-Whisper large-v3-turbo, transcribes the video with native
    Indic/Hinglish domain anchoring, and sends word timestamps back via pipe.
    Supports language='auto'/None for autodetect, or explicit language overrides.
    """
    assert task == "transcribe", f"STRICTLY FORBID task='{task}', must be 'transcribe'"

    import sys
    import os
    import json
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    _configure_model_cache_dirs()
    _vllm_sleep()

    # Resolve language override from argument, environment variable, or user config
    if language is None:
        language = os.environ.get("AETHER_WHISPER_LANGUAGE")
    if language is None:
        from shared.paths import DATA_DIR, STUDIO_CONFIG_PATH
        for cfg_cand in (os.path.join(DATA_DIR, "app_config.json"), STUDIO_CONFIG_PATH):
            if os.path.exists(cfg_cand):
                try:
                    with open(cfg_cand, "r", encoding="utf-8") as f:
                        cfg_data = json.load(f)
                        language = cfg_data.get("whisper_language")
                        if language:
                            break
                except Exception:
                    pass
    clean_lang = None if (language in (None, "auto")) else str(language).strip()

    logger_w = logging.getLogger("Phase1-ASR-Worker")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    try:
        from wsl2_gpu.transcription_spoke import TranscriptionSpoke
        import asyncio

        logger_w.info(f"Phase 1 ASR worker started for: {video_path} (task={task}, language={clean_lang})")

        spoke = TranscriptionSpoke(nats_url)
        words = asyncio.run(spoke.transcribe_file(video_path, task=task, language=clean_lang))

        # Serialize to JSON-safe dicts
        words_data = [w.model_dump() if hasattr(w, 'model_dump') else w for w in words]

        logger_w.info(f"Phase 1 complete: {len(words_data)} word timestamps (native transcribe)")
        result_pipe.send({"words": words_data, "status": "success"})

    except Exception as e:
        logger_w.error(f"Phase 1 ASR worker failed: {e}", exc_info=True)
        result_pipe.send({"words": [], "status": "error", "error": str(e)})
    finally:
        _worker_cuda_cleanup()
        result_pipe.close()


_run_phase1_asr_worker = run_phase1_asr_worker


def run_phase2_vlm_editorial_worker(video_path: str, words_data: list,
                                     nats_url: str, result_pipe,
                                     target_shorts_count: Optional[int] = None,
                                     content_profile: Optional[str] = None,
                                     vlm_persona: Optional[str] = None,
                                     framing_mode: Optional[str] = None):
    """Phase 2 Worker: Vision + Editorial Engine (~8.5GB peak VRAM).

    Runs GPU scene detection, YOLO pose tracking, and VLM editorial selection.
    """
    import sys
    import os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    _configure_model_cache_dirs()
    _vllm_sleep()

    if target_shorts_count is not None:
        os.environ["AETHER_TARGET_SHORTS"] = str(target_shorts_count)
    if content_profile:
        os.environ["AETHER_CONTENT_PROFILE"] = str(content_profile)
    if vlm_persona:
        os.environ["AETHER_VLM_PERSONA"] = str(vlm_persona)
    if framing_mode:
        os.environ["AETHER_FRAMING_MODE"] = str(framing_mode)

    logger_w = logging.getLogger("Phase2-VLM-Worker")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    try:
        import asyncio
        from wsl2_gpu.vision_spoke import VisionSpoke
        from wsl2_gpu.editorial_engine import EditorialEngine
        from shared.schemas import WordTimestamp

        logger_w.info(f"Phase 2 VLM editorial worker started for: {video_path}")

        # Step 1: Vision pre-pass (scene detection + pose tracking)
        vision_spoke = VisionSpoke(nats_url)
        vision_spoke._load_models()
        duration, fps, width, height = vision_spoke._get_video_info(video_path)

        logger_w.info(f"Running single-pass GPU scene detection + pose tracking ({duration:.1f}s video)...")
        resolved_profile = content_profile or os.getenv("AETHER_CONTENT_PROFILE")
        if not resolved_profile or str(resolved_profile).upper() == "AUTO":
            try:
                from wsl2_gpu.editorial_engine import classify_video_profile
                resolved_profile = classify_video_profile(
                    transcript_words=words_data,
                    source_path=video_path,
                    video_duration=duration,
                ).value
            except Exception:
                pass
        if hasattr(vision_spoke, "analyze_video_single_pass"):
            scene_changes, spatial_events = vision_spoke.analyze_video_single_pass(
                video_path, duration, fps, content_profile=resolved_profile
            )
        else:
            scene_changes = vision_spoke.detect_scene_changes(video_path, duration, fps)
            spatial_events = vision_spoke.detect_spatial_events(video_path, duration, fps)

        # Free YOLO VRAM before waking vllm-brain so the full RTX 5080 budget serves Qwen3-VL
        del vision_spoke
        _worker_cuda_cleanup()
        _vllm_wake()

        # Serialize scene changes and spatial events
        scene_data = [sc.model_dump() if hasattr(sc, 'model_dump') else sc for sc in scene_changes]
        spatial_data = [pe.model_dump() if hasattr(pe, 'model_dump') else pe for pe in spatial_events]
        # Preserve keypoints for Phase 3 active speaker gesture and facial motion gating

        # Step 2: VLM editorial selection via midpoint keyframes
        from wsl2_gpu.fusion_consumer import extract_transcript_beats
        full_beats = extract_transcript_beats(words_data, spatial_data)

        # Enforce minimum 50s duration & maximum 60s (1 minute) bounds
        min_dur = float(os.getenv("AETHER_MIN_SHORT_DURATION", "50.0"))
        max_dur = float(os.getenv("AETHER_MAX_SHORT_DURATION", "60.0"))
        target_dur = float(os.getenv("AETHER_TARGET_SHORT_DURATION", "55.0"))
        min_start = float(os.getenv("AETHER_MIN_START_TIME", "60.0"))
        target_shorts = int(os.getenv("AETHER_TARGET_SHORTS", "4"))

        editorial = EditorialEngine(
            min_duration=min_dur,
            max_duration=max_dur,
            target_duration=target_dur,
            min_start_time=min_start,
            target_shorts=target_shorts
        )
        shorts = asyncio.run(editorial.select_shorts(
            video_path=video_path,
            scene_changes=scene_data,
            transcript_words=words_data,
            video_duration=duration,
            fps=fps,
            spatial_events=spatial_data,
            defer_record=True,
        ))

        # Convert ShortCandidates to serializable dicts with profile-aware AUTO framing resolution
        env_framing = (framing_mode or os.getenv("AETHER_FRAMING_MODE") or "AUTO").strip().upper()
        explicit_modes = {
            "CINEMATIC_3ZONE_916", "SMART_PORTRAIT_PAN", "SQUARE_REACTION_11",
            "CANVAS_GRAPHIC_FIT", "FULL_FRAME_SPEAKER_TIGHT",
            "FULL_FRAME_TOPIC_CLOSEUP", "DUAL_PANE_SPLIT_SCREEN",
        }

        shorts_data = []
        for s in shorts:
            s_beats = []
            if hasattr(s, "beats") and s.beats:
                s_beats = [b.model_dump() if hasattr(b, "model_dump") else b for b in s.beats]
            s_profile = getattr(s, "content_profile", None)
            s_profile_str = s_profile.value if hasattr(s_profile, "value") else (str(s_profile) if s_profile else (resolved_profile or ""))

            if env_framing in explicit_modes:
                resolved_framing = env_framing
            else:
                prof_upper = str(s_profile_str).upper()
                if "CINEMATIC_NARRATIVE" in prof_upper:
                    resolved_framing = "CINEMATIC_3ZONE_916"
                elif prof_upper in ("TECH_REVIEW_DEMO", "STAGE_PERFORMANCE", "CONVERSATIONAL_PODCAST", "GAMEPLAY_STREAM", "WILDLIFE_NATURE"):
                    resolved_framing = "SMART_PORTRAIT_PAN"
                else:
                    raw_s_mode = str(getattr(s.framing_mode, "value", s.framing_mode) or "SMART_PORTRAIT_PAN")
                    resolved_framing = raw_s_mode

            hook_hl_text = getattr(s, "hook_headline", None)
            hook_hl_phrase = getattr(s, "hook_highlight_phrase", None)
            ctx_punchline = getattr(s, "context_punchline", None)

            # Synthesize fallback Zone 1 & Zone 3 banners when CINEMATIC_3ZONE_916 is active and VLM was offline
            if resolved_framing == "CINEMATIC_3ZONE_916":
                s_words = [
                    w for w in words_data
                    if (w.get("end", 0.0) if isinstance(w, dict) else getattr(w, "end", 0.0)) >= s.start_time_seconds
                    and (w.get("start", 0.0) if isinstance(w, dict) else getattr(w, "start", 0.0)) <= s.end_time_seconds
                ]
                if not hook_hl_text or not str(hook_hl_text).strip():
                    if s_words:
                        opening = " ".join(str(w.get("word", "") if isinstance(w, dict) else getattr(w, "word", "")).strip() for w in s_words[:8]).strip()
                        hook_hl_text = (opening[:57] + "...") if len(opening) > 60 else opening
                    if not hook_hl_text:
                        hook_hl_text = (str(s.title or "Watch what happens next")[:60]).strip()
                    if not hook_hl_phrase and hook_hl_text:
                        hl_tokens = hook_hl_text.split()
                        if len(hl_tokens) >= 3:
                            hook_hl_phrase = " ".join(hl_tokens[-3:])
                if not ctx_punchline or not str(ctx_punchline).strip():
                    if len(s_words) > 8:
                        closing = " ".join(str(w.get("word", "") if isinstance(w, dict) else getattr(w, "word", "")).strip() for w in s_words[-9:]).strip()
                        ctx_punchline = (closing[:69] + "...") if len(closing) > 72 else closing
                    elif s.reasoning:
                        ctx_punchline = str(s.reasoning).strip()[:72]

            shorts_data.append({
                "start_time_seconds": s.start_time_seconds,
                "duration_seconds": s.duration_seconds,
                "end_time_seconds": s.end_time_seconds,
                "segments": getattr(s, "segments", None),
                "title": s.title,
                "hook_headline": hook_hl_text,
                "hook_highlight_phrase": hook_hl_phrase,
                "context_punchline": ctx_punchline,
                "content_profile": s_profile_str or None,
                "reasoning": s.reasoning,
                "framing_mode": resolved_framing,
                "beats": s_beats,
            })

        beats_data = [b.model_dump() if hasattr(b, "model_dump") else b for b in full_beats]

        result = {
            "status": "success",
            "scene_changes": scene_data,
            "spatial_events": spatial_data,
            "transcript_beats": beats_data,
            "editorial_shorts": shorts_data,
            "content_profile": resolved_profile,
            "video_duration": duration,
            "fps": fps,
            "width": width,
            "height": height,
        }

        logger_w.info(f"Phase 2 complete: {len(scene_data)} scenes, "
                      f"{len(spatial_data)} spatial events, "
                      f"{len(beats_data)} transcript beats, "
                      f"{len(shorts_data)} editorial shorts")
        result_pipe.send(result)

    except Exception as e:
        logger_w.error(f"Phase 2 VLM editorial worker failed: {e}", exc_info=True)
        result_pipe.send({
            "status": "error", "error": str(e),
            "scene_changes": [], "spatial_events": [],
            "editorial_shorts": [],
        })
    finally:
        _vllm_sleep()
        _worker_cuda_cleanup()
        result_pipe.close()


def run_phase3_render_worker(video_path: str, render_manifest: dict,
                              output_dir: str, result_pipe):
    """Phase 3 Worker: Render Pipeline (~4.2GB peak VRAM).

    Uses OSQP trajectory solver, GPU glyph atlas compositor,
    and NVDEC/NVENC (with FFmpeg fallback) for rendering.
    """
    import sys
    import os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    _configure_model_cache_dirs()
    _vllm_sleep()

    logger_w = logging.getLogger("Phase3-Render-Worker")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    try:
        import asyncio
        from shared.schemas import RenderJob, ClipManifest, VideoSegment
        from wsl2_gpu.render_spoke import ThreeThreadRenderPipeline
        from wsl2_gpu.trajectory_solver import solve_trajectory
        from wsl2_gpu.engagement_evaluator import EngagementEvaluator

        logger_w.info(f"Phase 3 render worker started for: {video_path}")

        shorts = render_manifest.get("editorial_shorts", [])
        words_data = render_manifest.get("words", [])
        spatial_data = render_manifest.get("spatial_events", [])
        scene_data = render_manifest.get("scene_changes", [])
        manifest_beats = render_manifest.get("transcript_beats", [])
        content_profile = render_manifest.get("content_profile") or os.getenv("AETHER_CONTENT_PROFILE")

        src_w = float(render_manifest.get("video_width") or 0)
        src_h = float(render_manifest.get("video_height") or 0)
        if src_w <= 0 or src_h <= 0:
            try:
                from wsl2_gpu.media_tools import probe_dimensions
                pw, ph = probe_dimensions(video_path)
                if pw > 0 and ph > 0:
                    src_w, src_h = float(pw), float(ph)
            except Exception:
                pass
        if src_w <= 0 or src_h <= 0:
            src_w, src_h = 1920.0, 1080.0

        evaluator = EngagementEvaluator(
            content_profile=content_profile,
            src_width=src_w,
            src_height=src_h,
        )

        results = []

        for idx, short in enumerate(shorts, start=1):
            start_t = float(short["start_time_seconds"])
            end_t = float(short.get("end_time_seconds", start_t + float(short.get("duration_seconds", 50.0))))

            # Parse segment-aware source windows (never span excluded sponsor gaps!)
            raw_segs = short.get("segments") or []
            src_segments: List[Tuple[float, float]] = []
            for seg in raw_segs:
                if isinstance(seg, dict):
                    ss = float(seg.get("segment_start", seg.get("start", 0.0)))
                    se = float(seg.get("segment_end", seg.get("end", 0.0)))
                elif isinstance(seg, (list, tuple)) and len(seg) >= 2:
                    ss = float(seg[0])
                    se = float(seg[1])
                else:
                    continue
                if se > ss:
                    src_segments.append((ss, se))
            if not src_segments:
                src_segments = [(start_t, end_t)]

            duration_t = round(sum(se - ss for ss, se in src_segments), 4)
            framing = short.get("framing_mode", "SMART_PORTRAIT_PAN")
            if str(framing).upper() == "AUTO":
                prof_str = str(short.get("content_profile") or content_profile or "").upper()
                framing = "CINEMATIC_3ZONE_916" if "CINEMATIC_NARRATIVE" in prof_str else "SMART_PORTRAIT_PAN"

            fps = 30.0
            total_frames = int(round(duration_t * fps))

            seg_windows: List[Tuple[float, float, float, float]] = []
            cum_offset = 0.0
            for ss, se in src_segments:
                seg_dur = se - ss
                seg_windows.append((ss, se, cum_offset, cum_offset + seg_dur))
                cum_offset += seg_dur

            def _map_to_stitched(ts: float) -> Optional[float]:
                for ss, se, loc_s, _ in seg_windows:
                    if ss <= ts <= se:
                        return loc_s + (ts - ss)
                return None

            segs_desc = ", ".join(f"[{ss:.1f}s→{se:.1f}s]" for ss, se in src_segments)
            logger_w.info(
                f"Rendering short {idx}: {segs_desc} "
                f"(stitched={duration_t:.1f}s, {total_frames} frames, src={int(src_w)}x{int(src_h)}) mode={framing}"
            )

            # ── Piecewise Temporal Coordinate Normalization into [0, duration_t] ──
            norm_spatial_data = []
            for pe in spatial_data:
                ts = float(pe.get("timestamp", 0.0) if isinstance(pe, dict) else getattr(pe, "timestamp", 0.0))
                t_rel = _map_to_stitched(ts)
                if t_rel is not None and 0.0 <= t_rel <= duration_t:
                    rel_frame = int(round(t_rel * fps))
                    if isinstance(pe, dict):
                        new_pe = pe.copy()
                        new_pe["timestamp"] = t_rel
                        new_pe["frame_idx"] = rel_frame
                        new_pe["_stitched"] = True
                        new_pe["already_normalized"] = True
                    else:
                        import copy
                        new_pe = copy.copy(pe)
                        new_pe.timestamp = t_rel
                        if hasattr(new_pe, "frame_idx"):
                            new_pe.frame_idx = rel_frame
                        try:
                            setattr(new_pe, "_stitched", True)
                            setattr(new_pe, "already_normalized", True)
                        except Exception:
                            pass
                    norm_spatial_data.append(new_pe)

            norm_scene_data = []
            norm_scene_cut_frames = []
            for sc in scene_data:
                ts = float(sc.get("timestamp", 0.0) if isinstance(sc, dict) else getattr(sc, "timestamp", 0.0))
                t_rel = _map_to_stitched(ts)
                if t_rel is not None and 0.0 <= t_rel <= duration_t:
                    rel_frame = int(round(t_rel * fps))
                    if isinstance(sc, dict):
                        new_sc = sc.copy()
                        new_sc["timestamp"] = t_rel
                        new_sc["frame_idx"] = rel_frame
                        new_sc["_stitched"] = True
                        new_sc["already_normalized"] = True
                    else:
                        import copy
                        new_sc = copy.copy(sc)
                        new_sc.timestamp = t_rel
                        if hasattr(new_sc, "frame_idx"):
                            new_sc.frame_idx = rel_frame
                        try:
                            setattr(new_sc, "_stitched", True)
                            setattr(new_sc, "already_normalized", True)
                        except Exception:
                            pass
                    norm_scene_data.append(new_sc)
                    norm_scene_cut_frames.append(rel_frame)

            # Add stitch-seam cut teleports so OSQP teleports cleanly across multi-segment boundaries
            for k in range(1, len(seg_windows)):
                seam_t = seg_windows[k][2]
                seam_f = int(round(seam_t * fps))
                if 0 < seam_f < total_frames:
                    norm_scene_data.append({
                        "timestamp": seam_t,
                        "frame_idx": seam_f,
                        "confidence": 1.0,
                        "change_type": "hard_cut",
                        "_stitched": True,
                        "already_normalized": True,
                    })
                    norm_scene_cut_frames.append(seam_f)

            # Piecewise-normalize words into stitched [0, duration_t] (filtering out words inside excluded gaps)
            norm_words = []
            for w in words_data:
                ws = float(w.get("start", 0.0) if isinstance(w, dict) else getattr(w, "start", 0.0))
                we = float(w.get("end", 0.0) if isinstance(w, dict) else getattr(w, "end", 0.0))
                for ss, se, loc_s, loc_e in seg_windows:
                    if we > ss and ws < se:
                        n_ws = round(loc_s + max(0.0, ws - ss), 4)
                        n_we = round(min(loc_e, loc_s + max(0.0, we - ss)), 4)
                        if n_we <= n_ws:
                            n_we = round(min(loc_e, n_ws + 0.05), 4)
                        if n_we > n_ws:
                            if isinstance(w, dict):
                                nw = w.copy()
                                nw["start"] = n_ws
                                nw["end"] = n_we
                                nw["_stitched"] = True
                            else:
                                nw = {
                                    "word": getattr(w, "word", ""),
                                    "start": n_ws,
                                    "end": n_we,
                                    "confidence": float(getattr(w, "confidence", 1.0)),
                                    "speaker_id": getattr(w, "speaker_id", None),
                                    "_stitched": True,
                                }
                            norm_words.append(nw)
                        break

            # Piecewise-normalize transcript beats into stitched [0, duration_t]
            raw_beats = short.get("beats", [])
            if not raw_beats and manifest_beats:
                raw_beats = [
                    b for b in manifest_beats
                    if any(
                        (b.get("start_time", 0.0) if isinstance(b, dict) else getattr(b, "start_time", 0.0)) < se and
                        (b.get("end_time", 0.0) if isinstance(b, dict) else getattr(b, "end_time", 0.0)) > ss
                        for ss, se in src_segments
                    )
                ]

            norm_beats = []
            for b in raw_beats:
                bs = float(b.get("start_time", 0.0) if isinstance(b, dict) else getattr(b, "start_time", 0.0))
                be = float(b.get("end_time", 0.0) if isinstance(b, dict) else getattr(b, "end_time", 0.0))
                for ss, se, loc_s, loc_e in seg_windows:
                    ov_s = max(bs, ss)
                    ov_e = min(be, se)
                    if ov_e > ov_s:
                        if isinstance(b, dict):
                            nb = b.copy()
                            nb["start_time"] = round(loc_s + (ov_s - ss), 4)
                            nb["end_time"] = round(loc_s + (ov_e - ss), 4)
                        else:
                            import copy
                            nb = copy.copy(b)
                            nb.start_time = round(loc_s + (ov_s - ss), 4)
                            nb.end_time = round(loc_s + (ov_e - ss), 4)
                        norm_beats.append(nb)

            # Evaluate engagement strictly on local stitched timeline [0, duration_t]
            local_short = dict(short)
            local_short["start_time_seconds"] = 0.0
            local_short["end_time_seconds"] = duration_t
            local_short["duration_seconds"] = duration_t
            local_short["framing_mode"] = framing
            local_short["segments"] = [[loc_s, loc_e] for _, _, loc_s, loc_e in seg_windows]
            local_short["video_width"] = src_w
            local_short["video_height"] = src_h

            # ── Visual Engagement Evaluation & Autonomous Self-Correction Loop ──
            eval_report, corrected_local_segments, editorial_cuts, focal_targets = evaluator.evaluate_and_correct(
                short_dict_or_candidate=local_short,
                words=norm_words,
                spatial_events=norm_spatial_data,
                transcript_beats=norm_beats,
                total_duration=duration_t,
                content_profile=content_profile,
                src_width=src_w,
                src_height=src_h,
            )

            # Map local stitched VideoSegments [0, duration_t] back to source coordinates [s_k, e_k]
            corrected_segments: List[VideoSegment] = []
            for cseg in corrected_local_segments:
                for ss, se, loc_s, loc_e in seg_windows:
                    ov_s = max(float(cseg.segment_start), loc_s)
                    ov_e = min(float(cseg.segment_end), loc_e)
                    if ov_e > ov_s + 1e-4:
                        mapped_s = round(ss + (ov_s - loc_s), 4)
                        mapped_e = round(ss + (ov_e - loc_s), 4)
                        corrected_segments.append(VideoSegment(
                            segment_start=mapped_s,
                            segment_end=mapped_e,
                            target_track_id=cseg.target_track_id,
                            layout_mode=cseg.layout_mode,
                            focal_target=cseg.focal_target,
                            grounded_target=cseg.grounded_target,
                            split_screen_config=cseg.split_screen_config,
                            beat_id=cseg.beat_id,
                        ))
            if not corrected_segments:
                corrected_segments = [
                    VideoSegment(segment_start=ss, segment_end=se)
                    for ss, se in src_segments
                ]

            if eval_report.self_correction_applied:
                logger_w.info(
                    f"EngagementEvaluator self-correction applied for Short {idx}: "
                    f"score={eval_report.overall_engagement_score:.2f}, "
                    f"remedial_actions={len(eval_report.remedial_actions)}, "
                    f"segments={len(corrected_segments)}, "
                    f"cuts={len(editorial_cuts)}"
                )

            # Build clip manifest with corrected segments and updated retention/engagement score
            clip = ClipManifest(
                title=short.get("title", f"Short {idx}"),
                segments=corrected_segments,
                hook_score=short.get("hook_score", 0.80),
                retention_score=max(0.80, eval_report.overall_engagement_score),
                cta_present=True,
                reasoning=short.get("reasoning", ""),
                caption_text=short.get("title", ""),
            )

            # Compute trajectory with source geometry, focal targets, and editorial cuts
            crop_path = solve_trajectory(
                spatial_events=norm_spatial_data,
                scene_changes=norm_scene_data,
                fps=fps,
                total_frames=total_frames,
                clip_start_s=0.0,
                src_width=src_w,
                src_height=src_h,
                crop_width=src_h * (9.0 / 16.0),
                focal_targets=focal_targets,
                editorial_cuts=editorial_cuts,
            )
            # Ensure trajectory array is strictly sliced within [0, total_frames]
            crop_path = crop_path[:total_frames]

            # Merge scene cuts and editorial cuts for render job
            editorial_cut_frames = [int(round(c * fps)) for c in editorial_cuts]
            all_cut_frames = sorted(set(norm_scene_cut_frames + editorial_cut_frames))

            # Build render job with 3-Zone viral hook & punchline attributes
            render_job = RenderJob(
                source_path=video_path,
                output_dir=output_dir,
                clip_manifest=clip,
                clip_index=idx,
                transcript_words=norm_words,
                target_resolution=(1080, 1920),
                target_fps=int(fps),
                codec="av1_nvenc",
                spatial_events=norm_spatial_data,
                crop_path_data=crop_path.tolist(),
                scene_cut_frames=all_cut_frames,
                hook_headline=short.get("hook_headline") if isinstance(short, dict) else getattr(short, "hook_headline", None),
                hook_highlight_phrase=short.get("hook_highlight_phrase") if isinstance(short, dict) else getattr(short, "hook_highlight_phrase", None),
                context_punchline=short.get("context_punchline") if isinstance(short, dict) else getattr(short, "context_punchline", None),
                framing_mode=str(framing),
            )

            # Execute render pipeline
            pipeline = ThreeThreadRenderPipeline(render_job, crop_path=crop_path)
            success, out_path = pipeline.execute()

            results.append({
                "clip_index": idx,
                "success": success,
                "output_path": out_path,
                "errors": pipeline.errors,
            })

            if success:
                logger_w.info(f"✅ Short {idx} rendered: {out_path}")
            else:
                logger_w.error(f"❌ Short {idx} failed: {pipeline.errors}")

        result_pipe.send({
            "status": "success",
            "render_results": results,
        })

    except Exception as e:
        logger_w.error(f"Phase 3 render worker failed: {e}", exc_info=True)
        result_pipe.send({
            "status": "error", "error": str(e),
            "render_results": [],
        })
    finally:
        _worker_cuda_cleanup()
        result_pipe.close()
