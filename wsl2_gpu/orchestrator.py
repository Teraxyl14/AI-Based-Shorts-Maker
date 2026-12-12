"""
Project Aether V3 — Subprocess-Isolated Pipeline Orchestrator

Replaces the V2 in-process threaded pipeline with subprocess-spawned VRAM
phase isolation. Each pipeline phase runs in a dedicated child process with
its own CUDA context, guaranteeing 100% VRAM reclamation between phases.

Phase 1 (ASR):               Spawned subprocess → Whisper INT8 + CTC Alignment
Phase 2 (Vision & Editorial): Spawned subprocess → Kornia SceneDet + YOLO Pose + VLM Editorial
Phase 3 (Render):            Spawned subprocess → OSQP Trajectory + GPU Atlas + NVDEC/NVENC
"""

import argparse
import glob
import math
import os
import sys
import json
import asyncio
import hashlib
import time
import logging
import gc
import multiprocessing as mp
import socket
import subprocess
from typing import Optional, List, Dict, Any, Tuple

import nats
from nats.js.api import ConsumerConfig

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from shared.paths import OUTPUT_SHORTS_DIR, PIPELINE_STATUS_PATH, configure_m_drive_isolation
from shared.schemas import (
    PipelineState, WordTimestamp, SceneChange, SpatialEvent,
    CuttingManifest, ClipManifest, FusedTimeline, FusedTimelineEntry,
    VideoSegment, RenderJob
)
from shared.nats_subjects import (
    VIDEO_INGEST, METADATA_AUDIO, METADATA_VISION, METADATA_FUSED,
    VIDEO_RENDER, PIPELINE_STATUS
)
from wsl2_gpu.editorial_engine import (
    detect_sponsor_segments,
    detect_outro_segments,
    _normalize_words_seq,
    snap_stitch_start,
    snap_stitch_end,
)
from wsl2_gpu.vram_orchestrator import (
    SubprocessPhaseRunner,
    _configure_model_cache_dirs,
    _vllm_sleep,
    run_phase1_asr_worker,
    _run_phase1_asr_worker,
    run_phase2_vlm_editorial_worker,
    run_phase3_render_worker,
)
from wsl2_gpu.extraction_memory import (
    compute_video_hash,
    get_excluded_intervals,
    is_interval_excluded,
    record_extracted_batch,
)

logger = logging.getLogger("AetherOrchestrator")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

# Ensure multiprocessing uses spawn for CUDA isolation
try:
    mp.set_start_method("spawn", force=True)
    logger.info("multiprocessing start method set to 'spawn'")
except RuntimeError:
    pass  # Already set


class Orchestrator:
    """Project Aether V3 — Subprocess-Isolated Pipeline Orchestrator.

    Phase 1 (ASR):               Spawned subprocess (~3.5GB VRAM)
    Phase 2 (Vision & Editorial): Spawned subprocess (~8.5GB VRAM)
    Phase 3 (Render):            Spawned subprocess (~4.2GB VRAM)

    All phases execute strictly sequentially with process-level VRAM isolation.
    """

    def __init__(self, nats_url: str):
        self.nats_url = nats_url
        self.nc = None
        self.js = None
        self.orchestrator_start_time = time.time()

        # Subprocess phase runners
        self.phase1_runner = SubprocessPhaseRunner("phase1_asr")
        self.phase2_runner = SubprocessPhaseRunner("phase2_vlm_editorial")
        self.phase3_runner = SubprocessPhaseRunner("phase3_render")

        # Active serial job tracking & recent ingest deduplication
        self.active_state: Optional[PipelineState] = None
        self.active_msg = None  # Original video.ingest message — ACK at the very end
        self.current_job_start_time = None
        self._recent_ingests: Dict[str, float] = {}
        self._ingest_dedup_window_s = float(os.getenv("AETHER_INGEST_DEDUP_S", "15.0"))

    def _write_pipeline_status(self, stage: str, status: str = "processing", extra: Optional[Dict[str, Any]] = None):
        try:
            p_path = PIPELINE_STATUS_PATH
            os.makedirs(os.path.dirname(p_path), exist_ok=True)
            now = time.time()
            payload = {
                "status": status,
                "current_stage": stage,
                "source_path": getattr(self.active_state, "source_path", None) if self.active_state else None,
                "output_dir": getattr(self.active_state, "output_dir", None) if self.active_state else None,
                "timestamp": now,
                "pipeline_start_time": getattr(self, "current_job_start_time", now),
                "stage_start_time": now,
                **(extra or {})
            }
            with open(p_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        except Exception as e:
            logger.warning(f"Could not write pipeline status file: {e}")

    async def run(self):
        logger.info(f"Connecting to NATS at {self.nats_url}...")
        # Note: RMM / CUDA contexts are intentionally NOT initialized in the parent process
        # so Phase 1-3 spawned workers receive the full unfragmented GPU VRAM budget.

        self.nc = await nats.connect(self.nats_url)
        self.js = self.nc.jetstream()

        # Ensure NATS JetStream stream exists with all subjects
        try:
            await self.js.add_stream(
                name="AETHER_PIPELINE",
                subjects=[VIDEO_INGEST, METADATA_AUDIO, METADATA_VISION,
                          METADATA_FUSED, VIDEO_RENDER, PIPELINE_STATUS]
            )
            logger.info("JetStream Stream 'AETHER_PIPELINE' verified.")
        except Exception as e:
            logger.info(f"Stream configuration info: {e}")

        # Durable pull subscription for video ingest
        self.ingest_sub = await self.js.pull_subscribe(
            subject=VIDEO_INGEST,
            durable="orchestrator_ingest_v3",
            config=ConsumerConfig(ack_wait=1800.0, max_ack_pending=4)
        )

        # Launch inline ingest watchdog as a background task
        watchdog_task = asyncio.create_task(self._run_ingest_watchdog())

        logger.info("Aether V3 Orchestrator initialized. Entering serial execution loop...")

        try:
            while True:
                if self.active_state is None:
                    # Clean up any defunct child processes reparented to PID 1
                    while True:
                        try:
                            wpid, _ = os.waitpid(-1, os.WNOHANG)
                            if wpid <= 0:
                                break
                        except (ChildProcessError, OSError):
                            break
                    await self._pull_next_ingest()
                await asyncio.sleep(0.5)
        except asyncio.CancelledError:
            logger.info("Orchestrator cancelled, shutting down...")
        finally:
            watchdog_task.cancel()
            if self.nc:
                await self.nc.close()

    async def _run_ingest_watchdog(self):
        """Runs the ingest watchdog as an inline background task."""
        try:
            from wsl2_gpu.ingest_watchdog import main as ingest_watchdog_main
            logger.info("Starting inline ingest watchdog...")
            await ingest_watchdog_main()
        except asyncio.CancelledError:
            logger.info("Inline ingest watchdog stopped.")
        except Exception as e:
            logger.error(f"Ingest watchdog crashed: {e}", exc_info=True)

    # ─── Pull Ingest ─────────────────────────────────────────────────────────

    async def _pull_next_ingest(self):
        """Pulls the next video.ingest message and starts the subprocess pipeline."""
        try:
            logger.info("Waiting for next video.ingest message...")
            msgs = await self.ingest_sub.fetch(batch=1, timeout=2.0)
            if msgs:
                await self._start_pipeline_job(msgs[0])
        except nats.errors.TimeoutError:
            pass

    def _purge_stale_outputs(self, output_dir: str) -> None:
        """Removes stale short/thumbnail artifacts before a new render batch."""
        patterns = ("short_*.mp4", "thumbnail_*.jpg", "cover_thumbnail_*.jpg")
        removed = 0
        for pat in patterns:
            for stale_path in glob.glob(os.path.join(output_dir, pat)):
                try:
                    os.remove(stale_path)
                    removed += 1
                except OSError as e:
                    logger.warning(f"Could not remove stale artifact {stale_path}: {e}")
        if removed:
            logger.info(f"Purged {removed} stale output artifact(s) from {output_dir}")

    async def run_once(
        self,
        source_path: str,
        target_shorts_count: Optional[int] = None,
        framing_mode: Optional[str] = None,
        content_profile: Optional[str] = None,
        vlm_persona: Optional[str] = None,
        whisper_language: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Executes a single standalone Division 2 pipeline run without requiring NATS."""
        configure_m_drive_isolation()
        _configure_model_cache_dirs()

        class _LocalMsg:
            def __init__(self, data_dict: Dict[str, Any]):
                self.data = json.dumps(data_dict).encode("utf-8")

            async def ack(self):
                return None

        payload = {
            "source_path": os.path.abspath(source_path),
            "target_shorts_count": target_shorts_count or int(os.environ.get("AETHER_TARGET_SHORTS", "4")),
            "framing_mode": framing_mode or os.environ.get("AETHER_FRAMING_MODE", "AUTO"),
            "content_profile": content_profile or os.environ.get("AETHER_CONTENT_PROFILE", "AUTO"),
            "vlm_persona": vlm_persona or os.environ.get("AETHER_VLM_PERSONA", "VIRAL_HOOK"),
            "whisper_language": whisper_language or os.environ.get("AETHER_WHISPER_LANGUAGE", "auto"),
        }
        await self._start_pipeline_job(_LocalMsg(payload))
        status_data: Dict[str, Any] = {}
        if os.path.exists(PIPELINE_STATUS_PATH):
            try:
                with open(PIPELINE_STATUS_PATH, "r", encoding="utf-8") as f:
                    status_data = json.load(f)
            except Exception:
                pass
        return status_data

    async def _start_pipeline_job(self, msg):
        """Orchestrates the full V3 subprocess-isolated pipeline for one video."""
        try:
            configure_m_drive_isolation()
            payload = json.loads(msg.data.decode("utf-8"))
            source_path = payload.get("source_path")
            target_count = int(payload.get("target_shorts_count") or os.environ.get("AETHER_TARGET_SHORTS", 4))
            framing_mode = str(payload.get("framing_mode") or os.environ.get("AETHER_FRAMING_MODE", "AUTO"))
            content_profile = str(payload.get("content_profile") or os.environ.get("AETHER_CONTENT_PROFILE", "AUTO"))
            vlm_persona = str(payload.get("vlm_persona") or os.environ.get("AETHER_VLM_PERSONA", "VIRAL_HOOK"))
            whisper_language = str(payload.get("whisper_language") or os.environ.get("AETHER_WHISPER_LANGUAGE", "auto"))

            os.environ["AETHER_TARGET_SHORTS"] = str(target_count)
            os.environ["AETHER_FRAMING_MODE"] = framing_mode
            os.environ["AETHER_CONTENT_PROFILE"] = content_profile
            os.environ["AETHER_VLM_PERSONA"] = vlm_persona
            os.environ["AETHER_WHISPER_LANGUAGE"] = whisper_language

            if not source_path or not os.path.exists(source_path):
                logger.error(f"Ingested file not found: {source_path}. Skipping.")
                if msg is not None:
                    await msg.ack()
                return

            now = time.time()
            norm_key = os.path.normpath(source_path)
            last_seen = self._recent_ingests.get(norm_key)
            if last_seen is not None and (now - last_seen) < self._ingest_dedup_window_s:
                logger.warning(
                    f"Skipping duplicate ingest for {source_path} "
                    f"(seen {now - last_seen:.1f}s ago within {self._ingest_dedup_window_s:.1f}s window)."
                )
                if msg is not None:
                    await msg.ack()
                return
            self._recent_ingests[norm_key] = now

            # Reset per-phase history so prior jobs never leak telemetry into metadata.json
            self.phase1_runner.reset_history()
            self.phase2_runner.reset_history()
            self.phase3_runner.reset_history()

            video_name_hash = compute_video_hash(source_path)
            output_dir = os.path.join(OUTPUT_SHORTS_DIR, video_name_hash)
            os.makedirs(output_dir, exist_ok=True)
            self._purge_stale_outputs(output_dir)

            logger.info(f"🚀 Starting V3 subprocess pipeline for: {source_path}")
            logger.info(
                f"Target Output Folder: {output_dir} | "
                f"shorts={target_count}, framing={framing_mode}, profile={content_profile}, "
                f"persona={vlm_persona}, lang={whisper_language}"
            )

            self.active_state = PipelineState(
                source_path=source_path,
                video_name_hash=video_name_hash,
                output_dir=output_dir,
                current_stage="phase1_asr"
            )
            self.active_msg = msg
            job_start_time = time.time()
            self.current_job_start_time = job_start_time
            self._write_pipeline_status("phase1_asr", "processing", {"video_name": os.path.basename(source_path)})

            # ═════════════════════════════════════════════════════════════════
            # PHASE 1: ASR Transcription (Spawned Subprocess)
            # ═════════════════════════════════════════════════════════════════
            logger.info("════════════ Phase 1: ASR Transcription [SUBPROCESS] ════════════")
            phase1_result = await asyncio.to_thread(
                self.phase1_runner.run_phase,
                run_phase1_asr_worker,
                (source_path, self.nats_url),
                kwargs={"task": "transcribe", "language": whisper_language},
            )

            if phase1_result.get("status") != "success":
                raise RuntimeError(f"Phase 1 failed: {phase1_result.get('error', 'unknown')}")

            words_data = phase1_result.get("words", [])
            logger.info(f"Phase 1 complete: {len(words_data)} word timestamps")

            # Publish audio metadata to NATS for observability
            if self.js is not None:
                try:
                    audio_payload = {
                        "source_path": source_path,
                        "words": words_data,
                        "timestamp": time.time()
                    }
                    await self.js.publish(METADATA_AUDIO, json.dumps(audio_payload, ensure_ascii=False).encode("utf-8"))
                except Exception as e:
                    logger.warning(f"Could not publish audio metadata to NATS (non-fatal): {e}")

            # ═════════════════════════════════════════════════════════════════
            # PHASE 2: Vision + VLM Editorial (Spawned Subprocess)
            # ═════════════════════════════════════════════════════════════════
            logger.info("════════════ Phase 2: Vision & VLM Editorial [SUBPROCESS] ════════════")
            self.active_state.current_stage = "phase2_vlm_editorial"
            self._write_pipeline_status("phase2_vlm_editorial", "processing", {"words_count": len(words_data)})

            phase2_result = await asyncio.to_thread(
                self.phase2_runner.run_phase,
                run_phase2_vlm_editorial_worker,
                (source_path, words_data, self.nats_url),
                kwargs={
                    "target_shorts_count": target_count,
                    "content_profile": content_profile,
                    "vlm_persona": vlm_persona,
                    "framing_mode": framing_mode,
                },
            )

            if phase2_result.get("status") != "success":
                raise RuntimeError(f"Phase 2 failed: {phase2_result.get('error', 'unknown')}")

            scene_data = phase2_result.get("scene_changes", [])
            spatial_data = phase2_result.get("spatial_events", [])
            editorial_shorts = phase2_result.get("editorial_shorts", [])
            transcript_beats = phase2_result.get("transcript_beats", [])
            video_duration = phase2_result.get("video_duration", 300.0)
            video_width = phase2_result.get("width", 1920)
            video_height = phase2_result.get("height", 1080)
            video_fps = phase2_result.get("fps", 30.0)
            resolved_profile = phase2_result.get("content_profile") or content_profile

            logger.info(
                f"Phase 2 complete: {len(scene_data)} scenes, "
                f"{len(spatial_data)} spatial events, "
                f"{len(transcript_beats)} transcript beats, "
                f"{len(editorial_shorts)} editorial shorts"
            )

            # Publish vision metadata to NATS (observability, downsample if massive)
            if self.js is not None:
                try:
                    sample_spatial = spatial_data
                    if len(spatial_data) > 2000:
                        step = len(spatial_data) // 1000
                        sample_spatial = spatial_data[::max(1, step)]
                    vision_payload = {
                        "source_path": source_path,
                        "video_duration": video_duration,
                        "scene_changes": scene_data,
                        "spatial_events": sample_spatial,
                        "timestamp": time.time()
                    }
                    await self.js.publish(METADATA_VISION, json.dumps(vision_payload).encode("utf-8"))
                except Exception as e:
                    logger.warning(f"Could not publish vision metadata to NATS (non-fatal): {e}")

            if len(editorial_shorts) < target_count:
                needed = target_count - len(editorial_shorts)
                logger.warning(f"Only {len(editorial_shorts)}/{target_count} editorial shorts available. Topping up {needed} fallback shorts.")
                eff_framing = framing_mode
                if str(eff_framing).upper() == "AUTO":
                    eff_framing = (
                        "CINEMATIC_3ZONE_916"
                        if "CINEMATIC_NARRATIVE" in str(resolved_profile).upper()
                        else "SMART_PORTRAIT_PAN"
                    )
                fallback_shorts = self._generate_fallback_shorts(
                    video_duration,
                    existing=editorial_shorts,
                    needed=needed,
                    source_path=source_path,
                    framing_mode=eff_framing,
                    transcript_words=words_data,
                )
                editorial_shorts.extend(fallback_shorts)

            # Record finalized batch (VLM + fallback shorts) into extraction memory after fallback top-up
            if editorial_shorts:
                record_extracted_batch(
                    video_path=source_path,
                    video_duration_seconds=video_duration,
                    shorts=editorial_shorts,
                )

            # ═════════════════════════════════════════════════════════════════
            # PHASE 3: Render (Spawned Subprocess)
            # ═════════════════════════════════════════════════════════════════
            logger.info("════════════ Phase 3: Render [SUBPROCESS] ════════════")
            self.active_state.current_stage = "phase3_render"
            self._write_pipeline_status("phase3_render", "processing", {"shorts_count": len(editorial_shorts)})

            render_manifest = {
                "editorial_shorts": editorial_shorts,
                "words": words_data,
                "spatial_events": spatial_data,
                "scene_changes": scene_data,
                "transcript_beats": transcript_beats,
                "content_profile": resolved_profile,
                "framing_mode": framing_mode,
                "video_width": video_width,
                "video_height": video_height,
                "fps": video_fps,
            }

            # Durable artifact persistence: write Phase 1 & 2 outputs so downstream re-renders never lose data
            try:
                os.makedirs(output_dir, exist_ok=True)
                with open(os.path.join(output_dir, "transcript_words.json"), "w", encoding="utf-8") as f:
                    json.dump(words_data, f)
                with open(os.path.join(output_dir, "spatial_events.json"), "w", encoding="utf-8") as f:
                    json.dump(spatial_data, f)
                with open(os.path.join(output_dir, "scene_changes.json"), "w", encoding="utf-8") as f:
                    json.dump(scene_data, f)
                logger.info(f"Persisted Phase 1 & 2 artifacts to {output_dir}")
            except Exception as e:
                logger.warning(f"Failed to persist intermediate artifacts: {e}")

            phase3_result = await asyncio.to_thread(
                self.phase3_runner.run_phase,
                run_phase3_render_worker,
                (source_path, render_manifest, output_dir)
            )

            if phase3_result.get("status") != "success":
                raise RuntimeError(f"Phase 3 failed: {phase3_result.get('error', 'unknown')}")

            render_results = phase3_result.get("render_results", [])
            successful = sum(1 for r in render_results if r.get("success"))
            failed = len(render_results) - successful

            if self.js is not None:
                for r in render_results:
                    try:
                        status_payload = {
                            "source_path": source_path,
                            "clip_index": r.get("clip_index"),
                            "status": "success" if r.get("success") else "failed",
                            "error": "; ".join(r.get("errors", []))
                        }
                        await self.js.publish(PIPELINE_STATUS, json.dumps(status_payload).encode("utf-8"))
                    except Exception as e:
                        logger.warning(f"Could not publish clip render status to NATS (non-fatal): {e}")

            # ═════════════════════════════════════════════════════════════════
            # Finalization & Metadata Persistence
            # ═════════════════════════════════════════════════════════════════
            total_elapsed = time.time() - job_start_time
            logger.info(
                f"🎉 V3 Pipeline completed for: {source_path}\n"
                f"   Rendered {successful}/{len(render_results)} shorts "
                f"({failed} failed) in {total_elapsed:.1f}s\n"
                f"   Output: {output_dir}"
            )

            # Save execution metadata
            metadata = {
                "source_path": source_path,
                "output_dir": output_dir,
                "pipeline_version": "V3-subprocess",
                "total_elapsed_s": round(total_elapsed, 2),
                "editorial_shorts": editorial_shorts,
                "render_results": render_results,
                "phase_history": (
                    self.phase1_runner.history +
                    self.phase2_runner.history +
                    self.phase3_runner.history
                ),
                "words_count": len(words_data),
                "scene_changes_count": len(scene_data),
                "spatial_events_count": len(spatial_data),
            }

            metadata_file = os.path.join(output_dir, "metadata.json")
            with open(metadata_file, "w") as f:
                json.dump(metadata, f, indent=2, default=str)
            logger.info(f"Saved execution metadata to: {metadata_file}")

            self._write_pipeline_status("completed", "completed", {
                "total_elapsed_s": round(total_elapsed, 2),
                "successful_shorts": successful,
                "failed_shorts": failed
            })

            await msg.ack()
            logger.info("ACKed video.ingest message.")

        except Exception as e:
            logger.error(f"Pipeline job failed: {e}", exc_info=True)
            self._write_pipeline_status("failed", "failed", {"error": str(e)})
            if self.active_msg:
                await self.active_msg.ack()
        finally:
            self.active_state = None
            self.active_msg = None

    def _generate_fallback_shorts(self, video_duration: float,
                                  existing: Optional[List[Dict[str, Any]]] = None,
                                  needed: int = 4,
                                  source_path: Optional[str] = None,
                                  framing_mode: str = "SMART_PORTRAIT_PAN",
                                  transcript_words: Optional[List[Any]] = None) -> List[Dict[str, Any]]:
        """Generates fallback editorial shorts to guarantee at least `needed` shorts,
        subtracting in-video sponsor segments, previously extracted intervals, and existing shorts,
        and synthesizing multi-segment stitched shorts when contiguous gaps are insufficient.
        """
        existing = existing or []
        shorts: List[Dict[str, Any]] = []
        if needed <= 0 or video_duration < 30.0:
            return []

        min_start = float(os.environ.get("AETHER_MIN_START_TIME", "60.0"))
        min_dur = float(os.environ.get("AETHER_MIN_SHORT_DURATION", "50.0"))
        max_dur = float(os.environ.get("AETHER_MAX_SHORT_DURATION", "60.0"))
        if video_duration < 60.0 or video_duration < (min_start + 30.0):
            return []
        avail_end = max(min_start, video_duration - 0.5)

        sponsor_intervals = [(sp_s, sp_e) for sp_s, sp_e, _ in detect_sponsor_segments(transcript_words or [])]
        outro_intervals = [(os_t, oe_t) for os_t, oe_t, _ in detect_outro_segments(transcript_words or [], video_duration)]
        active_outro_intervals: List[Tuple[float, float]] = []
        words_seq_all = _normalize_words_seq(transcript_words)
        excluded_intervals = get_excluded_intervals(source_path) if source_path else []

        def _item_intervals(item: Dict[str, Any]) -> List[Tuple[float, float]]:
            segs = item.get("segments")
            if segs:
                out = []
                for seg in segs:
                    if isinstance(seg, dict):
                        ss, se = float(seg.get("segment_start", 0.0)), float(seg.get("segment_end", 0.0))
                    else:
                        ss, se = float(seg[0]), float(seg[1])
                    if se > ss:
                        out.append((ss, se))
                if out:
                    return out
            ss = float(item.get("start_time_seconds", 0.0))
            se = float(item.get("end_time_seconds", ss + float(item.get("duration_seconds", 0.0))))
            return [(ss, se)] if se > ss else []

        def _compute_free_gaps(cur_items: List[Dict[str, Any]], eff_min_start: float,
                               use_excluded: bool = True,
                               outro_override: Optional[List[Tuple[float, float]]] = None) -> List[Tuple[float, float]]:
            occ: List[Tuple[float, float]] = []
            for it in cur_items:
                for ss, se in _item_intervals(it):
                    occ.append((max(eff_min_start, ss), min(avail_end, se)))
            outro_list = active_outro_intervals if outro_override is None else outro_override
            for sp_s, sp_e in (sponsor_intervals + outro_list):
                occ.append((max(eff_min_start, sp_s), min(avail_end, sp_e)))
            if use_excluded and excluded_intervals:
                for ex_s, ex_e in excluded_intervals:
                    occ.append((max(eff_min_start, ex_s), min(avail_end, ex_e)))
            occ.sort(key=lambda x: x[0])
            gaps: List[Tuple[float, float]] = []
            cur_t = eff_min_start
            for os_t, oe_t in occ:
                if os_t > cur_t:
                    gaps.append((cur_t, os_t))
                cur_t = max(cur_t, oe_t)
            if cur_t < avail_end:
                gaps.append((cur_t, avail_end))
            return gaps

        use_excl = True
        if outro_intervals:
            gaps_with_outro = _compute_free_gaps(existing, min_start, use_excluded=True, outro_override=[])
            free_with_outro = sum((ge - gs) for gs, ge in gaps_with_outro if (ge - gs) >= 4.0)
            gaps_no_outro = _compute_free_gaps(existing, min_start, use_excluded=True, outro_override=outro_intervals)
            free_no_outro = sum((ge - gs) for gs, ge in gaps_no_outro if (ge - gs) >= 4.0)
            flex_floor = 48.2 if min_dur >= 49.0 else min_dur
            allow_30s_outro_excl = (min_dur < 49.0) or (free_with_outro < (needed * flex_floor))
            if free_no_outro >= (needed * flex_floor) or (
                allow_30s_outro_excl and video_duration >= 120.0 and free_no_outro >= (needed * 30.0)
            ):
                active_outro_intervals = outro_intervals
                if min_dur >= 49.0 and free_no_outro < (needed * min_dur) and free_no_outro >= (needed * 48.2):
                    min_dur = max(48.2, min(min_dur, round((free_no_outro / float(max(1, needed))) - 0.15, 2)))
                    logger.info(f"Orchestrator fallback flexed effective min_dur to {min_dur:.2f}s to exclude YouTube outro.")

        gaps = _compute_free_gaps(existing, min_start, use_excluded=True)
        total_free = sum((ge - gs) for gs, ge in gaps if (ge - gs) >= 4.0)

        if use_excl and excluded_intervals and total_free < (needed * 30.0) and os.getenv("AETHER_ALLOW_MEMORY_WRAP", "0") == "1":
            logger.warning("Extraction memory capacity below target; wrapping around under AETHER_ALLOW_MEMORY_WRAP=1.")
            use_excl = False
            gaps = _compute_free_gaps(existing, min_start, use_excluded=False)
            total_free = sum((ge - gs) for gs, ge in gaps if (ge - gs) >= 4.0)

        if total_free < 30.0:
            return []

        if total_free < (needed * min_dur):
            if video_duration >= 120.0 and total_free >= (needed * 30.0):
                min_dur = round(max(30.0, (total_free / float(max(1, needed))) - 0.5), 2)
            elif total_free < min_dur:
                return []

        if total_free < min_dur:
            return []

        single_cap = sum(int((ge - gs) // min_dur) for gs, ge in gaps if (ge - gs) >= min_dur)
        needs_stitch = (single_cap < needed)
        slack = max(0.0, total_free - needed * min_dur)
        if needs_stitch:
            slot_dur = min_dur if slack < 8.0 else min(max_dur, round(min_dur + min(2.0, slack / float(max(1, needed))), 2))
        else:
            slot_dur = min(max_dur, max(min_dur, round(min_dur + min(5.0, slack / float(max(1, needed))), 2)))

        # Phase 1: Pack single-span slots sequentially across viable gaps
        for gs, ge in gaps:
            if len(shorts) >= needed:
                break
            gs_safe = math.ceil(gs * 100.0) / 100.0
            ge_safe = math.floor(ge * 100.0) / 100.0
            cursor = gs_safe
            while (ge_safe - cursor) >= min_dur and len(shorts) < needed:
                if needs_stitch and slack < 8.0:
                    c_start = snap_stitch_start(cursor, ge_safe, words_seq_all, min_seg_dur=min_dur, max_search_s=0.6, gap_only=True) if words_seq_all else cursor
                else:
                    c_start = snap_stitch_start(cursor, ge_safe, words_seq_all, min_seg_dur=min_dur, max_search_s=1.5, gap_only=False) if words_seq_all else cursor
                if c_start + min_dur > ge_safe:
                    c_start = cursor
                raw_end = min(ge_safe, round(c_start + slot_dur, 2))
                if words_seq_all and not (needs_stitch and slack < 8.0):
                    s_end = snap_stitch_end(c_start, ge_safe, raw_end, words_seq_all, min_seg_dur=min_dur, max_search_s=2.0, gap_only=False)
                else:
                    s_end = raw_end
                if (s_end - c_start) < min_dur:
                    s_end = raw_end
                if (s_end - c_start) < (min_dur - 0.02) or (s_end - c_start) > max_dur:
                    break
                shorts.append({
                    "start_time_seconds": round(c_start, 2),
                    "duration_seconds": round(s_end - c_start, 2),
                    "end_time_seconds": round(s_end, 2),
                    "title": f"Fallback Short {len(existing) + len(shorts) + 1}",
                    "reasoning": "Auto-generated gap-aware fallback narrative segment",
                    "framing_mode": framing_mode,
                })
                cursor = round(s_end + 0.05, 2)

        # Phase 2: Multi-segment stitching across remaining free sub-intervals if needed (only >=120s videos)
        while (video_duration >= 120.0 or total_free >= needed * 30.0) and len(shorts) < needed:
            rem_gaps = [(gs, ge) for gs, ge in _compute_free_gaps(existing + shorts, min_start, use_excluded=use_excl) if (ge - gs) >= 4.0]
            if not rem_gaps or sum(ge - gs for gs, ge in rem_gaps) < min_dur:
                rem_gaps = [(gs, ge) for gs, ge in _compute_free_gaps(existing + shorts, min_start, use_excluded=use_excl) if (ge - gs) >= 2.0]
            if not rem_gaps or sum(ge - gs for gs, ge in rem_gaps) < min_dur:
                break

            segs: List[Tuple[float, float]] = []
            target_stitch = min(max_dur, min_dur + 2.5)
            for gap_only_pass in (False, True):
                segs = []
                acc = 0.0
                for gs, ge in rem_gaps:
                    if acc >= min_dur:
                        break
                    gs_safe = math.ceil(gs * 100.0) / 100.0
                    ge_safe = math.floor(ge * 100.0) / 100.0
                    if ge_safe <= gs_safe + 2.0:
                        continue
                    seg_min = min(3.0, max(1.5, (ge_safe - gs_safe) * 0.5))
                    gs_snapped = snap_stitch_start(gs_safe, ge_safe, words_seq_all, min_seg_dur=seg_min, max_search_s=1.5 if gap_only_pass else 3.0, gap_only=gap_only_pass) if words_seq_all else gs_safe
                    if ge_safe - gs_snapped < 2.0:
                        gs_snapped = gs_safe
                    g_len = ge_safe - gs_snapped
                    need_more = target_stitch - acc
                    if g_len <= need_more:
                        ge_snapped = snap_stitch_end(gs_snapped, ge_safe, ge_safe, words_seq_all, min_seg_dur=seg_min, max_search_s=1.5 if gap_only_pass else 3.5, gap_only=gap_only_pass) if words_seq_all else ge_safe
                        if (acc + (ge_snapped - gs_snapped)) < min_dur and (acc + g_len) >= min_dur and len(rem_gaps) == 1:
                            ge_snapped = ge_safe
                        if ge_snapped > gs_snapped + 1.0:
                            segs.append((round(gs_snapped, 2), round(ge_snapped, 2)))
                            acc += (ge_snapped - gs_snapped)
                    else:
                        take_len = max(min_dur - acc, min(need_more, g_len))
                        raw_take_e = math.floor(min(ge_safe, gs_snapped + take_len) * 100.0) / 100.0
                        ge_snapped = snap_stitch_end(gs_snapped, ge_safe, raw_take_e, words_seq_all, min_seg_dur=max(1.5, min_dur - acc), max_search_s=1.5 if gap_only_pass else 3.0, gap_only=gap_only_pass) if words_seq_all else raw_take_e
                        if (acc + (ge_snapped - gs_snapped)) < min_dur:
                            ge_snapped = raw_take_e
                        if (acc + (ge_snapped - gs_snapped)) > max_dur:
                            ge_snapped = min(ge_snapped, round(gs_snapped + (max_dur - acc), 2))
                        if ge_snapped > gs_snapped + 1.0:
                            segs.append((round(gs_snapped, 2), round(ge_snapped, 2)))
                            acc += (ge_snapped - gs_snapped)
                        break
                sum_dur = round(sum(e - s for s, e in segs), 2)
                if segs and (min_dur - 0.1) <= sum_dur <= max_dur:
                    break

            sum_dur = round(sum(e - s for s, e in segs), 2)
            if not segs or sum_dur < (min_dur - 0.1) or sum_dur > max_dur:
                break
            shorts.append({
                "start_time_seconds": round(segs[0][0], 2),
                "duration_seconds": sum_dur,
                "end_time_seconds": round(segs[-1][1], 2),
                "segments": [[s, e] for s, e in segs],
                "title": f"Stitched Fallback Short {len(existing) + len(shorts) + 1}",
                "reasoning": f"Multi-segment stitched narrative ({len(segs)} clean parts) avoiding sponsor breaks",
                "framing_mode": framing_mode,
            })

        logger.info(f"Generated {len(shorts)} fallback shorts (needed {needed})")
        return shorts


def _start_embedded_web_server() -> Optional[subprocess.Popen]:
    """Starts web_server.py alongside orchestrator when AETHER_EMBED_WEB_SERVER=1 and port is free."""
    if os.getenv("AETHER_EMBED_WEB_SERVER", "1") != "1":
        return None
    port = int(os.getenv("PORT", "8888"))
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            logger.info(f"Dashboard server already listening on port {port}; skipping embedded launch.")
            return None
    except OSError:
        pass

    web_server_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web_server.py")
    if not os.path.exists(web_server_path):
        logger.warning(f"Embedded web server script not found: {web_server_path}")
        return None

    logger.info(f"Starting embedded dashboard web server on port {port}...")
    return subprocess.Popen([sys.executable, web_server_path])


if __name__ == "__main__":
    configure_m_drive_isolation()
    _configure_model_cache_dirs()

    parser = argparse.ArgumentParser(description="Project Aether V3 Division 2 Orchestrator")
    parser.add_argument("--run-once", dest="run_once", type=str, default=None,
                        help="Run the full Division 2 pipeline once on the given video file without NATS.")
    parser.add_argument("--target-shorts", type=int, default=None, help="Target shorts count")
    parser.add_argument("--framing-mode", type=str, default=None, help="Framing mode (default AUTO)")
    parser.add_argument("--content-profile", type=str, default=None, help="Content profile override")
    parser.add_argument("--vlm-persona", type=str, default=None, help="VLM persona override")
    parser.add_argument("--whisper-language", type=str, default=None, help="Whisper language override")
    args = parser.parse_args()

    nats_url = os.getenv("NATS_URL", "nats://localhost:4222")
    orchestrator = Orchestrator(nats_url)

    if args.run_once:
        res = asyncio.run(
            orchestrator.run_once(
                args.run_once,
                target_shorts_count=args.target_shorts,
                framing_mode=args.framing_mode,
                content_profile=args.content_profile,
                vlm_persona=args.vlm_persona,
                whisper_language=args.whisper_language,
            )
        )
        if res.get("status") == "failed":
            sys.exit(1)
        sys.exit(0)

    web_proc = _start_embedded_web_server()
    try:
        asyncio.run(orchestrator.run())
    except KeyboardInterrupt:
        logger.info("Shutdown requested.")
    finally:
        if web_proc is not None and web_proc.poll() is None:
            web_proc.terminate()
            try:
                web_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                web_proc.kill()