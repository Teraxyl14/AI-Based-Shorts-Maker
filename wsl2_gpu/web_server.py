"""
Project Aether — Autonomous Pipeline Web Dashboard Server
Provides REST APIs, HTTP Range video streaming, and serves the frontend platform.
Zero external pip dependencies (built on Python standard library).
"""

import os
import re
import sys
import json
import time
import uuid
import shutil
import socket
import inspect
import logging
import mimetypes
import subprocess
import threading
from pathlib import Path
from typing import Any, Optional
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs, unquote, quote

# Base directories & unified M:-isolated paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from shared.paths import (
    configure_m_drive_isolation,
    DATA_DIR,
    INPUT_VIDEOS_DIR,
    OUTPUT_SHORTS_DIR,
    NARRATIVE_RENDERS_DIR,
    TMP_DIR,
    STAGING_DIR,
    GENERATIVE_STATUS_PATH,
    PIPELINE_STATUS_PATH,
    STUDIO_CONFIG_PATH,
    PUBLICATION_HISTORY_PATH,
    DAEMON_CONFIG_PATH,
    REVIEW_QUEUE_PATH,
    ANALYTICS_LEDGER_PATH,
)
from shared.schemas import GenerativeStoryRequest
from shared.nats_subjects import GENERATIVE_STORY
from wsl2_gpu.media_tools import (
    probe_video as media_probe_video,
    probe_dimensions,
    probe_media_streams,
)

configure_m_drive_isolation()

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
LEGACY_APP_CONFIG_PATH = os.path.join(DATA_DIR, "app_config.json")

_ALLOWED_MEDIA_EXTS = frozenset({".mp4", ".mkv", ".mov", ".webm", ".jpg", ".jpeg", ".png", ".webp"})
_ALLOWED_FRAMING_MODES = frozenset({
    "AUTO",
    "CINEMATIC_3ZONE_916",
    "SMART_PORTRAIT_PAN",
    "SQUARE_REACTION_11",
})
_MAX_RECENT_LOGS = 200

_STATE_LOCK = threading.Lock()
_PROBE_CACHE: dict = {}


def _append_live_log_locked(entry: dict) -> None:
    """Appends a log entry to LIVE_STATE['recent_logs'] and bounds history (caller must hold _STATE_LOCK)."""
    logs = LIVE_STATE.setdefault("recent_logs", [])
    logs.append(entry)
    if len(logs) > _MAX_RECENT_LOGS:
        del logs[:-_MAX_RECENT_LOGS]


def _is_allowed_media_file(file_path: str) -> bool:
    """Returns True iff `file_path` has a permitted media/thumbnail extension."""
    return os.path.splitext(file_path)[1].lower() in _ALLOWED_MEDIA_EXTS

# Pipeline tracking state
LIVE_STATE = {
    "status": "idle",             # idle | processing | completed | failed
    "current_stage": "idle",      # phase1_asr | phase2_vlm_editorial | phase3_render | idle
    "active_video": None,
    "active_video_name": None,
    "stage_start_time": None,
    "pipeline_start_time": None,
    "active_clip_index": 0,
    "total_clips": 4,
    "successful_shorts": 0,
    "failed_shorts": 0,
    "elapsed_seconds": 0.0,
    "estimated_remaining_seconds": 0.0,
    "stage_benchmarks": {
        "phase1_asr": 60.0,
        "phase2_vlm_editorial": 90.0,
        "phase3_render": 120.0
    },
    "recent_logs": [],
    "generative_state": {
        "status": "idle",
        "job_id": None,
        "story_title": "",
        "genre": "PHOTOREAL_CINEMATIC",
        "style": None,
        "narrative_mode": "SINGLE_CONTINUOUS_STORY",
        "target_duration_sec": 60.0,
        "current_shot": 0,
        "total_shots": 0,
        "current_stage": "idle",
        "master_video_path": None,
        "video_url": None,
        "thumbnail_url": None,
        "scene_clips": [],
        "shots": [],
        "elapsed_seconds": 0.0,
        "started_at": None,
        "recent_logs": [],
        "error": None,
    },
}


def _map_container_path(path_str: Optional[str]) -> Optional[str]:
    """Maps container `/data/...` paths to host DATA_DIR when running on Windows host."""
    if not path_str:
        return path_str
    if os.path.exists(path_str):
        return path_str
    norm = path_str.replace("\\", "/")
    if norm.startswith("/data/"):
        rel = norm[len("/data/"):].replace("/", os.sep)
        mapped = os.path.join(DATA_DIR, rel)
        return mapped
    return path_str


def _write_json_atomic(path: str, payload: Any) -> None:
    """Atomically writes JSON to `path` via temp file + os.replace."""
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = os.path.join(parent, f".{os.path.basename(path)}.{threading.get_ident()}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)


def _read_json_safe(path: str) -> Optional[Any]:
    """Reads JSON from `path` safely, returning None if missing or invalid."""
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _is_torch_cuda_available() -> bool:
    """Returns True if PyTorch CUDA is usable in the current Python runtime."""
    try:
        import torch  # type: ignore
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _is_container_running(container_name: str = "aether-orchestrator") -> bool:
    """Checks whether the given Docker container is actively running."""
    try:
        res = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", container_name],
            capture_output=True,
            text=True,
            timeout=3,
        )
        return res.returncode == 0 and res.stdout.strip().lower() == "true"
    except Exception:
        return False


def _is_nats_reachable(nats_url: str, timeout: float = 1.5) -> bool:
    """Quick TCP check for NATS server reachability."""
    try:
        parsed = urlparse(nats_url if "://" in nats_url else f"nats://{nats_url}")
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 4222
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except Exception:
        return False


def _load_studio_config() -> dict:
    """Loads studio configuration from STUDIO_CONFIG_PATH (falling back to legacy app_config.json)."""
    default_config = {
        "target_shorts_count": 4,
        "min_duration": 50.0,
        "max_duration": 60.0,
        "vlm_persona": "VIRAL_HOOK",
        "whisper_language": "auto",
        "bgm_track": "none",
        "bgm_ducking_db": -18.0,
        "theme": "dark",
        "operating_mode": "review_first",
        "daily_quota_limit": 4,
    }
    for cfg_path in (STUDIO_CONFIG_PATH, LEGACY_APP_CONFIG_PATH):
        loaded = _read_json_safe(cfg_path)
        if isinstance(loaded, dict):
            default_config.update(loaded)
            break
    return default_config


def _resolve_generative_urls(state: dict) -> dict:
    """Ensures video_url and thumbnail_url are resolved for a generative job state."""
    job_id = str(state.get("job_id") or "").strip()
    clean_id = job_id[4:] if job_id.startswith("job_") else job_id
    master_raw = state.get("master_video_path")
    mapped_master = _map_container_path(master_raw) if master_raw else None

    if mapped_master and os.path.isfile(mapped_master):
        base_narr = os.path.abspath(NARRATIVE_RENDERS_DIR)
        abs_master = os.path.abspath(mapped_master)
        try:
            if os.path.commonpath([abs_master, base_narr]) == base_narr:
                rel = os.path.relpath(abs_master, base_narr).replace("\\", "/")
                parts = rel.split("/")
                if len(parts) >= 2:
                    folder_id = parts[0][4:] if parts[0].startswith("job_") else parts[0]
                    fname = "/".join(parts[1:])
                    if not state.get("video_url"):
                        state["video_url"] = f"/api/media/narrative/{quote(folder_id)}/{quote(fname)}"
                    if not state.get("thumbnail_url"):
                        thumb_cand = os.path.join(os.path.dirname(abs_master), "thumbnail.jpg")
                        if os.path.isfile(thumb_cand):
                            state["thumbnail_url"] = f"/api/media/narrative/{quote(folder_id)}/thumbnail.jpg"
            elif not state.get("video_url"):
                state["video_url"] = f"/api/shorts/stream?name={quote(os.path.basename(abs_master))}"
        except ValueError:
            if not state.get("video_url"):
                state["video_url"] = f"/api/shorts/stream?name={quote(os.path.basename(abs_master))}"
    elif clean_id and state.get("status") == "completed" and not state.get("video_url"):
        cand_dir = os.path.join(NARRATIVE_RENDERS_DIR, f"job_{clean_id}")
        cand_mp4 = os.path.join(cand_dir, "master_narrative_short_1080p30.mp4")
        if os.path.isfile(cand_mp4):
            state["master_video_path"] = cand_mp4
            state["video_url"] = f"/api/media/narrative/{quote(clean_id)}/master_narrative_short_1080p30.mp4"
            if os.path.isfile(os.path.join(cand_dir, "thumbnail.jpg")):
                state["thumbnail_url"] = f"/api/media/narrative/{quote(clean_id)}/thumbnail.jpg"
    return state


def _sync_generative_state_locked() -> dict:
    """Synchronizes LIVE_STATE['generative_state'] with GENERATIVE_STATUS_PATH under _STATE_LOCK."""
    gs = LIVE_STATE.setdefault("generative_state", {})
    disk = _read_json_safe(GENERATIVE_STATUS_PATH)
    if isinstance(disk, dict):
        cur_job = gs.get("job_id")
        disk_job = disk.get("job_id")
        cur_status = gs.get("status", "idle")
        cur_started = float(gs.get("started_at") or 0.0)
        disk_ts = float(disk.get("timestamp") or disk.get("updated_at") or 0.0)
        should_sync = (
            cur_status == "idle"
            or (disk_job and disk_job == cur_job)
            or (disk_job and disk_ts >= cur_started and cur_started > 0)
            or (not cur_job and bool(disk_job))
        )
        if should_sync:
            for key in (
                "status", "job_id", "story_title", "genre", "style", "narrative_mode",
                "target_duration_sec", "current_shot", "total_shots", "current_stage",
                "master_video_path", "video_url", "thumbnail_url", "scene_clips",
                "shots", "elapsed_seconds", "started_at", "recent_logs", "error",
            ):
                if key in disk and (disk[key] is not None or key in ("style", "error")):
                    gs[key] = disk[key]
            # Explicitly propagate cleared error when disk status succeeded
            if disk.get("status") in ("processing", "completed") and "error" not in disk:
                gs["error"] = None

    if gs.get("status") == "processing":
        started = gs.get("started_at") or gs.get("pipeline_start_time")
        if started:
            gs["elapsed_seconds"] = round(max(0.0, time.time() - float(started)), 1)

    _resolve_generative_urls(gs)
    return dict(gs)


def probe_video(path: str) -> dict:
    """Probes video metadata via wsl2_gpu.media_tools with (path, mtime, size) caching."""
    try:
        st = os.stat(path)
        cache_key = (os.path.abspath(path), st.st_mtime, st.st_size)
        if cache_key in _PROBE_CACHE:
            return dict(_PROBE_CACHE[cache_key])
    except OSError:
        cache_key = None

    raw = media_probe_video(path)
    dur = float(raw.get("duration", 0.0) or 0.0)
    size_b = int(raw.get("size_bytes", 0) or (os.path.getsize(path) if os.path.exists(path) else 0))
    result = {
        "duration": round(dur, 2),
        "duration_formatted": f"{int(dur // 60):02d}:{int(dur % 60):02d}" if dur > 0 else "--:--",
        "size_bytes": size_b,
        "size_mb": round(size_b / (1024 * 1024), 1),
        "width": int(raw.get("width", 0) or 0),
        "height": int(raw.get("height", 0) or 0),
        "codec": str(raw.get("codec") or "unknown"),
        "fps": float(raw.get("fps", 0.0) or 0.0),
        "is_valid": bool(raw.get("is_valid", False)),
        "has_video": bool(raw.get("has_video", False)),
        "has_audio": bool(raw.get("has_audio", False)),
        "video_bit_rate": int(raw.get("video_bit_rate", 0) or 0),
        "audio_bit_rate": int(raw.get("audio_bit_rate", 0) or 0),
    }

    if cache_key is not None:
        if len(_PROBE_CACHE) > 512:
            _PROBE_CACHE.clear()
        _PROBE_CACHE[cache_key] = dict(result)
    return result

def classify_video_content(probe: dict, filename: str = "") -> dict:
    """
    Smart Content Profiler: Evaluates duration, aspect ratio, resolution, and filename
    to automatically classify the video's genre and narrative structure.
    """
    dur = probe.get("duration", 0.0)
    w = probe.get("width", 0)
    h = probe.get("height", 0)
    aspect = (w / h) if (w > 0 and h > 0) else 1.777
    fn_lower = filename.lower()

    # 0. Stand-Up Comedy / Solo Stage Performance (e.g. Ravi Gupta, stand-up specials)
    stage_indicators = (
        "stand-up", "standup", "comedy", "comedian", "stand up",
        "ravi gupta", "bassi", "zakir", "bhuvan", "monologue", "special", "open mic"
    )
    if any(ind in fn_lower for ind in stage_indicators):
        return {
            "type": "STAGE_PERFORMANCE",
            "icon": "🎭",
            "label": "Stand-up / Stage Show",
            "description": f"Solo stage performance ({round(dur / 60, 1)}m) • Prohibits split-screen, locks speaker tight framing",
            "recommended_persona": "VIRAL_HOOK"
        }

    # 1. Feature Movie / Cinematic Drama: Long duration (>= 45 min)
    if dur >= 2700.0 or "movie" in fn_lower or "film" in fn_lower:
        return {
            "type": "FEATURE_MOVIE",
            "icon": "🎬",
            "label": "Feature Film / Movie",
            "description": f"Cinematic narrative ({round(dur / 60, 1)}m) • Multi-batch capable (30+ potential shorts)",
            "recommended_persona": "CINEMATIC_DRAMA"
        }

    # 2. Tech Screencast / Software Demo
    if "tutorial" in fn_lower or "demo" in fn_lower or "screen" in fn_lower or "code" in fn_lower:
        return {
            "type": "TECH_SCREENCAST",
            "icon": "💻",
            "label": "Tech Screencast / Demo",
            "description": "Software UI demonstration & technical walk-through",
            "recommended_persona": "TECH_DEMO"
        }

    # 3. Podcast / Dialogue Interview (15 min - 45 min)
    if 900.0 <= dur < 2700.0 or "podcast" in fn_lower or "interview" in fn_lower or "talk" in fn_lower:
        return {
            "type": "PODCAST_INTERVIEW",
            "icon": "🎙️",
            "label": "Podcast / Interview",
            "description": f"Multi-speaker conversational dialogue ({round(dur / 60, 1)}m)",
            "recommended_persona": "FAST_PACED"
        }

    # 4. Short-Form or Medium Video
    if dur < 900.0:
        return {
            "type": "SHORT_SEGMENT",
            "icon": "⚡",
            "label": "Clip / Highlight",
            "description": f"Short segment ({round(dur / 60, 1)}m) • Ideal for 1-4 high-hook shorts",
            "recommended_persona": "VIRAL_HOOK"
        }

    return {
        "type": "GENERAL_VIDEO",
        "icon": "📹",
        "label": "General Video",
        "description": f"Standard media ({round(dur / 60, 1)}m)",
        "recommended_persona": "VIRAL_HOOK"
    }

def get_gpu_telemetry() -> dict:
    """Reads GPU memory usage and utilization via nvidia-smi."""
    try:
        cmd = [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits"
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
        if res.returncode == 0 and res.stdout.strip():
            parts = [p.strip() for p in res.stdout.strip().split(",")]
            if len(parts) >= 6:
                total_mb = float(parts[1])
                used_mb = float(parts[2])
                return {
                    "available": True,
                    "name": parts[0],
                    "total_mb": round(total_mb, 1),
                    "used_mb": round(used_mb, 1),
                    "free_mb": round(float(parts[3]), 1),
                    "usage_percent": round((used_mb / max(1.0, total_mb)) * 100.0, 1),
                    "gpu_util_percent": int(parts[4]),
                    "temp_c": int(parts[5])
                }
    except Exception:
        pass
    return {
        "available": False,
        "name": "NVIDIA GPU (Offline/Container)",
        "total_mb": 16384,
        "used_mb": 3584,
        "free_mb": 12800,
        "usage_percent": 21.9,
        "gpu_util_percent": 0,
        "temp_c": 52
    }


class AetherDashboardHandler(BaseHTTPRequestHandler):
    """Custom HTTP handler serving dashboard static assets, REST APIs, and HTTP Range streaming."""

    def log_message(self, format, *args):
        # Clean console logging
        sys.stderr.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {args[0]} {args[1]}\n")

    def end_headers(self):
        # Enable CORS for local testing
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Range")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        # ── Route 1: Serve Dashboard Frontend ──
        if path in ("/", "/index.html", "/dashboard"):
            index_path = os.path.join(STATIC_DIR, "index.html")
            if os.path.exists(index_path):
                self._serve_file(index_path, "text/html; charset=utf-8")
            else:
                self._send_json({"error": "Dashboard index.html not found"}, 404)
            return

        # ── Route 2: GET /api/status ──
        if path == "/api/status":
            now = time.time()
            with _STATE_LOCK:
                disk_state = _read_json_safe(PIPELINE_STATUS_PATH)
                if isinstance(disk_state, dict):
                    ts = float(disk_state.get("timestamp", 0.0) or 0.0)
                    if (now - ts) < 21600.0:
                        LIVE_STATE["status"] = disk_state.get("status", LIVE_STATE["status"])
                        LIVE_STATE["current_stage"] = disk_state.get("current_stage", LIVE_STATE["current_stage"])
                        LIVE_STATE["pipeline_start_time"] = disk_state.get("pipeline_start_time", LIVE_STATE["pipeline_start_time"])
                        LIVE_STATE["stage_start_time"] = disk_state.get("stage_start_time", LIVE_STATE["stage_start_time"])
                        if "active_clip_index" in disk_state:
                            LIVE_STATE["active_clip_index"] = int(disk_state.get("active_clip_index") or 0)
                        if "total_clips" in disk_state:
                            LIVE_STATE["total_clips"] = int(disk_state.get("total_clips") or LIVE_STATE.get("total_clips", 4))
                        if "successful_shorts" in disk_state:
                            LIVE_STATE["successful_shorts"] = int(disk_state.get("successful_shorts") or 0)
                        if "failed_shorts" in disk_state:
                            LIVE_STATE["failed_shorts"] = int(disk_state.get("failed_shorts") or 0)
                        if disk_state.get("status") == "completed" and "active_clip_index" not in disk_state:
                            LIVE_STATE["active_clip_index"] = int(
                                disk_state.get("successful_shorts") or LIVE_STATE.get("total_clips", 4)
                            )
                        if disk_state.get("error"):
                            LIVE_STATE["error"] = disk_state.get("error")
                        elif disk_state.get("status") in ("processing", "completed"):
                            LIVE_STATE.pop("error", None)
                        if disk_state.get("source_path"):
                            LIVE_STATE["active_video"] = _map_container_path(disk_state.get("source_path"))
                            LIVE_STATE["active_video_name"] = os.path.basename(disk_state.get("source_path"))

                if LIVE_STATE["status"] == "processing" and LIVE_STATE["pipeline_start_time"]:
                    elapsed = now - float(LIVE_STATE["pipeline_start_time"])
                    LIVE_STATE["elapsed_seconds"] = round(max(0.0, elapsed), 1)

                    benchmarks = LIVE_STATE["stage_benchmarks"]
                    current_stage = LIVE_STATE["current_stage"]
                    stage_elapsed = (now - float(LIVE_STATE["stage_start_time"])) if LIVE_STATE["stage_start_time"] else 0.0

                    if current_stage == "queued":
                        rem = benchmarks["phase1_asr"] + benchmarks["phase2_vlm_editorial"] + benchmarks["phase3_render"]
                    elif current_stage == "phase1_asr":
                        rem = max(5.0, benchmarks["phase1_asr"] - stage_elapsed) + benchmarks["phase2_vlm_editorial"] + benchmarks["phase3_render"]
                    elif current_stage == "phase2_vlm_editorial":
                        rem = max(5.0, benchmarks["phase2_vlm_editorial"] - stage_elapsed) + benchmarks["phase3_render"]
                    elif current_stage == "phase3_render":
                        rem = max(5.0, benchmarks["phase3_render"] - stage_elapsed)
                    else:
                        rem = 0.0
                    LIVE_STATE["estimated_remaining_seconds"] = round(rem, 1)

                state_snapshot = {k: v for k, v in LIVE_STATE.items() if k != "generative_state"}

            payload = {
                **state_snapshot,
                "gpu": get_gpu_telemetry(),
                "server_time": now,
            }
            self._send_json(payload)
            return

        # ── Route 3: GET /api/videos (Dynamic Directory Browser & Smart Classifier) ──
        if path == "/api/videos":
            q_params = parse_qs(parsed.query)
            target_folder = q_params.get("folder", [INPUT_VIDEOS_DIR])[0].strip()

            # Path sanitization: resolve and verify directory exists (Docker /data mount aware)
            try:
                norm_target = target_folder.replace("\\", "/").lstrip("./")
                if not target_folder or norm_target == "data/input_videos":
                    real_dir = INPUT_VIDEOS_DIR
                elif norm_target.startswith("data/"):
                    rel_sub = norm_target[len("data/"):]
                    real_dir = os.path.abspath(os.path.join(DATA_DIR, rel_sub))
                    if not os.path.isdir(real_dir):
                        real_dir = INPUT_VIDEOS_DIR
                else:
                    real_dir = os.path.abspath(os.path.realpath(target_folder))
                    if not os.path.isdir(real_dir):
                        alt_dir = os.path.abspath(os.path.join(DATA_DIR, target_folder))
                        real_dir = alt_dir if os.path.isdir(alt_dir) else INPUT_VIDEOS_DIR
            except Exception:
                real_dir = INPUT_VIDEOS_DIR

            videos = []
            if os.path.exists(real_dir):
                try:
                    for f in sorted(os.listdir(real_dir)):
                        # Ignore partial / temporary download files
                        if f.endswith((".part", ".ytdl", ".tmp", ".temp")):
                            continue
                        if f.lower().endswith((".mp4", ".mkv", ".mov", ".webm", ".avi")):
                            full_p = os.path.join(real_dir, f)
                            try:
                                meta = probe_video(full_p)
                                profile = classify_video_content(meta, filename=f)
                                mtime = os.path.getmtime(full_p)
                                videos.append({
                                    "filename": f,
                                    "path": full_p,
                                    "modified_at": mtime,
                                    "content_profile": profile,
                                    **meta
                                })
                            except Exception:
                                pass
                except Exception as e:
                    logging.getLogger("AetherWebServer").warning(f"Error scanning directory {real_dir}: {e}")

            self._send_json({
                "videos": videos,
                "count": len(videos),
                "folder": real_dir,
                "is_default_folder": (real_dir == INPUT_VIDEOS_DIR)
            })
            return

        # ── Route: GET /api/autonomous_telemetry (Cockpit Telemetry Hub) ──
        if path == "/api/autonomous_telemetry":
            now = time.time()
            gpu_data = get_gpu_telemetry()

            # Read-only publication history lookup (never write to publication_history.json)
            history = _read_json_safe(PUBLICATION_HISTORY_PATH)
            if not isinstance(history, list):
                history = []

            day_cutoff = now - 86400.0
            day_pubs = [p for p in history if p.get("timestamp", 0.0) >= day_cutoff]
            units_used = sum(p.get("quota_units_used", 1600) for p in day_pubs)

            # Count total certified shorts
            total_shorts_certified = 0
            if os.path.exists(OUTPUT_SHORTS_DIR):
                for hash_dir in os.listdir(OUTPUT_SHORTS_DIR):
                    if hash_dir == "ai_generative_stories":
                        continue
                    p = os.path.join(OUTPUT_SHORTS_DIR, hash_dir)
                    if os.path.isdir(p):
                        total_shorts_certified += len([f for f in os.listdir(p) if f.startswith("short_") and f.endswith(".mp4")])

            # Count downloaded source videos
            total_videos_count = 0
            if os.path.exists(INPUT_VIDEOS_DIR):
                total_videos_count = len([f for f in os.listdir(INPUT_VIDEOS_DIR) if f.lower().endswith((".mp4", ".mkv", ".mov", ".webm", ".avi"))])

            with _STATE_LOCK:
                op_mode = LIVE_STATE.get("operating_mode", "review_first")
                cur_stage = LIVE_STATE.get("current_stage", "idle")
                act_vid = LIVE_STATE.get("active_video_name", None)
                pulse_st = LIVE_STATE.get("pulse_status", "PULSE_IDLE")
                logs_tail = list(LIVE_STATE.get("recent_logs", []))[-10:]

            self._send_json({
                "pulse_status": pulse_st,
                "next_pulse_seconds": max(0, int(1800.0 - (now % 1800.0))),
                "total_videos_downloaded": total_videos_count,
                "total_shorts_certified": total_shorts_certified,
                "total_shorts_published": len(history),
                "daily_uploads_count": len(day_pubs),
                "daily_quota_used": units_used,
                "daily_quota_max": 10000,
                "operating_mode": op_mode,
                "pipeline_stage": cur_stage,
                "active_video": act_vid,
                "gpu": gpu_data,
                "recent_logs": logs_tail,
            })
            return

        # ── Route 4: GET /api/shorts ──
        if path == "/api/shorts":
            all_shorts = []
            if os.path.exists(OUTPUT_SHORTS_DIR):
                for hash_dir in sorted(os.listdir(OUTPUT_SHORTS_DIR)):
                    if hash_dir == "ai_generative_stories":
                        continue
                    h_path = os.path.join(OUTPUT_SHORTS_DIR, hash_dir)
                    if not os.path.isdir(h_path):
                        continue
                    meta_path = os.path.join(h_path, "metadata.json")
                    meta_data = _read_json_safe(meta_path) or {}
                    source_path_raw = str(meta_data.get("source_path") or "")
                    source_filename = os.path.basename(source_path_raw) if source_path_raw else ""

                    # List all short_<N>.mp4 files dynamically in numeric order
                    short_files = []
                    for fname in os.listdir(h_path):
                        m = re.match(r"^short_(\d+)\.mp4$", fname)
                        if m:
                            short_files.append((int(m.group(1)), fname))
                    for idx, vid_name in sorted(short_files):
                        vid_path = os.path.join(h_path, vid_name)
                        if os.path.exists(vid_path):
                            thumb_name = f"thumbnail_{idx}.jpg"
                            thumb_path = os.path.join(h_path, thumb_name)
                            ed_shorts = meta_data.get("editorial_shorts", [])
                            short_info = ed_shorts[idx - 1] if (len(ed_shorts) >= idx) else {}

                            stat = os.stat(vid_path)
                            v_meta = probe_video(vid_path)
                            real_dur = v_meta.get("duration", 0.0) or short_info.get("duration_seconds", 55.0)
                            w_res = v_meta.get("width", 1080) or 1080
                            h_res = v_meta.get("height", 1920) or 1920
                            all_shorts.append({
                                "hash": hash_dir,
                                "clip_index": idx,
                                "filename": vid_name,
                                "source_filename": source_filename,
                                "is_valid": bool(v_meta.get("is_valid", False)),
                                "title": short_info.get("title", f"Short {idx}"),
                                "start_time": short_info.get("start_time_seconds", 0.0),
                                "end_time": short_info.get("end_time_seconds", 0.0),
                                "duration_seconds": round(real_dur, 2),
                                "size_mb": round(stat.st_size / (1024 * 1024), 2),
                                "video_url": f"/api/media/{hash_dir}/{vid_name}",
                                "thumbnail_url": f"/api/media/{hash_dir}/{thumb_name}" if os.path.exists(thumb_path) else None,
                                "created_at": time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(stat.st_mtime)),
                                "sync_delta_ms": short_info.get("sync_delta_ms", 0.33),
                                "resolution": f"{w_res}x{h_res}",
                                "aspect_ratio": "9:16",
                                "framing_mode": short_info.get("framing_mode", meta_data.get("framing_mode", "AUTO")),
                                "hook_score": short_info.get("hook_score", 0.88),
                                "retention_score": short_info.get("retention_score", 0.85),
                            })
            self._send_json({"shorts": all_shorts, "count": len(all_shorts)})
            return

        # ── Route 5: GET /api/mode (Daemon Operating Mode) ──
        if path == "/api/mode":
            cfg = _read_json_safe(DAEMON_CONFIG_PATH) or {}
            mode = cfg.get("mode", "review_first")
            self._send_json({"mode": mode})
            return

        # ── Route 6: GET /api/review_queue (Human Review Queue) ──
        if path == "/api/review_queue":
            queue = _read_json_safe(REVIEW_QUEUE_PATH)
            if not isinstance(queue, list):
                queue = []
            self._send_json({"queue": queue, "count": len(queue)})
            return

        # ── Route 7: GET /api/quota (YouTube Data API v3 Quota Meter) ──
        if path == "/api/quota":
            history = _read_json_safe(PUBLICATION_HISTORY_PATH)
            if not isinstance(history, list):
                history = []
            now = time.time()
            day_cutoff = now - 86400.0
            day_pubs = [p for p in history if p.get("timestamp", 0.0) >= day_cutoff]
            units_used = sum(p.get("quota_units_used", 1600) for p in day_pubs)
            daily_budget = 10000
            self._send_json({
                "units_used": units_used,
                "daily_budget": daily_budget,
                "units_remaining": max(0, daily_budget - units_used),
                "uploads_today": len(day_pubs),
                "max_uploads_per_day": 4,
                "reset_in_seconds": max(0, int(86400.0 - (now % 86400.0)))
            })
            return

        # ── Route 8: GET /api/trends (Real-Time Safe Trending Topics) ──
        if path == "/api/trends":
            try:
                from wsl2_gpu.trending_spoke import fetch_google_trends
                topics = fetch_google_trends("US")
                self._send_json({
                    "topics": [t.to_dict() for t in topics[:8]],
                    "count": len(topics[:8])
                })
            except Exception as e:
                self._send_json({"topics": [], "error": str(e)}, 200)
            return

        # ── Route: GET /api/trends/candidates ──
        if path == "/api/trends/candidates":
            try:
                from wsl2_gpu.trending_spoke import search_candidate_videos_for_topic
                q_params = parse_qs(parsed.query)
                topic = q_params.get("topic", [""])[0]
                candidates = search_candidate_videos_for_topic(topic, max_results=3) if topic else []
                self._send_json({"candidates": candidates, "topic": topic})
            except Exception as e:
                self._send_json({"candidates": [], "error": str(e)}, 200)
            return

        # ── Route: GET /api/syndication_package ──
        if path == "/api/syndication_package":
            try:
                from wsl2_gpu.publisher_spoke import generate_syndication_package
                q_params = parse_qs(parsed.query)
                title = q_params.get("title", ["Cinematic Short"])[0]
                playlist_id = q_params.get("playlist_id", [None])[0]
                pkg = generate_syndication_package(raw_title=title, playlist_id=playlist_id)
                self._send_json({"status": "success", "package": pkg})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, 500)
            return

        # ── Route 9: GET /api/analytics (Closed-Loop Retention Memory & Exemplars) ──
        if path == "/api/analytics":
            try:
                from wsl2_gpu.retention_learner import load_learning_memory
                memory = load_learning_memory()
                ledger = _read_json_safe(ANALYTICS_LEDGER_PATH)
                if not isinstance(ledger, list):
                    ledger = []
                self._send_json({
                    "learning_memory": memory,
                    "ledger": ledger[-10:],
                    "exemplars_count": len(memory.get("high_retention_exemplars", []))
                })
            except Exception as e:
                self._send_json({"error": str(e)}, 500)
            return

        # ── Route 10: GET /api/config (Platform User Configuration) ──
        if path == "/api/config":
            self._send_json(_load_studio_config())
            return

        # ── Route: GET /api/generative/status (Division 1 Narrative Telemetry) ──
        if path == "/api/generative/status":
            with _STATE_LOCK:
                gen_state = _sync_generative_state_locked()
            self._send_json(gen_state)
            return

        # ── Route: GET /api/generative/videos (Division 1 Completed 1-Min Narrative Gallery) ──
        if path == "/api/generative/videos":
            videos = []
            # 1. Scan NARRATIVE_RENDERS_DIR/job_* for completed master MP4s
            if os.path.exists(NARRATIVE_RENDERS_DIR):
                for entry in os.listdir(NARRATIVE_RENDERS_DIR):
                    job_dir = os.path.join(NARRATIVE_RENDERS_DIR, entry)
                    if not os.path.isdir(job_dir) or not entry.startswith("job_"):
                        continue
                    clean_job_id = entry[4:]
                    meta = _read_json_safe(os.path.join(job_dir, "metadata.json")) or {}
                    cand_mp4 = None
                    if meta.get("master_video_path"):
                        mapped = _map_container_path(meta["master_video_path"])
                        if mapped and os.path.isfile(mapped):
                            cand_mp4 = mapped
                    if cand_mp4 is None:
                        default_mp4 = os.path.join(job_dir, "master_narrative_short_1080p30.mp4")
                        if os.path.isfile(default_mp4):
                            cand_mp4 = default_mp4
                        else:
                            masters = sorted(
                                f for f in os.listdir(job_dir)
                                if f.startswith("master_") and f.lower().endswith(".mp4")
                            )
                            if masters:
                                cand_mp4 = os.path.join(job_dir, masters[0])
                    if not cand_mp4 or not os.path.isfile(cand_mp4):
                        continue

                    fname = os.path.basename(cand_mp4)
                    stat = os.stat(cand_mp4)
                    v_meta = probe_video(cand_mp4)
                    if not v_meta.get("is_valid") and stat.st_size <= 0:
                        continue
                    w_res = v_meta.get("width", 0) or 1080
                    h_res = v_meta.get("height", 0) or 1920
                    thumb_url = None
                    for tname in ("thumbnail.jpg", "thumbnail.png"):
                        if os.path.isfile(os.path.join(job_dir, tname)):
                            thumb_url = f"/api/media/narrative/{quote(clean_job_id)}/{quote(tname)}"
                            break
                    videos.append({
                        "job_id": clean_job_id,
                        "filename": fname,
                        "story_title": meta.get("story_title") or meta.get("title") or f"Narrative {clean_job_id}",
                        "style": meta.get("style") or meta.get("genre"),
                        "genre": meta.get("genre") or "PHOTOREAL_CINEMATIC",
                        "duration_seconds": round(float(v_meta.get("duration", 0.0) or meta.get("duration_seconds", 0.0)), 2),
                        "resolution": f"{w_res}x{h_res}",
                        "size_mb": round(stat.st_size / (1024 * 1024), 2),
                        "video_url": f"/api/media/narrative/{quote(clean_job_id)}/{quote(fname)}",
                        "thumbnail_url": thumb_url,
                        "created_at": meta.get("created_at") or time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
                        "is_valid": bool(v_meta.get("is_valid", False)),
                        "_mtime": stat.st_mtime,
                    })

            # 2. Scan legacy OUTPUT_SHORTS_DIR/ai_generative_stories top-level MP4s
            legacy_dir = os.path.join(OUTPUT_SHORTS_DIR, "ai_generative_stories")
            if os.path.isdir(legacy_dir):
                for fname in sorted(os.listdir(legacy_dir)):
                    if not fname.lower().endswith(".mp4"):
                        continue
                    fpath = os.path.join(legacy_dir, fname)
                    if not os.path.isfile(fpath):
                        continue
                    stat = os.stat(fpath)
                    v_meta = probe_video(fpath)
                    if not v_meta.get("is_valid") and stat.st_size <= 0:
                        continue
                    w_res = v_meta.get("width", 0) or 1080
                    h_res = v_meta.get("height", 0) or 1920
                    stem = os.path.splitext(fname)[0]
                    pretty_title = stem.replace("_", " ").strip().title()
                    videos.append({
                        "job_id": f"legacy_{stem}",
                        "filename": fname,
                        "story_title": pretty_title,
                        "style": "Legacy Story",
                        "genre": "LEGACY",
                        "duration_seconds": round(float(v_meta.get("duration", 0.0)), 2),
                        "resolution": f"{w_res}x{h_res}",
                        "size_mb": round(stat.st_size / (1024 * 1024), 2),
                        "video_url": f"/api/shorts/stream?path={quote('ai_generative_stories/' + fname)}",
                        "thumbnail_url": None,
                        "created_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
                        "is_valid": bool(v_meta.get("is_valid", False)),
                        "_mtime": stat.st_mtime,
                    })

            videos.sort(key=lambda item: item.get("_mtime", 0.0), reverse=True)
            for item in videos:
                item.pop("_mtime", None)
            self._send_json({"videos": videos, "count": len(videos)})
            return

        # ── Route 11: GET /api/extraction_memory (Timeline Coverage & Past Batches) ──
        if path.startswith("/api/extraction_memory"):
            query = parse_qs(parsed.query)
            video_name = query.get("video_name", [None])[0]
            video_hash = query.get("hash", [None])[0]

            from wsl2_gpu.extraction_memory import get_video_extraction_summary, load_extraction_ledger
            if video_name:
                target_path = video_name if os.path.exists(video_name) else os.path.join(INPUT_VIDEOS_DIR, video_name)
                summary = get_video_extraction_summary(target_path)
                self._send_json(summary)
            elif video_hash:
                ledger = load_extraction_ledger()
                rec = ledger.get(video_hash)
                if not rec:
                    self._send_json({
                        "exists": False,
                        "hash": video_hash,
                        "total_shorts_generated": 0,
                        "batches_count": 0,
                        "coverage_percent": 0.0,
                        "batches": [],
                    })
                else:
                    total_extracted_time = sum((e - s) for s, e in rec.get("extracted_intervals", []))
                    dur = max(1.0, float(rec.get("video_duration_seconds", 1.0)))
                    self._send_json({
                        "exists": True,
                        "hash": video_hash,
                        "source_file": rec.get("source_file", ""),
                        "video_duration_seconds": dur,
                        "total_shorts_generated": rec.get("total_shorts_generated", 0),
                        "batches_count": len(rec.get("batches", [])),
                        "coverage_percent": min(100.0, round((total_extracted_time / dur) * 100.0, 1)),
                        "extracted_intervals": rec.get("extracted_intervals", []),
                        "batches": rec.get("batches", []),
                    })
            else:
                self._send_json({"error": "Missing video_name or hash parameter"}, 400)
            return

        # ── Route 11b: GET /api/shorts/stream (?path=... | ?job_id=...&name=... | ?name=...) ──
        if path == "/api/shorts/stream":
            query = parse_qs(parsed.query)
            req_path = unquote((query.get("path", [""])[0] or "").strip())
            req_job_id = unquote((query.get("job_id", [""])[0] or "").strip())
            req_name_raw = unquote((query.get("name", [""])[0] or "").strip())
            req_name = os.path.basename(req_name_raw) if req_name_raw else ""

            if not req_path and not req_job_id and not req_name:
                self._send_json({"error": "Missing path, job_id, or name parameter"}, 400)
                return

            found_media = None
            allowed_bases = [
                os.path.abspath(OUTPUT_SHORTS_DIR),
                os.path.abspath(NARRATIVE_RENDERS_DIR),
                os.path.abspath(INPUT_VIDEOS_DIR),
            ]

            if req_path:
                if not _is_allowed_media_file(req_path):
                    self._send_json({"error": "Forbidden file type"}, 403)
                    return
                rel_clean = req_path.replace("\\", "/").lstrip("/")
                if os.path.isabs(req_path):
                    abs_req = os.path.abspath(os.path.normpath(_map_container_path(req_path) or req_path))
                    in_allowed_base = False
                    for base_dir in allowed_bases:
                        try:
                            if os.path.commonpath([abs_req, base_dir]) == base_dir:
                                in_allowed_base = True
                                break
                        except ValueError:
                            continue
                    if not in_allowed_base:
                        self._send_json({"error": "Forbidden path access"}, 403)
                        return
                    if os.path.isfile(abs_req) and _is_allowed_media_file(abs_req):
                        found_media = abs_req
                else:
                    # Reject explicit parent traversal before searching
                    if ".." in Path(rel_clean).parts:
                        self._send_json({"error": "Forbidden path access"}, 403)
                        return
                    for base_dir in allowed_bases:
                        cand = os.path.abspath(os.path.normpath(os.path.join(base_dir, rel_clean)))
                        try:
                            if os.path.commonpath([cand, base_dir]) != base_dir:
                                continue
                        except ValueError:
                            continue
                        if os.path.isfile(cand) and _is_allowed_media_file(cand):
                            found_media = cand
                            break
            elif req_job_id:
                clean_id = req_job_id[4:] if req_job_id.startswith("job_") else req_job_id
                target_file = req_name or "master_narrative_short_1080p30.mp4"
                if not _is_allowed_media_file(target_file):
                    self._send_json({"error": "Forbidden file type"}, 403)
                    return
                base_narr = os.path.abspath(NARRATIVE_RENDERS_DIR)
                for folder_name in (f"job_{clean_id}", req_job_id):
                    cand = os.path.abspath(os.path.normpath(os.path.join(base_narr, folder_name, target_file)))
                    try:
                        if os.path.commonpath([cand, base_narr]) == base_narr and os.path.isfile(cand) and _is_allowed_media_file(cand):
                            found_media = cand
                            break
                    except ValueError:
                        continue
            elif req_name:
                if not _is_allowed_media_file(req_name):
                    self._send_json({"error": "Forbidden file type"}, 403)
                    return
                search_roots = [
                    os.path.abspath(NARRATIVE_RENDERS_DIR),
                    os.path.abspath(os.path.join(OUTPUT_SHORTS_DIR, "ai_generative_stories")),
                    os.path.abspath(OUTPUT_SHORTS_DIR),
                ]
                for root_dir in search_roots:
                    if not os.path.exists(root_dir):
                        continue
                    for r, _, files in os.walk(root_dir):
                        if req_name in files:
                            cand = os.path.abspath(os.path.join(r, req_name))
                            try:
                                if os.path.commonpath([cand, root_dir]) == root_dir and os.path.isfile(cand) and _is_allowed_media_file(cand):
                                    found_media = cand
                                    break
                            except ValueError:
                                continue
                    if found_media:
                        break

            if not found_media:
                self._send_json({"error": "Stream file not found"}, 404)
                return
            self._serve_media_with_range(found_media)
            return

        # ── Route 12a: GET /api/media/narrative/{job_id}/{file} (HTTP 206 Range Streaming) ──
        if path.startswith("/api/media/narrative/"):
            tail = path[len("/api/media/narrative/"):].strip("/")
            parts = tail.split("/", 1)
            if len(parts) != 2 or not parts[0] or not parts[1]:
                self._send_json({"error": "Invalid narrative media path"}, 400)
                return
            raw_job_id = unquote(parts[0]).strip()
            rel_file = unquote(parts[1]).strip()
            if not _is_allowed_media_file(rel_file):
                self._send_json({"error": "Forbidden file type"}, 403)
                return
            clean_id = raw_job_id[4:] if raw_job_id.startswith("job_") else raw_job_id

            base_narr = os.path.abspath(NARRATIVE_RENDERS_DIR)
            forbidden = False
            found_file = None
            for folder_name in (f"job_{clean_id}", raw_job_id):
                cand = os.path.abspath(os.path.normpath(os.path.join(base_narr, folder_name, rel_file)))
                try:
                    if os.path.commonpath([cand, base_narr]) != base_narr:
                        forbidden = True
                        continue
                except ValueError:
                    forbidden = True
                    continue
                if os.path.isfile(cand) and _is_allowed_media_file(cand):
                    found_file = cand
                    break

            if forbidden and not found_file:
                self._send_json({"error": "Forbidden path access"}, 403)
                return
            if not found_file:
                self._send_json({"error": "Narrative media file not found"}, 404)
                return
            self._serve_media_with_range(found_file)
            return

        # ── Route 12b: GET /api/media/{hash}/{file} (HTTP Range Video Streaming) ──
        if path.startswith("/api/media/"):
            rel_path = unquote(path[len("/api/media/"):].strip("/"))
            if not _is_allowed_media_file(rel_path):
                self._send_json({"error": "Forbidden file type"}, 403)
                return
            base_out = os.path.abspath(OUTPUT_SHORTS_DIR)
            full_media_path = os.path.abspath(os.path.normpath(os.path.join(base_out, rel_path)))
            try:
                if os.path.commonpath([full_media_path, base_out]) != base_out:
                    self._send_json({"error": "Forbidden path access"}, 403)
                    return
            except ValueError:
                self._send_json({"error": "Forbidden path access"}, 403)
                return
            if not os.path.exists(full_media_path) or not os.path.isfile(full_media_path):
                self._send_json({"error": "Media file not found"}, 404)
                return

            self._serve_media_with_range(full_media_path)
            return

        # ── Static fallback ──
        base_static = os.path.abspath(STATIC_DIR)
        static_file = os.path.abspath(os.path.normpath(os.path.join(base_static, path.lstrip("/"))))
        if static_file.startswith(base_static + os.sep) and os.path.exists(static_file) and os.path.isfile(static_file):
            content_type, _ = mimetypes.guess_type(static_file)
            self._serve_file(static_file, content_type or "application/octet-stream")
            return

        self._send_json({"error": "Endpoint not found"}, 404)

    def _parse_json_body(self) -> dict:
        """Reads and parses a JSON object request body, raising ValueError/JSONDecodeError on bad input."""
        raw_len = self.headers.get("Content-Length", "0")
        content_len = int(raw_len)
        if content_len < 0:
            raise ValueError("Invalid negative Content-Length")
        body = self.rfile.read(content_len).decode("utf-8") if content_len > 0 else "{}"
        if not body.strip():
            return {}
        data = json.loads(body)
        if not isinstance(data, dict):
            raise ValueError("Request body must be a JSON object")
        return data

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        # ── Route: POST /api/config (Update Platform User Configuration) ──
        if path == "/api/config":
            try:
                try:
                    data = self._parse_json_body()
                except (json.JSONDecodeError, ValueError, UnicodeDecodeError) as parse_err:
                    self._send_json({"status": "error", "error": f"Invalid JSON request: {parse_err}"}, 400)
                    return

                if "target_shorts_count" in data:
                    raw_cnt = data["target_shorts_count"]
                    if isinstance(raw_cnt, bool) or not isinstance(raw_cnt, int) and not (isinstance(raw_cnt, str) and raw_cnt.strip().isdigit()):
                        self._send_json({"status": "error", "error": "target_shorts_count must be an integer between 1 and 30"}, 400)
                        return
                    cnt_val = int(raw_cnt)
                    if cnt_val < 1 or cnt_val > 30:
                        self._send_json({"status": "error", "error": "target_shorts_count must be between 1 and 30"}, 400)
                        return
                    data["target_shorts_count"] = cnt_val

                if "operating_mode" in data and data["operating_mode"] not in ("auto_pilot", "review_first"):
                    self._send_json({"status": "error", "error": "Invalid operating_mode"}, 400)
                    return

                current_config = _load_studio_config()
                current_config.update(data)
                _write_json_atomic(STUDIO_CONFIG_PATH, current_config)

                # Sync live state & unified operating_mode with daemon_config.json (without mutating os.environ)
                with _STATE_LOCK:
                    if "operating_mode" in data:
                        LIVE_STATE["operating_mode"] = data["operating_mode"]
                        d_cfg = _read_json_safe(DAEMON_CONFIG_PATH) or {}
                        d_cfg["mode"] = data["operating_mode"]
                        _write_json_atomic(DAEMON_CONFIG_PATH, d_cfg)
                    if "target_shorts_count" in data:
                        LIVE_STATE["total_clips"] = int(data["target_shorts_count"])

                self._send_json({"status": "success", "config": current_config})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, 500)
            return

        if path == "/api/ingest":
            try:
                try:
                    data = self._parse_json_body()
                except (json.JSONDecodeError, ValueError, UnicodeDecodeError) as parse_err:
                    self._send_json({"status": "error", "error": f"Invalid JSON request: {parse_err}"}, 400)
                    return

                video_name = data.get("video_name")
                if not isinstance(video_name, str) or not video_name.strip():
                    self._send_json({"status": "error", "error": "Missing or invalid video_name parameter"}, 400)
                    return
                video_name = video_name.strip()

                folder = data.get("folder")
                if folder is not None and not isinstance(folder, str):
                    self._send_json({"status": "error", "error": "folder must be a string"}, 400)
                    return

                raw_count = data.get("target_shorts_count", 4)
                if isinstance(raw_count, bool):
                    self._send_json({"status": "error", "error": "target_shorts_count must be an integer in [1, 12]"}, 400)
                    return
                try:
                    if isinstance(raw_count, float) and not raw_count.is_integer():
                        raise ValueError("non-integer float")
                    target_count = int(raw_count)
                except (TypeError, ValueError):
                    self._send_json({"status": "error", "error": "target_shorts_count must be an integer in [1, 12]"}, 400)
                    return
                if target_count < 1 or target_count > 12:
                    self._send_json({"status": "error", "error": "target_shorts_count must be between 1 and 12"}, 400)
                    return

                raw_framing = data.get("framing_mode")
                if raw_framing is None or (isinstance(raw_framing, str) and not raw_framing.strip()):
                    framing_mode = "AUTO"
                elif isinstance(raw_framing, str):
                    framing_mode = raw_framing.strip()
                else:
                    self._send_json({"status": "error", "error": "framing_mode must be a string"}, 400)
                    return
                if framing_mode not in _ALLOWED_FRAMING_MODES:
                    self._send_json({
                        "status": "error",
                        "error": f"Invalid framing_mode '{framing_mode}'. Allowed: {sorted(_ALLOWED_FRAMING_MODES)}",
                    }, 400)
                    return

                # Resolve video path across custom folder or default input directory
                if folder and os.path.exists(os.path.join(folder, video_name)):
                    video_path = os.path.join(folder, video_name)
                elif os.path.exists(video_name):
                    video_path = video_name
                else:
                    video_path = os.path.join(INPUT_VIDEOS_DIR, video_name)

                if not os.path.isfile(video_path):
                    self._send_json({"status": "error", "error": f"Video not found: {video_name}"}, 404)
                    return

                # Smart Content Profile Auto-Binding (scoped per job, no global os.environ pollution)
                meta = probe_video(video_path)
                profile = classify_video_content(meta, filename=os.path.basename(video_path))
                content_profile_type = profile.get("type", "GENERAL_VIDEO")
                vlm_persona = profile.get("recommended_persona", "VIRAL_HOOK")

                # Ensure video is accessible inside INPUT_VIDEOS_DIR (copy if outside)
                os.makedirs(INPUT_VIDEOS_DIR, exist_ok=True)
                dest_in_mount = os.path.join(INPUT_VIDEOS_DIR, os.path.basename(video_path))
                if not os.path.exists(dest_in_mount) and os.path.abspath(video_path) != os.path.abspath(dest_in_mount):
                    try:
                        shutil.copy2(video_path, dest_in_mount)
                    except Exception as ce:
                        logging.getLogger("AetherWebServer").warning(f"Could not copy external video to mount: {ce}")
                        dest_in_mount = video_path

                canonical_name = os.path.basename(dest_in_mount)

                # Resolve whisper transcription language
                whisper_lang = data.get("whisper_language")
                if not whisper_lang:
                    whisper_lang = _load_studio_config().get("whisper_language")
                if not whisper_lang:
                    whisper_lang = "auto"

                # Atomically update LIVE_STATE & PIPELINE_STATUS_PATH before dispatch to prevent stale-status race
                now = time.time()
                initial_pipeline_status = {
                    "status": "processing",
                    "current_stage": "queued",
                    "source_path": dest_in_mount,
                    "active_video": dest_in_mount,
                    "active_video_name": canonical_name,
                    "timestamp": now,
                    "pipeline_start_time": now,
                    "stage_start_time": now,
                    "active_clip_index": 0,
                    "total_clips": target_count,
                    "successful_shorts": 0,
                    "failed_shorts": 0,
                }
                with _STATE_LOCK:
                    LIVE_STATE["status"] = "processing"
                    LIVE_STATE["active_video"] = dest_in_mount
                    LIVE_STATE["active_video_name"] = canonical_name
                    LIVE_STATE["content_profile"] = profile
                    LIVE_STATE["active_clip_index"] = 0
                    LIVE_STATE["total_clips"] = target_count
                    LIVE_STATE["successful_shorts"] = 0
                    LIVE_STATE["failed_shorts"] = 0
                    LIVE_STATE["current_stage"] = "queued"
                    LIVE_STATE["pipeline_start_time"] = now
                    LIVE_STATE["stage_start_time"] = now
                    LIVE_STATE["elapsed_seconds"] = 0.0
                    LIVE_STATE["estimated_remaining_seconds"] = max(180.0, target_count * 45.0)
                    LIVE_STATE.pop("error", None)
                    _append_live_log_locked({
                        "time": time.strftime("%H:%M:%S"),
                        "level": "INFO",
                        "message": f"🚀 Pipeline started for {canonical_name} ({profile['label']} • Mode: {framing_mode} • Target: {target_count} shorts)",
                    })
                _write_json_atomic(PIPELINE_STATUS_PATH, initial_pipeline_status)

                container_video_path = f"/data/input_videos/{canonical_name}"
                nats_url = os.getenv("NATS_URL", "nats://localhost:4222")
                in_container = os.path.isdir("/data") and os.name != "nt"
                container_running = True if in_container else _is_container_running("aether-orchestrator")

                dispatch_mode = None
                dispatch_errors = []

                # 1. Try NATS trigger_ingest when NATS is reachable and an orchestrator consumer is active
                if container_running and _is_nats_reachable(nats_url):
                    try:
                        import asyncio
                        from wsl2_gpu.trigger_ingest import trigger_ingest
                        asyncio.run(trigger_ingest(
                            nats_url=nats_url,
                            source_path=container_video_path if container_running else dest_in_mount,
                            target_shorts_count=target_count,
                            framing_mode=framing_mode,
                            content_profile=content_profile_type,
                            vlm_persona=vlm_persona,
                            whisper_language=whisper_lang,
                        ))
                        dispatch_mode = "nats"
                    except Exception as nats_err:
                        dispatch_errors.append(f"NATS trigger failed: {nats_err}")

                # 2. If NATS failed or wasn't usable, try docker exec ONLY if aether-orchestrator is running
                if dispatch_mode is None and container_running and not in_container:
                    try:
                        cmd = [
                            "docker", "exec", "-d",
                            "-e", f"AETHER_TARGET_SHORTS={target_count}",
                            "-e", f"AETHER_CONTENT_PROFILE={content_profile_type}",
                            "-e", f"AETHER_VLM_PERSONA={vlm_persona}",
                            "-e", f"AETHER_FRAMING_MODE={framing_mode}",
                            "-e", f"AETHER_WHISPER_LANGUAGE={whisper_lang}",
                            "aether-orchestrator",
                            "python3", "-m", "wsl2_gpu.orchestrator", "--run-once", container_video_path,
                        ]
                        res = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
                        if res.returncode == 0:
                            dispatch_mode = "docker_exec"
                        else:
                            dispatch_errors.append(f"docker exec failed (rc={res.returncode}): {res.stderr.strip()}")
                    except Exception as de_err:
                        dispatch_errors.append(f"docker exec error: {de_err}")

                # 3. Otherwise spawn local runner: python -m wsl2_gpu.orchestrator --run-once <video_path>
                if dispatch_mode is None:
                    runner_py = os.getenv("AETHER_CUDA_PYTHON", "").strip()
                    if not runner_py or not os.path.isfile(runner_py):
                        runner_py = sys.executable
                    run_env = os.environ.copy()
                    run_env["AETHER_TARGET_SHORTS"] = str(target_count)
                    run_env["AETHER_CONTENT_PROFILE"] = content_profile_type
                    run_env["AETHER_VLM_PERSONA"] = vlm_persona
                    run_env["AETHER_FRAMING_MODE"] = framing_mode
                    run_env["AETHER_WHISPER_LANGUAGE"] = whisper_lang
                    run_env["AETHER_EMBED_WEB_SERVER"] = "0"
                    local_cmd = [
                        runner_py, "-m", "wsl2_gpu.orchestrator",
                        "--run-once", dest_in_mount,
                    ]
                    try:
                        proc = subprocess.Popen(
                            local_cmd,
                            cwd=BASE_DIR,
                            env=run_env,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            text=True,
                        )
                        time.sleep(0.25)
                        early_rc = proc.poll()
                        if early_rc is not None and early_rc != 0:
                            _, err_out = proc.communicate(timeout=2)
                            raise RuntimeError(
                                f"Local orchestrator exited immediately (rc={early_rc}): {(err_out or '').strip()[:400]}"
                            )

                        def _watch_local_orchestrator(p: subprocess.Popen):
                            try:
                                _, stderr_txt = p.communicate()
                                if p.returncode != 0:
                                    err_msg = (stderr_txt or f"Local orchestrator failed with exit code {p.returncode}").strip()[-500:]
                                    with _STATE_LOCK:
                                        LIVE_STATE["status"] = "failed"
                                        LIVE_STATE["current_stage"] = "failed"
                                        LIVE_STATE["error"] = err_msg
                                        _append_live_log_locked({
                                            "time": time.strftime("%H:%M:%S"),
                                            "level": "ERROR",
                                            "message": f"❌ Pipeline failed: {err_msg}",
                                        })
                                    _write_json_atomic(PIPELINE_STATUS_PATH, {
                                        **initial_pipeline_status,
                                        "status": "failed",
                                        "current_stage": "failed",
                                        "timestamp": time.time(),
                                        "error": err_msg,
                                    })
                                else:
                                    with _STATE_LOCK:
                                        if LIVE_STATE.get("status") == "processing":
                                            LIVE_STATE["status"] = "completed"
                                            LIVE_STATE["current_stage"] = "completed"
                            except Exception as watch_err:
                                with _STATE_LOCK:
                                    LIVE_STATE["status"] = "failed"
                                    LIVE_STATE["error"] = str(watch_err)

                        threading.Thread(target=_watch_local_orchestrator, args=(proc,), daemon=True).start()
                        dispatch_mode = "local_runner"
                    except Exception as local_err:
                        dispatch_errors.append(f"local runner failed: {local_err}")

                if dispatch_mode is None:
                    err_summary = "; ".join(dispatch_errors) or "Unable to dispatch pipeline job"
                    with _STATE_LOCK:
                        LIVE_STATE["status"] = "failed"
                        LIVE_STATE["current_stage"] = "failed"
                        LIVE_STATE["error"] = err_summary
                        _append_live_log_locked({
                            "time": time.strftime("%H:%M:%S"),
                            "level": "ERROR",
                            "message": f"❌ Dispatch failed: {err_summary}",
                        })
                    _write_json_atomic(PIPELINE_STATUS_PATH, {
                        **initial_pipeline_status,
                        "status": "failed",
                        "current_stage": "failed",
                        "timestamp": time.time(),
                        "error": err_summary,
                    })
                    self._send_json({"status": "error", "error": err_summary}, 503)
                    return

                self._send_json({
                    "status": "success",
                    "message": f"Pipeline successfully triggered for {video_name} ({dispatch_mode})",
                    "video": video_name,
                    "framing_mode": framing_mode,
                    "dispatch_mode": dispatch_mode,
                    "estimated_time_seconds": 270.0,
                })
            except Exception as e:
                with _STATE_LOCK:
                    LIVE_STATE["status"] = "failed"
                    LIVE_STATE["error"] = str(e)
                self._send_json({"status": "error", "error": str(e)}, 500)
            return

        if path == "/api/mode":
            try:
                try:
                    data = self._parse_json_body()
                except (json.JSONDecodeError, ValueError, UnicodeDecodeError) as parse_err:
                    self._send_json({"status": "error", "error": f"Invalid JSON request: {parse_err}"}, 400)
                    return
                new_mode = data.get("mode")
                if new_mode in ("auto_pilot", "review_first"):
                    cfg = _read_json_safe(DAEMON_CONFIG_PATH) or {}
                    cfg["mode"] = new_mode
                    _write_json_atomic(DAEMON_CONFIG_PATH, cfg)
                    with _STATE_LOCK:
                        LIVE_STATE["operating_mode"] = new_mode
                    self._send_json({"status": "success", "mode": new_mode})
                    return
                self._send_json({"status": "error", "error": "Invalid mode. Use 'auto_pilot' or 'review_first'"}, 400)
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, 500)
            return

        if path == "/api/publish":
            try:
                try:
                    data = self._parse_json_body()
                except (json.JSONDecodeError, ValueError, UnicodeDecodeError) as parse_err:
                    self._send_json({"status": "error", "error": f"Invalid JSON request: {parse_err}"}, 400)
                    return
                vid_path = data.get("video_path")
                title = data.get("title", "Cinematic Short")
                thumb = data.get("thumbnail_path")
                srt = data.get("srt_path")
                playlist = data.get("playlist_id")
                notify = data.get("notify_subscribers", True)

                if not vid_path or not isinstance(vid_path, str):
                    self._send_json({"status": "error", "error": "Missing video_path"}, 400)
                    return
                # Map container /data/... path to host DATA_DIR when running on host
                if vid_path.startswith("/data/") and not os.path.exists(vid_path):
                    mapped_path = os.path.join(DATA_DIR, vid_path[len("/data/"):].replace("/", os.sep))
                    if os.path.exists(mapped_path):
                        vid_path = mapped_path
                if not os.path.exists(vid_path):
                    self._send_json({"status": "error", "error": f"Video file not found: {vid_path}"}, 404)
                    return

                from wsl2_gpu.publisher_spoke import publish_short
                pub_res = publish_short(
                    vid_path,
                    raw_title=title,
                    thumbnail_path=thumb,
                    srt_path=srt,
                    playlist_id=playlist,
                    notify_subscribers=notify,
                )

                # Remove from review queue if present
                queue = _read_json_safe(REVIEW_QUEUE_PATH)
                if isinstance(queue, list):
                    new_q = [item for item in queue if item.get("video_path") != vid_path]
                    _write_json_atomic(REVIEW_QUEUE_PATH, new_q)

                self._send_json(pub_res)
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, 500)
            return

        # ── Route: POST /api/pulse/toggle ──
        if path == "/api/pulse/toggle":
            try:
                with _STATE_LOCK:
                    cur_status = LIVE_STATE.get("pulse_status", "PULSE_IDLE")
                    if cur_status == "PULSE_PAUSED":
                        LIVE_STATE["pulse_status"] = "PULSE_IDLE"
                        _append_live_log_locked({
                            "time": time.strftime("%H:%M:%S"),
                            "level": "INFO",
                            "message": "⚡ Autonomous pulse engine resumed.",
                        })
                    else:
                        LIVE_STATE["pulse_status"] = "PULSE_PAUSED"
                        _append_live_log_locked({
                            "time": time.strftime("%H:%M:%S"),
                            "level": "WARN",
                            "message": "⏸️ Autonomous pulse engine paused by operator.",
                        })
                    new_pulse = LIVE_STATE["pulse_status"]
                self._send_json({"status": "success", "pulse_status": new_pulse})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, 500)
            return

        # ── Route: POST /api/logs/clear ──
        if path == "/api/logs/clear":
            try:
                with _STATE_LOCK:
                    LIVE_STATE["recent_logs"] = [{
                        "time": time.strftime("%H:%M:%S"),
                        "level": "INFO",
                        "message": "Event logs cleared by operator.",
                    }]
                self._send_json({"status": "success", "message": "Logs cleared"})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, 500)
            return

        # ── Route: POST /api/trends/download ──
        if path == "/api/trends/download":
            try:
                try:
                    data = self._parse_json_body()
                except (json.JSONDecodeError, ValueError, UnicodeDecodeError) as parse_err:
                    self._send_json({"status": "error", "error": f"Invalid JSON request: {parse_err}"}, 400)
                    return
                video_url = data.get("video_url")
                if not video_url or not isinstance(video_url, str):
                    self._send_json({"status": "error", "error": "Missing video_url"}, 400)
                    return

                with _STATE_LOCK:
                    _append_live_log_locked({
                        "time": time.strftime("%H:%M:%S"),
                        "level": "INFO",
                        "message": f"⬇️ Initiating download: {video_url}",
                    })

                auto_ingest = bool(data.get("auto_ingest", False))
                from wsl2_gpu.trending_spoke import download_candidate_video

                def _bg_download():
                    try:
                        os.makedirs(STAGING_DIR, exist_ok=True)
                        fpath = download_candidate_video(video_url, output_dir=STAGING_DIR)
                        if fpath and os.path.exists(fpath):
                            fname = os.path.basename(fpath)
                            if auto_ingest:
                                os.makedirs(INPUT_VIDEOS_DIR, exist_ok=True)
                                dest = os.path.join(INPUT_VIDEOS_DIR, fname)
                                os.replace(fpath, dest)
                            with _STATE_LOCK:
                                _append_live_log_locked({
                                    "time": time.strftime("%H:%M:%S"),
                                    "level": "SUCCESS",
                                    "message": f"✅ Downloaded ({'queued' if auto_ingest else 'staged'}): {fname}",
                                })
                                LIVE_STATE["total_videos_downloaded"] = LIVE_STATE.get("total_videos_downloaded", 0) + 1
                    except Exception as err:
                        logging.getLogger("AetherWebServer").error(f"Background download failed: {err}")
                        with _STATE_LOCK:
                            _append_live_log_locked({
                                "time": time.strftime("%H:%M:%S"),
                                "level": "WARN",
                                "message": f"⚠️ Download failed: {err}",
                            })

                threading.Thread(target=_bg_download, daemon=True).start()
                self._send_json({"status": "downloading", "message": f"Started download for {video_url}"})
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, 500)
            return

        # ── Route: POST /api/generative/story (Initiate Division 1 1-Minute Narrative Synthesis) ──
        if path == "/api/generative/story":
            try:
                try:
                    raw_data = self._parse_json_body()
                except (json.JSONDecodeError, ValueError, UnicodeDecodeError) as parse_err:
                    self._send_json({"status": "error", "error": f"Invalid JSON request: {parse_err}"}, 400)
                    return
                if raw_data.get("style") is not None and not str(raw_data.get("style")).strip():
                    raw_data["style"] = None
                if raw_data.get("topic") is not None:
                    raw_data["topic"] = str(raw_data["topic"]).strip()
                if not raw_data.get("genre"):
                    raw_data["genre"] = "PHOTOREAL_CINEMATIC"
                if not raw_data.get("narrative_mode"):
                    raw_data["narrative_mode"] = "SINGLE_CONTINUOUS_STORY"

                try:
                    req_model = GenerativeStoryRequest(**(raw_data or {}))
                except Exception as val_err:
                    self._send_json({"status": "error", "error": f"Invalid story request: {val_err}"}, 400)
                    return

                job_id = req_model.job_id or str(uuid.uuid4())[:8]
                genre_val = str(req_model.genre or "PHOTOREAL_CINEMATIC").upper()
                mode_val = str(req_model.narrative_mode or "SINGLE_CONTINUOUS_STORY").upper()
                total_shots = int(req_model.num_shots) if req_model.num_shots else 10
                target_dur = float(req_model.target_duration_sec or 60.0)
                story_title = req_model.topic[:80].strip().capitalize()

                # Determine CUDA execution backend (host CUDA, AETHER_CUDA_PYTHON, container, or explicit dry-run)
                cuda_local = _is_torch_cuda_available()
                allow_dry = os.getenv("AETHER_ALLOW_DRY_RUN") == "1"
                cuda_python = os.getenv("AETHER_CUDA_PYTHON", "").strip()
                has_cuda_python = bool(cuda_python and os.path.isfile(cuda_python))
                container_running = False if (cuda_local or allow_dry or has_cuda_python) else _is_container_running("aether-orchestrator")

                if not (cuda_local or allow_dry or has_cuda_python or container_running):
                    err_msg = (
                        "No CUDA GPU runtime is available on the host and container 'aether-orchestrator' is not running. "
                        "Start the GPU Docker stack, configure AETHER_CUDA_PYTHON, or set AETHER_ALLOW_DRY_RUN=1."
                    )
                    now_ts = time.time()
                    failed_state = {
                        "status": "failed",
                        "job_id": job_id,
                        "story_title": story_title,
                        "genre": genre_val,
                        "style": req_model.style,
                        "narrative_mode": mode_val,
                        "target_duration_sec": target_dur,
                        "current_shot": 0,
                        "total_shots": total_shots,
                        "current_stage": "failed",
                        "master_video_path": None,
                        "video_url": None,
                        "thumbnail_url": None,
                        "scene_clips": [],
                        "shots": [],
                        "elapsed_seconds": 0.0,
                        "started_at": now_ts,
                        "timestamp": now_ts,
                        "recent_logs": [f"❌ {err_msg}"],
                        "error": err_msg,
                    }
                    with _STATE_LOCK:
                        LIVE_STATE["generative_state"] = dict(failed_state)
                        _append_live_log_locked({
                            "time": time.strftime("%H:%M:%S"),
                            "level": "ERROR",
                            "message": f"❌ AI Story Generation unavailable: {err_msg}",
                        })
                    _write_json_atomic(GENERATIVE_STATUS_PATH, failed_state)
                    self._send_json({
                        "status": "failed",
                        "job_id": job_id,
                        "error": err_msg,
                    }, 503)
                    return

                now_ts = time.time()
                initial_state = {
                    "status": "processing",
                    "job_id": job_id,
                    "story_title": story_title,
                    "genre": genre_val,
                    "style": req_model.style,
                    "narrative_mode": mode_val,
                    "target_duration_sec": target_dur,
                    "current_shot": 0,
                    "total_shots": total_shots,
                    "current_stage": "script_planning",
                    "master_video_path": None,
                    "video_url": None,
                    "thumbnail_url": None,
                    "scene_clips": [],
                    "shots": [],
                    "elapsed_seconds": 0.0,
                    "started_at": now_ts,
                    "timestamp": now_ts,
                    "recent_logs": [f"🎬 Job {job_id} queued: '{story_title}' ({req_model.style or genre_val})"],
                    "error": None,
                }
                with _STATE_LOCK:
                    LIVE_STATE["generative_state"] = dict(initial_state)
                    _append_live_log_locked({
                        "time": time.strftime("%H:%M:%S"),
                        "level": "INFO",
                        "message": f"✨ AI Story Generation started ({job_id}): '{story_title}' ({req_model.style or genre_val})",
                    })
                _write_json_atomic(GENERATIVE_STATUS_PATH, initial_state)

                request_dict = {
                    "job_id": job_id,
                    "topic": req_model.topic,
                    "genre": genre_val,
                    "style": req_model.style,
                    "narrative_mode": mode_val,
                    "num_shots": req_model.num_shots,
                    "target_duration_sec": target_dur,
                    "dry_run": bool(allow_dry and not cuda_local),
                }

                def _update_gen_state(patch: dict):
                    with _STATE_LOCK:
                        gs = LIVE_STATE.setdefault("generative_state", {})
                        gs.update(patch)
                        gs["timestamp"] = time.time()
                        if gs.get("status") == "processing" and gs.get("started_at"):
                            gs["elapsed_seconds"] = round(max(0.0, time.time() - float(gs["started_at"])), 1)
                        _resolve_generative_urls(gs)
                        snapshot = dict(gs)
                    _write_json_atomic(GENERATIVE_STATUS_PATH, snapshot)

                def _bg_generate():
                    try:
                        if request_dict["dry_run"]:
                            # Explicit dry-run mode on CPU/unit-test environments runs in-process
                            import wsl2_gpu.generative_spoke as gen_spoke
                            if not hasattr(gen_spoke, "run_narrative_job"):
                                raise RuntimeError(
                                    "wsl2_gpu.generative_spoke.run_narrative_job is not implemented in this runtime."
                                )

                            def _status_cb(status_payload: dict):
                                if isinstance(status_payload, dict):
                                    _update_gen_state(status_payload)

                            res = gen_spoke.run_narrative_job(
                                request_dict,
                                status_path=GENERATIVE_STATUS_PATH,
                                status_callback=_status_cb,
                            )
                            if isinstance(res, dict):
                                final_status = res.get("status", "completed")
                                if final_status == "failed" or res.get("error"):
                                    _update_gen_state({
                                        "status": "failed",
                                        "current_stage": "failed",
                                        "error": res.get("error") or "Narrative generation failed",
                                    })
                                else:
                                    _update_gen_state({
                                        **res,
                                        "status": "completed",
                                        "current_stage": "completed",
                                        "error": None,
                                    })
                                    with _STATE_LOCK:
                                        _append_live_log_locked({
                                            "time": time.strftime("%H:%M:%S"),
                                            "level": "SUCCESS",
                                            "message": f"🎉 AI Story Master Video rendered: {os.path.basename(res.get('master_video_path') or '')}",
                                        })
                            return

                        # Isolated worker execution (local CUDA, AETHER_CUDA_PYTHON, or container)
                        # Never run WanNarrativeEngine in-process inside web_server.py so CUDA VRAM
                        # is 100% reclaimed by the OS/driver when the worker exits or fails.
                        os.makedirs(TMP_DIR, exist_ok=True)
                        req_file = os.path.join(TMP_DIR, f"gen_req_{job_id}.json")
                        _write_json_atomic(req_file, request_dict)

                        if cuda_local:
                            cmd = [
                                sys.executable, "-m", "wsl2_gpu.generative_spoke",
                                "--request-json", req_file,
                                "--status-path", GENERATIVE_STATUS_PATH,
                            ]
                            proc = subprocess.Popen(
                                cmd,
                                cwd=BASE_DIR,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,
                                text=True,
                            )
                            stdout_txt, stderr_txt = proc.communicate()
                            with _STATE_LOCK:
                                final_gs = _sync_generative_state_locked()
                            if proc.returncode != 0:
                                err_msg = (
                                    final_gs.get("error")
                                    or (stderr_txt or stdout_txt or f"CUDA worker exited with code {proc.returncode}").strip()[-600:]
                                )
                                raise RuntimeError(err_msg)
                        elif has_cuda_python:
                            cmd = [
                                cuda_python, "-m", "wsl2_gpu.generative_spoke",
                                "--request-json", req_file,
                                "--status-path", GENERATIVE_STATUS_PATH,
                            ]
                            proc = subprocess.Popen(
                                cmd,
                                cwd=BASE_DIR,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,
                                text=True,
                            )
                            stdout_txt, stderr_txt = proc.communicate()
                            with _STATE_LOCK:
                                final_gs = _sync_generative_state_locked()
                            if proc.returncode != 0:
                                err_msg = (
                                    final_gs.get("error")
                                    or (stderr_txt or stdout_txt or f"CUDA worker exited with code {proc.returncode}").strip()[-600:]
                                )
                                raise RuntimeError(err_msg)
                        else:
                            container_req_file = f"/data/_tmp/gen_req_{job_id}.json"
                            dispatched_nats = False
                            nats_url = os.getenv("NATS_URL", "nats://localhost:4222")
                            if os.getenv("AETHER_USE_NATS_GENERATIVE") == "1" and _is_nats_reachable(nats_url):
                                try:
                                    import asyncio
                                    import nats as _nats  # type: ignore

                                    async def _pub_story():
                                        nc = await _nats.connect(nats_url, connect_timeout=2)
                                        try:
                                            await nc.publish(GENERATIVE_STORY, json.dumps(request_dict).encode("utf-8"))
                                            await nc.flush()
                                        finally:
                                            await nc.close()

                                    asyncio.run(_pub_story())
                                    dispatched_nats = True
                                except Exception:
                                    dispatched_nats = False

                            if not dispatched_nats:
                                cmd = [
                                    "docker", "exec", "aether-orchestrator",
                                    "python3", "-m", "wsl2_gpu.generative_spoke",
                                    "--request-json", container_req_file,
                                ]
                                proc = subprocess.Popen(
                                    cmd,
                                    stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE,
                                    text=True,
                                )
                                stdout_txt, stderr_txt = proc.communicate()
                                with _STATE_LOCK:
                                    final_gs = _sync_generative_state_locked()
                                if proc.returncode != 0:
                                    err_msg = (
                                        final_gs.get("error")
                                        or (stderr_txt or stdout_txt or f"Container worker exited with code {proc.returncode}").strip()[-600:]
                                    )
                                    raise RuntimeError(err_msg)
                            else:
                                with _STATE_LOCK:
                                    final_gs = _sync_generative_state_locked()

                        if final_gs.get("status") == "failed":
                            raise RuntimeError(final_gs.get("error") or "Narrative generation failed")
                        if final_gs.get("status") == "processing":
                            _update_gen_state({"status": "completed", "current_stage": "completed", "error": None})
                        with _STATE_LOCK:
                            final_gs = _sync_generative_state_locked()
                            _append_live_log_locked({
                                "time": time.strftime("%H:%M:%S"),
                                "level": "SUCCESS",
                                "message": f"🎉 AI Story Master Video rendered: {os.path.basename(final_gs.get('master_video_path') or '')}",
                            })
                    except Exception as err:
                        logging.getLogger("AetherWebServer").error(f"Generative pipeline error: {err}")
                        with _STATE_LOCK:
                            _sync_generative_state_locked()
                        _update_gen_state({
                            "status": "failed",
                            "current_stage": "failed",
                            "error": str(err),
                        })
                        with _STATE_LOCK:
                            _append_live_log_locked({
                                "time": time.strftime("%H:%M:%S"),
                                "level": "ERROR",
                                "message": f"❌ AI Story Generation failed: {err}",
                            })

                threading.Thread(target=_bg_generate, daemon=True).start()

                self._send_json({
                    "status": "started",
                    "job_id": job_id,
                    "story_title": story_title,
                    "style": req_model.style,
                    "total_shots": total_shots,
                    "genre": genre_val,
                    "narrative_mode": mode_val,
                    "target_duration_sec": target_dur,
                })
            except Exception as e:
                self._send_json({"status": "error", "error": str(e)}, 500)
            return

        self._send_json({"error": "Method not allowed"}, 405)

    def _serve_file(self, file_path: str, content_type: str):
        try:
            with open(file_path, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)
        except Exception as e:
            self._send_json({"error": f"Failed to serve file: {e}"}, 500)

    def _serve_media_with_range(self, file_path: str):
        """Serves media files with full HTTP Range (206 Partial Content) support."""
        file_size = os.path.getsize(file_path)
        content_type, _ = mimetypes.guess_type(file_path)
        content_type = content_type or "application/octet-stream"

        range_header = self.headers.get("Range")
        if range_header and file_size > 0:
            try:
                spec = range_header.strip()
                if spec.startswith("bytes="):
                    spec = spec[len("bytes="):]
                first_range = spec.split(",")[0].strip()
                start_str, _, end_str = first_range.partition("-")
                if not start_str and end_str:
                    suffix_len = int(end_str)
                    start = max(0, file_size - suffix_len)
                    end = file_size - 1
                else:
                    start = int(start_str) if start_str else 0
                    end = int(end_str) if end_str else file_size - 1
                    end = min(end, file_size - 1)
                if start < 0 or start >= file_size or start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Accept-Ranges", "bytes")
                    self.end_headers()
                    return
                length = end - start + 1

                self.send_response(206)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                self.send_header("Content-Length", str(length))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()

                if self.command != "HEAD":
                    with open(file_path, "rb") as f:
                        f.seek(start)
                        bytes_to_send = length
                        while bytes_to_send > 0:
                            chunk_size = min(bytes_to_send, 64 * 1024)
                            chunk = f.read(chunk_size)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            bytes_to_send -= len(chunk)
                return
            except (ConnectionResetError, BrokenPipeError):
                return
            except Exception:
                pass

        # Standard 200 response if no range requested
        try:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(file_size))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

            if self.command != "HEAD":
                with open(file_path, "rb") as f:
                    while True:
                        chunk = f.read(64 * 1024)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
        except (ConnectionResetError, BrokenPipeError):
            pass

    def _send_json(self, data: dict, status: int = 200):
        body = json.dumps(data, indent=2).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            pass


class AetherHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128


def main():
    port = int(os.environ.get("PORT", 8888))
    os.makedirs(STATIC_DIR, exist_ok=True)
    server = AetherHTTPServer(("0.0.0.0", port), AetherDashboardHandler)
    print(f"==========================================================")
    print(f" Project Aether Frontend Platform Server")
    print(f" Web UI available at: http://localhost:{port}")
    print(f" Input Videos Folder: {INPUT_VIDEOS_DIR}")
    print(f" Output Shorts Folder: {OUTPUT_SHORTS_DIR}")
    print(f"==========================================================")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard server...")
        server.server_close()


if __name__ == "__main__":
    main()
