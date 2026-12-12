"""
Project Aether — Unified Media Binary Discovery, Probing & FFmpeg Execution.

Provides cross-platform (Windows host + WSL2/Linux container) resolution for
`ffmpeg` and `ffprobe` with a pure-Python PyAV (`av.open`) fallback when
`ffprobe` is unavailable (e.g., Windows host using `imageio-ffmpeg`), plus
A/V stream duration synchronization validation and M:-isolated temp env.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import shutil
import subprocess
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

from shared.paths import TMP_DIR, configure_m_drive_isolation

logger = logging.getLogger("AetherMediaTools")


def _parse_fps(rate_str: Any) -> float:
    """Parses ffprobe rational framerate strings like '30000/1001' or '30/1'."""
    if rate_str is None:
        return 0.0
    if isinstance(rate_str, (int, float)):
        return float(rate_str)
    s = str(rate_str).strip()
    if not s or s in ("0/0", "N/A"):
        return 0.0
    try:
        if "/" in s:
            frac = Fraction(s)
            return float(frac) if frac.denominator != 0 else 0.0
        return float(s)
    except Exception:
        return 0.0


@functools.lru_cache(maxsize=1)
def resolve_ffmpeg() -> str:
    """
    Resolves the ffmpeg executable path in priority order:
    1. AETHER_FFMPEG_BIN environment variable
    2. System PATH via shutil.which("ffmpeg")
    3. imageio_ffmpeg.get_ffmpeg_exe() bundled binary
    """
    env_bin = os.environ.get("AETHER_FFMPEG_BIN", "").strip()
    if env_bin and os.path.isfile(env_bin):
        return env_bin

    which_bin = shutil.which("ffmpeg")
    if which_bin:
        return which_bin

    try:
        import imageio_ffmpeg  # type: ignore

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled and os.path.isfile(bundled):
            return bundled
    except Exception as exc:
        logger.debug("imageio_ffmpeg fallback unavailable: %s", exc)

    raise FileNotFoundError(
        "Unable to locate ffmpeg binary via AETHER_FFMPEG_BIN, PATH, or imageio_ffmpeg."
    )


@functools.lru_cache(maxsize=1)
def resolve_ffprobe() -> Optional[str]:
    """
    Resolves the ffprobe executable path in priority order:
    1. AETHER_FFPROBE_BIN environment variable
    2. System PATH via shutil.which("ffprobe")
    3. Sibling ffprobe(.exe) next to the resolved ffmpeg binary
    Returns None if no ffprobe binary is present (callers fall back to PyAV).
    """
    env_bin = os.environ.get("AETHER_FFPROBE_BIN", "").strip()
    if env_bin and os.path.isfile(env_bin):
        return env_bin

    which_bin = shutil.which("ffprobe")
    if which_bin:
        return which_bin

    try:
        ffmpeg_bin = resolve_ffmpeg()
        ffmpeg_dir = os.path.dirname(ffmpeg_bin)
        exe_name = "ffprobe.exe" if os.name == "nt" else "ffprobe"
        sibling = os.path.join(ffmpeg_dir, exe_name)
        if os.path.isfile(sibling):
            return sibling
    except FileNotFoundError:
        pass

    return None


def _build_ffmpeg_env(extra_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Ensures subprocess FFmpeg/FFprobe inherits M:-isolated temp variables."""
    configure_m_drive_isolation()
    env = os.environ.copy()
    env.setdefault("TMPDIR", TMP_DIR)
    env.setdefault("TEMP", TMP_DIR)
    env.setdefault("TMP", TMP_DIR)
    if extra_env:
        env.update(extra_env)
    return env


def run_ffmpeg(
    args: Sequence[str],
    *,
    check: bool = True,
    capture_output: bool = True,
    timeout: Optional[float] = None,
    env: Optional[Dict[str, str]] = None,
    text: bool = True,
) -> subprocess.CompletedProcess:
    """
    Executes ffmpeg using resolve_ffmpeg() with M:-isolated temporary directories.

    `args` should omit the leading `ffmpeg` executable (though if args[0] already
    points to an ffmpeg executable, it will not be duplicated).
    """
    arg_list = list(args)
    ffmpeg_bin = resolve_ffmpeg()
    if arg_list and os.path.basename(arg_list[0]).lower().startswith("ffmpeg"):
        cmd = [ffmpeg_bin] + arg_list[1:]
    else:
        cmd = [ffmpeg_bin] + arg_list

    run_env = _build_ffmpeg_env(env)
    return subprocess.run(
        cmd,
        check=check,
        capture_output=capture_output,
        timeout=timeout,
        env=run_env,
        text=text,
    )


def _probe_with_ffprobe(path: str, ffprobe_bin: str) -> Dict[str, Any]:
    """Probes media file via ffprobe JSON output and normalizes stream metadata."""
    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        path,
    ]
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=30,
        env=_build_ffmpeg_env(),
    )
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError(f"ffprobe failed (rc={res.returncode}): {res.stderr.strip()}")

    raw = json.loads(res.stdout)
    fmt = raw.get("format", {}) or {}
    streams = raw.get("streams", []) or []
    return _normalize_probe_result(path, fmt, streams, backend="ffprobe")


def _probe_with_pyav(path: str) -> Dict[str, Any]:
    """Pure-Python stream/container probe using PyAV (`av.open`)."""
    import av  # type: ignore

    streams_out: List[Dict[str, Any]] = []
    size_bytes = os.path.getsize(path) if os.path.exists(path) else 0

    with av.open(path) as container:
        container_dur = 0.0
        if container.duration is not None:
            container_dur = float(container.duration) / float(av.time_base)
        container_bitrate = int(getattr(container, "bit_rate", 0) or 0)
        fmt_name = getattr(getattr(container, "format", None), "name", "") or ""

        for s in container.streams:
            s_type = s.type  # 'video', 'audio', 'subtitle', etc.
            codec_ctx = s.codec_context
            codec_name = getattr(codec_ctx, "name", "") or ""
            s_dur = 0.0
            if s.duration is not None and s.time_base is not None:
                try:
                    s_dur = float(s.duration * s.time_base)
                except Exception:
                    s_dur = 0.0
            if s_dur <= 0.0:
                s_dur = container_dur

            s_bitrate = int(getattr(codec_ctx, "bit_rate", 0) or getattr(s, "bit_rate", 0) or 0)

            entry: Dict[str, Any] = {
                "index": int(s.index),
                "codec_type": s_type,
                "codec_name": codec_name,
                "duration": f"{s_dur:.6f}",
                "bit_rate": str(s_bitrate),
            }

            if s_type == "video":
                avg_rate = getattr(s, "average_rate", None) or getattr(s, "base_rate", None)
                rate_str = f"{avg_rate.numerator}/{avg_rate.denominator}" if avg_rate else "0/0"
                fps_val = float(avg_rate) if avg_rate else 0.0
                if fps_val <= 0.0 and getattr(s, "frames", 0) and s_dur > 0:
                    fps_val = float(s.frames) / s_dur
                    rate_str = f"{fps_val:.4f}"
                pix_fmt = getattr(codec_ctx, "pix_fmt", "") or ""
                entry.update(
                    {
                        "width": int(getattr(codec_ctx, "width", 0) or 0),
                        "height": int(getattr(codec_ctx, "height", 0) or 0),
                        "r_frame_rate": rate_str,
                        "avg_frame_rate": rate_str,
                        "pix_fmt": str(pix_fmt),
                        "nb_frames": str(int(getattr(s, "frames", 0) or 0)),
                    }
                )
            elif s_type == "audio":
                channels = int(getattr(codec_ctx, "channels", 0) or 0)
                if channels == 0 and getattr(codec_ctx, "layout", None) is not None:
                    channels = int(getattr(codec_ctx.layout, "nb_channels", 0) or 0)
                entry.update(
                    {
                        "sample_rate": str(int(getattr(codec_ctx, "sample_rate", 0) or 0)),
                        "channels": channels,
                    }
                )

            streams_out.append(entry)

    fmt_dict = {
        "filename": path,
        "format_name": fmt_name,
        "duration": f"{container_dur:.6f}",
        "size": str(size_bytes),
        "bit_rate": str(container_bitrate),
    }
    return _normalize_probe_result(path, fmt_dict, streams_out, backend="pyav")


def _normalize_probe_result(
    path: str,
    fmt: Dict[str, Any],
    streams: List[Dict[str, Any]],
    backend: str,
) -> Dict[str, Any]:
    """Builds a unified probe dictionary preserving ffprobe-style `format` & `streams`."""
    size_bytes = int(fmt.get("size") or (os.path.getsize(path) if os.path.exists(path) else 0))
    container_dur = float(fmt.get("duration") or 0.0)
    container_bitrate = int(fmt.get("bit_rate") or 0)

    video_info: Optional[Dict[str, Any]] = None
    audio_info: Optional[Dict[str, Any]] = None

    for s in streams:
        ctype = s.get("codec_type")
        if ctype == "video" and video_info is None:
            fps = _parse_fps(s.get("avg_frame_rate")) or _parse_fps(s.get("r_frame_rate"))
            v_dur = float(s.get("duration") or container_dur or 0.0)
            v_br = int(s.get("bit_rate") or 0)
            if v_br == 0 and container_bitrate > 0:
                v_br = container_bitrate
            if v_br == 0 and size_bytes > 0 and v_dur > 0:
                v_br = int((size_bytes * 8) / v_dur)
            nb_frames = int(s.get("nb_frames") or 0)
            if nb_frames == 0 and fps > 0 and v_dur > 0:
                nb_frames = int(round(fps * v_dur))
            video_info = {
                "index": int(s.get("index", 0)),
                "width": int(s.get("width") or 0),
                "height": int(s.get("height") or 0),
                "fps": round(fps, 4),
                "codec": str(s.get("codec_name") or ""),
                "pix_fmt": str(s.get("pix_fmt") or ""),
                "duration": v_dur,
                "bit_rate": v_br,
                "nb_frames": nb_frames,
            }
        elif ctype == "audio" and audio_info is None:
            a_dur = float(s.get("duration") or container_dur or 0.0)
            a_br = int(s.get("bit_rate") or 0)
            audio_info = {
                "index": int(s.get("index", 1)),
                "codec": str(s.get("codec_name") or ""),
                "sample_rate": int(s.get("sample_rate") or 0),
                "channels": int(s.get("channels") or 0),
                "duration": a_dur,
                "bit_rate": a_br,
            }

    best_dur = container_dur
    if best_dur <= 0.0 and video_info:
        best_dur = video_info["duration"]
    if best_dur <= 0.0 and audio_info:
        best_dur = audio_info["duration"]

    if container_bitrate <= 0 and size_bytes > 0 and best_dur > 0:
        container_bitrate = int((size_bytes * 8) / best_dur)

    return {
        "path": path,
        "format": fmt,
        "streams": streams,
        "video": video_info,
        "audio": audio_info,
        "duration": round(best_dur, 4),
        "width": video_info["width"] if video_info else 0,
        "height": video_info["height"] if video_info else 0,
        "fps": video_info["fps"] if video_info else 0.0,
        "codec": video_info["codec"] if video_info else "",
        "audio_codec": audio_info["codec"] if audio_info else "",
        "sample_rate": audio_info["sample_rate"] if audio_info else 0,
        "channels": audio_info["channels"] if audio_info else 0,
        "has_video": video_info is not None and video_info["width"] > 0 and video_info["height"] > 0,
        "has_audio": audio_info is not None,
        "bit_rate": container_bitrate,
        "video_bit_rate": video_info["bit_rate"] if video_info else 0,
        "audio_bit_rate": audio_info["bit_rate"] if audio_info else 0,
        "size_bytes": size_bytes,
        "probe_backend": backend,
    }


def probe_media_streams(path: str) -> Dict[str, Any]:
    """
    Probes container + all video/audio streams for `path`.
    Uses ffprobe when available, transparently falling back to PyAV (`av.open`).
    """
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"Media file does not exist: {path}")

    ffprobe_bin = resolve_ffprobe()
    if ffprobe_bin:
        try:
            return _probe_with_ffprobe(path, ffprobe_bin)
        except Exception as exc:
            logger.debug("ffprobe failed for %s (%s); falling back to PyAV.", path, exc)

    return _probe_with_pyav(path)


def probe_video(path: str) -> Dict[str, Any]:
    """
    Returns a concise video/audio probe summary dict, or safe error dict if invalid.
    """
    try:
        info = probe_media_streams(path)
        info["is_valid"] = bool(info["has_video"] and info["duration"] > 0 and info["size_bytes"] > 0)
        return info
    except Exception as exc:
        return {
            "path": path,
            "is_valid": False,
            "has_video": False,
            "has_audio": False,
            "width": 0,
            "height": 0,
            "fps": 0.0,
            "duration": 0.0,
            "codec": "",
            "bit_rate": 0,
            "size_bytes": os.path.getsize(path) if path and os.path.exists(path) else 0,
            "error": str(exc),
        }


def probe_dimensions(path: str) -> Tuple[int, int]:
    """Returns `(width, height)` for the primary video stream, or `(0, 0)` on failure."""
    try:
        info = probe_media_streams(path)
        return int(info.get("width", 0)), int(info.get("height", 0))
    except Exception:
        return 0, 0


def validate_av_durations(path: str, max_delta_ms: float = 50.0) -> Dict[str, Any]:
    """
    Validates that `path` contains synchronized video and audio streams with
    `|video_duration - audio_duration| <= max_delta_ms` and non-zero bitrates.
    """
    info = probe_video(path)
    if not info.get("is_valid"):
        return {
            "path": path,
            "valid": False,
            "has_video": bool(info.get("has_video", False)),
            "has_audio": bool(info.get("has_audio", False)),
            "video_duration": 0.0,
            "audio_duration": 0.0,
            "container_duration": 0.0,
            "delta_ms": 0.0,
            "max_delta_ms": max_delta_ms,
            "width": int(info.get("width", 0)),
            "height": int(info.get("height", 0)),
            "fps": float(info.get("fps", 0.0)),
            "video_bit_rate": int(info.get("video_bit_rate", 0)),
            "audio_bit_rate": int(info.get("audio_bit_rate", 0)),
            "error": info.get("error", "Invalid or missing video stream"),
        }

    v_dur = float((info.get("video") or {}).get("duration") or info.get("duration") or 0.0)
    a_dur = float((info.get("audio") or {}).get("duration") or 0.0)
    has_audio = bool(info.get("has_audio", False))
    delta_ms = abs(v_dur - a_dur) * 1000.0 if has_audio else 0.0

    valid = (
        info["has_video"]
        and has_audio
        and v_dur > 0.0
        and a_dur > 0.0
        and delta_ms <= max_delta_ms
        and info.get("video_bit_rate", 0) > 0
    )

    err: Optional[str] = None
    if not has_audio:
        err = "Missing audio stream"
    elif delta_ms > max_delta_ms:
        err = f"A/V duration delta {delta_ms:.1f}ms exceeds {max_delta_ms:.1f}ms"
    elif info.get("video_bit_rate", 0) <= 0:
        err = "Zero video bitrate"

    return {
        "path": path,
        "valid": valid,
        "has_video": info["has_video"],
        "has_audio": has_audio,
        "video_duration": round(v_dur, 4),
        "audio_duration": round(a_dur, 4),
        "container_duration": float(info.get("duration", 0.0)),
        "delta_ms": round(delta_ms, 2),
        "max_delta_ms": max_delta_ms,
        "width": int(info.get("width", 0)),
        "height": int(info.get("height", 0)),
        "fps": float(info.get("fps", 0.0)),
        "video_bit_rate": int(info.get("video_bit_rate", 0)),
        "audio_bit_rate": int(info.get("audio_bit_rate", 0)),
        "error": err,
    }


@functools.lru_cache(maxsize=1)
def check_nvdec_available() -> bool:
    """Checks whether CUDA/NVDEC hardware acceleration is available to ffmpeg."""
    try:
        import torch  # type: ignore

        if not torch.cuda.is_available():
            return False
    except Exception:
        return False

    try:
        res = run_ffmpeg(["-hide_banner", "-hwaccels"], check=False, timeout=5)
        return res.returncode == 0 and "cuda" in (res.stdout or "").lower()
    except Exception:
        return False
