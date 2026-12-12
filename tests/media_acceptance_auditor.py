"""Black-box media, stream, frame-integrity, and state-hygiene auditor for Project Aether.

Uses standard media/codec primitives (PyAV, numpy, Pillow, optional ffprobe / faster-whisper)
with zero imports from wsl2_gpu internal generation or editorial modules so the evaluation
yardstick stays strictly independent of the implementation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import av
import numpy as np
from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parent.parent


def resolve_data_dir(repo_root: str | Path = REPO_ROOT) -> Path:
    """Resolve the active data directory (/data inside Linux container, <repo>/data on host)."""
    root = Path(repo_root)
    if root.resolve() == REPO_ROOT.resolve():
        env_data = os.environ.get("AETHER_DATA_DIR", "").strip()
        if env_data:
            return Path(env_data)
        if os.name != "nt" and Path("/data").is_dir():
            return Path("/data")
    return root / "data"


def _resolve_ffprobe_binary() -> Optional[str]:
    """Locate ffprobe if installed on PATH or alongside imageio_ffmpeg's ffmpeg binary."""
    env_bin = os.environ.get("AETHER_FFPROBE_BIN")
    if env_bin and os.path.isfile(env_bin):
        return env_bin
    on_path = shutil.which("ffprobe")
    if on_path:
        return on_path
    try:
        import imageio_ffmpeg

        ffmpeg_exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
        for candidate_name in ("ffprobe.exe", "ffprobe"):
            candidate = ffmpeg_exe.with_name(candidate_name)
            if candidate.is_file():
                return str(candidate)
    except Exception:
        pass
    return None


def _run_ffprobe_optional(video_path: Path) -> Optional[Dict[str, Any]]:
    ffprobe = _resolve_ffprobe_binary()
    if not ffprobe:
        return None
    try:
        res = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration,size,bit_rate:stream=index,codec_type,codec_name,width,height,duration,bit_rate,r_frame_rate,avg_frame_rate,nb_frames,sample_rate,channels",
                "-of",
                "json",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        return json.loads(res.stdout)
    except Exception:
        return None


def _stream_duration_sec(stream: av.stream.Stream, container: av.container.InputContainer) -> float:
    if stream.duration is not None and stream.time_base is not None:
        dur = float(stream.duration * stream.time_base)
        if dur > 0:
            return dur
    if container.duration is not None:
        return float(container.duration / av.time_base)
    return 0.0


def audit_video_file(
    video_path: str | Path,
    *,
    min_duration: float = 55.0,
    max_duration: float = 65.0,
    min_fps: float = 24.0,
    expected_width: int = 1080,
    expected_height: int = 1920,
    max_av_delta_ms: float = 50.0,
    sample_interval_sec: float = 1.0,
    frozen_sub_interval_sec: float = 0.5,
    max_frozen_span_sec: float = 1.5,
    black_mean_threshold: float = 5.0,
    white_mean_threshold: float = 250.0,
    frozen_mad_threshold: float = 0.25,
    require_non_silent_audio: bool = False,
) -> Dict[str, Any]:
    """Perform a black-box stream, A/V sync, bitrate, and sampled-frame integrity audit."""
    path = Path(video_path)
    errors: List[str] = []
    warnings: List[str] = []
    metrics: Dict[str, Any] = {
        "file_path": str(path),
        "file_exists": path.is_file(),
        "file_size_bytes": path.stat().st_size if path.is_file() else 0,
    }

    if not path.is_file() or metrics["file_size_bytes"] <= 0:
        errors.append(f"Missing or empty MP4 file: {path}")
        return {"passed": False, "metrics": metrics, "errors": errors, "warnings": warnings}

    ffprobe_data = _run_ffprobe_optional(path)
    if ffprobe_data is not None:
        metrics["ffprobe_verified"] = True
    else:
        metrics["ffprobe_verified"] = False

    black_frames: List[Dict[str, Any]] = []
    white_frames: List[Dict[str, Any]] = []
    frozen_spans: List[Dict[str, Any]] = []
    corrupt_frames = 0
    decoded_video_frames = 0
    decoded_audio_frames = 0

    v_packet_bytes = 0
    a_packet_bytes = 0
    v_last_pts_end = 0.0
    a_last_pts_end = 0.0

    audio_sq_sum = 0.0
    audio_sample_count = 0
    audio_peak = 0.0

    sampled_1s_times: List[float] = []
    next_sample_1s = 0.0
    next_sub_sample = 0.0
    prev_sub_gray: Optional[np.ndarray] = None
    frozen_run_start: Optional[float] = None
    last_sub_t: float = 0.0

    try:
        with av.open(str(path)) as container:
            v_stream = next((s for s in container.streams if s.type == "video"), None)
            a_stream = next((s for s in container.streams if s.type == "audio"), None)

            if v_stream is None:
                errors.append("Missing video stream")
            if a_stream is None:
                errors.append("Missing audio stream")

            if v_stream is not None:
                width = int(v_stream.codec_context.width or 0)
                height = int(v_stream.codec_context.height or 0)
                avg_rate = v_stream.average_rate or v_stream.base_rate
                fps = float(avg_rate) if avg_rate else 0.0
                v_dur = _stream_duration_sec(v_stream, container)
                v_bitrate = int(v_stream.bit_rate or 0)
                metrics.update(
                    {
                        "width": width,
                        "height": height,
                        "fps": round(fps, 3),
                        "video_codec": v_stream.codec_context.name,
                        "video_duration_sec": round(v_dur, 4),
                        "video_bitrate_bps": v_bitrate,
                    }
                )
            else:
                v_dur = 0.0

            if a_stream is not None:
                a_dur = _stream_duration_sec(a_stream, container)
                a_bitrate = int(a_stream.bit_rate or 0)
                a_rate = int(a_stream.codec_context.sample_rate or 0)
                a_channels = int(a_stream.codec_context.channels or 0)
                metrics.update(
                    {
                        "audio_codec": a_stream.codec_context.name,
                        "audio_sample_rate": a_rate,
                        "audio_channels": a_channels,
                        "audio_duration_sec": round(a_dur, 4),
                        "audio_bitrate_bps": a_bitrate,
                    }
                )
            else:
                a_dur = 0.0

            streams_to_demux = [s for s in (v_stream, a_stream) if s is not None]
            for packet in container.demux(*streams_to_demux):
                if packet.dts is None and packet.pts is None:
                    continue
                if v_stream is not None and packet.stream.index == v_stream.index:
                    v_packet_bytes += packet.size or 0
                    try:
                        frames = packet.decode()
                    except Exception:
                        corrupt_frames += 1
                        continue
                    for frame in frames:
                        decoded_video_frames += 1
                        tb = float(frame.time_base or v_stream.time_base)
                        pts_sec = float(frame.pts * tb) if frame.pts is not None else (decoded_video_frames - 1) / max(fps, 1.0)
                        dur_sec = float(frame.duration * tb) if frame.duration else (1.0 / max(fps, 30.0))
                        v_last_pts_end = max(v_last_pts_end, pts_sec + dur_sec)

                        need_1s = pts_sec + 1e-6 >= next_sample_1s
                        need_sub = pts_sec + 1e-6 >= next_sub_sample
                        if need_1s or need_sub:
                            gray = frame.to_ndarray(format="gray").astype(np.float32)
                            if need_1s:
                                mean_luma = float(np.mean(gray))
                                sampled_1s_times.append(round(pts_sec, 3))
                                if mean_luma < black_mean_threshold:
                                    black_frames.append({"t_sec": round(pts_sec, 3), "mean_luma": round(mean_luma, 3)})
                                if mean_luma > white_mean_threshold:
                                    white_frames.append({"t_sec": round(pts_sec, 3), "mean_luma": round(mean_luma, 3)})
                                while next_sample_1s <= pts_sec + 1e-6:
                                    next_sample_1s += sample_interval_sec

                            if need_sub:
                                # Downsample for stable frozen-frame comparison
                                small = gray[::4, ::4]
                                if prev_sub_gray is not None and prev_sub_gray.shape == small.shape:
                                    mad = float(np.mean(np.abs(small - prev_sub_gray)))
                                    if mad < frozen_mad_threshold:
                                        if frozen_run_start is None:
                                            frozen_run_start = last_sub_t
                                    else:
                                        if frozen_run_start is not None:
                                            span = pts_sec - frozen_run_start
                                            if span > max_frozen_span_sec:
                                                frozen_spans.append(
                                                    {
                                                        "start_sec": round(frozen_run_start, 3),
                                                        "end_sec": round(pts_sec, 3),
                                                        "span_sec": round(span, 3),
                                                    }
                                                )
                                            frozen_run_start = None
                                prev_sub_gray = small
                                last_sub_t = pts_sec
                                while next_sub_sample <= pts_sec + 1e-6:
                                    next_sub_sample += frozen_sub_interval_sec

                elif a_stream is not None and packet.stream.index == a_stream.index:
                    a_packet_bytes += packet.size or 0
                    try:
                        a_frames = packet.decode()
                    except Exception:
                        corrupt_frames += 1
                        continue
                    for a_frame in a_frames:
                        decoded_audio_frames += 1
                        tb = float(a_frame.time_base or a_stream.time_base)
                        if a_frame.pts is not None:
                            pts_sec = float(a_frame.pts * tb)
                            dur_sec = float(a_frame.samples / max(a_frame.sample_rate or a_rate or 48000, 1))
                            a_last_pts_end = max(a_last_pts_end, pts_sec + dur_sec)
                        arr = a_frame.to_ndarray()
                        if np.issubdtype(arr.dtype, np.integer):
                            max_val = float(np.iinfo(arr.dtype).max)
                            norm = arr.astype(np.float64) / max_val
                        else:
                            norm = arr.astype(np.float64)
                        if norm.size > 0:
                            audio_sq_sum += float(np.sum(norm * norm))
                            audio_sample_count += int(norm.size)
                            frame_peak = float(np.max(np.abs(norm)))
                            if frame_peak > audio_peak:
                                audio_peak = frame_peak

            # Flush decoders to catch tail corrupt frames or tail frozen span
            for s in streams_to_demux:
                try:
                    for frame in s.decode(None):
                        if s.type == "video":
                            decoded_video_frames += 1
                            tb = float(frame.time_base or s.time_base)
                            if frame.pts is not None:
                                pts_sec = float(frame.pts * tb)
                                dur_sec = float(frame.duration * tb) if frame.duration else (1.0 / max(fps, 30.0))
                                v_last_pts_end = max(v_last_pts_end, pts_sec + dur_sec)
                        else:
                            decoded_audio_frames += 1
                except Exception:
                    corrupt_frames += 1

            if frozen_run_start is not None:
                end_t = max(last_sub_t, v_last_pts_end)
                span = end_t - frozen_run_start
                if span > max_frozen_span_sec:
                    frozen_spans.append(
                        {
                            "start_sec": round(frozen_run_start, 3),
                            "end_sec": round(end_t, 3),
                            "span_sec": round(span, 3),
                        }
                    )

    except Exception as exc:
        errors.append(f"Failed to open/demux media file: {exc}")
        return {"passed": False, "metrics": metrics, "errors": errors, "warnings": warnings}

    # Finalize durations & effective bitrates
    eff_v_dur = metrics.get("video_duration_sec", 0.0) or v_last_pts_end
    eff_a_dur = metrics.get("audio_duration_sec", 0.0) or a_last_pts_end
    if v_last_pts_end > 0 and abs(eff_v_dur - v_last_pts_end) > 0.25:
        eff_v_dur = v_last_pts_end
    if a_last_pts_end > 0 and abs(eff_a_dur - a_last_pts_end) > 0.25:
        eff_a_dur = a_last_pts_end

    eff_v_bitrate = metrics.get("video_bitrate_bps", 0) or (
        int((v_packet_bytes * 8) / eff_v_dur) if eff_v_dur > 0 else 0
    )
    eff_a_bitrate = metrics.get("audio_bitrate_bps", 0) or (
        int((a_packet_bytes * 8) / eff_a_dur) if eff_a_dur > 0 else 0
    )

    av_delta_ms = abs(eff_v_dur - eff_a_dur) * 1000.0 if (eff_v_dur > 0 and eff_a_dur > 0) else float("inf")
    audio_rms = math.sqrt(audio_sq_sum / audio_sample_count) if audio_sample_count > 0 else 0.0
    audio_rms_dbfs = 20.0 * math.log10(max(audio_rms, 1e-9))
    audio_peak_dbfs = 20.0 * math.log10(max(audio_peak, 1e-9))

    metrics.update(
        {
            "effective_video_duration_sec": round(eff_v_dur, 4),
            "effective_audio_duration_sec": round(eff_a_dur, 4),
            "effective_video_bitrate_bps": eff_v_bitrate,
            "effective_audio_bitrate_bps": eff_a_bitrate,
            "av_delta_ms": round(av_delta_ms, 2) if math.isfinite(av_delta_ms) else None,
            "decoded_video_frames": decoded_video_frames,
            "decoded_audio_frames": decoded_audio_frames,
            "corrupt_frames": corrupt_frames,
            "sampled_1s_count": len(sampled_1s_times),
            "black_frames": black_frames,
            "white_frames": white_frames,
            "frozen_spans": frozen_spans,
            "audio_rms_dbfs": round(audio_rms_dbfs, 2),
            "audio_peak_dbfs": round(audio_peak_dbfs, 2),
        }
    )

    # Assertions
    if metrics.get("width") != expected_width or metrics.get("height") != expected_height:
        errors.append(
            f"Resolution mismatch: got {metrics.get('width')}x{metrics.get('height')}, expected {expected_width}x{expected_height}"
        )
    if metrics.get("fps", 0.0) < min_fps:
        errors.append(f"FPS too low: {metrics.get('fps')} < {min_fps}")
    if not (min_duration <= eff_v_dur <= max_duration):
        errors.append(f"Duration {eff_v_dur:.2f}s out of bounds [{min_duration:.2f}s, {max_duration:.2f}s]")
    if eff_v_bitrate <= 0:
        errors.append("Zero video bitrate")
    if eff_a_bitrate <= 0 or decoded_audio_frames <= 0:
        errors.append("Zero audio bitrate or no decodable audio frames")
    if not math.isfinite(av_delta_ms) or av_delta_ms > max_av_delta_ms:
        errors.append(f"A/V duration delta {av_delta_ms:.2f}ms exceeds {max_av_delta_ms:.2f}ms")
    if corrupt_frames > 0:
        errors.append(f"Detected {corrupt_frames} corrupt video/audio packet(s)")
    if black_frames:
        errors.append(f"Detected {len(black_frames)} all-black sampled frame(s) (mean < {black_mean_threshold})")
    if white_frames:
        errors.append(f"Detected {len(white_frames)} all-white sampled frame(s) (mean > {white_mean_threshold})")
    if frozen_spans:
        errors.append(f"Detected {len(frozen_spans)} frozen span(s) > {max_frozen_span_sec}s: {frozen_spans}")
    if require_non_silent_audio and audio_peak_dbfs < -65.0:
        errors.append(f"Audio track is effectively silent (peak {audio_peak_dbfs:.1f} dBFS)")

    return {
        "passed": len(errors) == 0,
        "metrics": metrics,
        "errors": errors,
        "warnings": warnings,
    }


def extract_judge_review_bundle(
    video_path: str | Path,
    output_dir: str | Path,
    *,
    num_keyframes: int = 12,
    transcribe_audio: bool = False,
) -> Dict[str, Any]:
    """Extract evenly-spaced keyframes, contact sheet, audio WAV, and metadata summary for Gate 2 judge review."""
    src = Path(video_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    keyframes_dir = out / "keyframes"
    keyframes_dir.mkdir(parents=True, exist_ok=True)

    keyframe_records: List[Dict[str, Any]] = []
    audio_summary: Dict[str, Any] = {}

    with av.open(str(src)) as container:
        v_stream = next((s for s in container.streams if s.type == "video"), None)
        a_stream = next((s for s in container.streams if s.type == "audio"), None)
        if v_stream is None:
            raise ValueError(f"No video stream in {src}")

        duration = _stream_duration_sec(v_stream, container)
        if duration <= 0:
            duration = 1.0

        # Target timestamps evenly spaced inside (0.5s .. duration - 0.5s)
        margin = min(0.5, duration * 0.05)
        targets = np.linspace(margin, max(margin, duration - margin), num_keyframes).tolist()

        # Decode once sequentially and capture closest frame for each target
        captured: List[Optional[Image.Image]] = [None] * len(targets)
        captured_pts: List[float] = [0.0] * len(targets)
        next_idx = 0

        resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=16000) if a_stream else None
        pcm_chunks: List[np.ndarray] = []

        streams = [s for s in (v_stream, a_stream) if s is not None]
        for packet in container.demux(*streams):
            if packet.dts is None and packet.pts is None:
                continue
            if packet.stream.index == v_stream.index and next_idx < len(targets):
                for frame in packet.decode():
                    tb = float(frame.time_base or v_stream.time_base)
                    pts_sec = float(frame.pts * tb) if frame.pts is not None else 0.0
                    while next_idx < len(targets) and pts_sec >= targets[next_idx] - 1e-4:
                        rgb = frame.to_ndarray(format="rgb24")
                        captured[next_idx] = Image.fromarray(rgb)
                        captured_pts[next_idx] = pts_sec
                        next_idx += 1
            elif a_stream is not None and packet.stream.index == a_stream.index and resampler is not None:
                for a_frame in packet.decode():
                    for r_frame in resampler.resample(a_frame):
                        pcm_chunks.append(r_frame.to_ndarray().reshape(-1))

        # Fill any trailing target with the last seen frame if stream ended slightly early
        last_img: Optional[Image.Image] = None
        for idx in range(len(targets)):
            if captured[idx] is not None:
                last_img = captured[idx]
            elif last_img is not None:
                captured[idx] = last_img.copy()
                captured_pts[idx] = targets[idx]

        # Save individual keyframes
        thumbs: List[Tuple[Image.Image, float]] = []
        for idx, img in enumerate(captured):
            if img is None:
                continue
            ts = captured_pts[idx]
            fname = f"keyframe_{idx:02d}_{ts:05.2f}s.png"
            fpath = keyframes_dir / fname
            img.save(fpath)
            keyframe_records.append({"index": idx, "t_sec": round(ts, 2), "path": str(fpath)})
            thumbs.append((img, ts))

        # Build 4-column contact sheet
        if thumbs:
            cols = 4
            rows = math.ceil(len(thumbs) / cols)
            cell_w, cell_h = 270, 480
            sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (16, 16, 20))
            draw = ImageDraw.Draw(sheet)
            for idx, (img, ts) in enumerate(thumbs):
                r, c = divmod(idx, cols)
                resized = img.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
                x0, y0 = c * cell_w, r * cell_h
                sheet.paste(resized, (x0, y0))
                draw.rectangle([x0 + 6, y0 + 6, x0 + 96, y0 + 28], fill=(0, 0, 0))
                draw.text((x0 + 12, y0 + 10), f"#{idx:02d} {ts:05.1f}s", fill=(255, 255, 255))
            sheet_path = out / "contact_sheet.png"
            sheet.save(sheet_path)
        else:
            sheet_path = None

        # Save 16kHz mono WAV and audio summary
        audio_wav_path = out / "audio_16k.wav"
        if pcm_chunks:
            import wave

            pcm = np.concatenate(pcm_chunks).astype(np.int16)
            with wave.open(str(audio_wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(pcm.tobytes())
            norm = pcm.astype(np.float64) / 32768.0
            rms = float(np.sqrt(np.mean(norm * norm))) if norm.size else 0.0
            peak = float(np.max(np.abs(norm))) if norm.size else 0.0
            clipped = int(np.sum(np.abs(pcm) >= 32760))
            # Check silent windows (1s chunks with RMS < -50 dBFS)
            win = 16000
            silent_wins = 0
            total_wins = max(1, len(norm) // win)
            for w_idx in range(total_wins):
                seg = norm[w_idx * win : (w_idx + 1) * win]
                if seg.size and 20.0 * math.log10(max(float(np.sqrt(np.mean(seg * seg))), 1e-9)) < -50.0:
                    silent_wins += 1
            audio_summary = {
                "wav_path": str(audio_wav_path),
                "duration_sec": round(len(pcm) / 16000.0, 3),
                "rms_dbfs": round(20.0 * math.log10(max(rms, 1e-9)), 2),
                "peak_dbfs": round(20.0 * math.log10(max(peak, 1e-9)), 2),
                "clipped_samples": clipped,
                "silent_second_ratio": round(silent_wins / total_wins, 3),
            }

    # Optional transcript via faster_whisper using cached M: model if requested
    transcript_text: Optional[str] = None
    transcript_segments: List[Dict[str, Any]] = []
    if transcribe_audio and audio_summary.get("wav_path"):
        try:
            from faster_whisper import WhisperModel

            ct2_dir = resolve_data_dir(REPO_ROOT) / "models" / "ct2" / "distil-large-v3"
            model_ref = str(ct2_dir) if ct2_dir.is_dir() else "tiny"
            model = WhisperModel(model_ref, device="cpu", compute_type="int8")
            segs, _ = model.transcribe(audio_summary["wav_path"], vad_filter=True)
            for seg in segs:
                transcript_segments.append(
                    {"start": round(seg.start, 2), "end": round(seg.end, 2), "text": seg.text.strip()}
                )
            transcript_text = " ".join(s["text"] for s in transcript_segments).strip()
        except Exception as exc:
            audio_summary["transcription_error"] = str(exc)

    # Read adjacent metadata.json if present (e.g. story script / storyboard / source info)
    sidecar_meta: Optional[Dict[str, Any]] = None
    meta_candidate = src.parent / "metadata.json"
    if meta_candidate.is_file():
        try:
            sidecar_meta = json.loads(meta_candidate.read_text(encoding="utf-8"))
        except Exception:
            sidecar_meta = None

    manifest = {
        "video_path": str(src),
        "contact_sheet_path": str(sheet_path) if sheet_path else None,
        "keyframes": keyframe_records,
        "audio_summary": audio_summary,
        "transcript_text": transcript_text,
        "transcript_segments": transcript_segments,
        "sidecar_metadata": sidecar_meta,
    }
    manifest_path = out / "review_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def audit_division2_output_dir(
    output_dir: str | Path,
    *,
    min_shorts: int = 4,
    min_duration: float = 48.0,
    max_duration: float = 62.0,
    expected_width: int = 1080,
    expected_height: int = 1920,
    max_av_delta_ms: float = 50.0,
) -> Dict[str, Any]:
    """Audit a Division 2 output directory for >=4 valid 9:16 MP4 shorts."""
    out = Path(output_dir)
    errors: List[str] = []
    short_reports: List[Dict[str, Any]] = []

    if not out.is_dir():
        return {
            "passed": False,
            "output_dir": str(out),
            "short_count": 0,
            "shorts": [],
            "errors": [f"Directory does not exist: {out}"],
        }

    short_files = sorted(
        [p for p in out.iterdir() if p.is_file() and p.name.startswith("short_") and p.suffix.lower() == ".mp4"]
    )
    if len(short_files) < min_shorts:
        errors.append(f"Expected >= {min_shorts} shorts in {out}, found {len(short_files)}: {[p.name for p in short_files]}")

    for sf in short_files:
        rep = audit_video_file(
            sf,
            min_duration=min_duration,
            max_duration=max_duration,
            expected_width=expected_width,
            expected_height=expected_height,
            max_av_delta_ms=max_av_delta_ms,
        )
        rep["filename"] = sf.name
        short_reports.append(rep)
        if not rep["passed"]:
            errors.append(f"{sf.name} failed audit: {'; '.join(rep['errors'])}")

    return {
        "passed": len(errors) == 0,
        "output_dir": str(out),
        "short_count": len(short_files),
        "shorts": short_reports,
        "errors": errors,
    }


def audit_workspace_hygiene(repo_root: str | Path = REPO_ROOT) -> Dict[str, Any]:
    """Verify M: drive isolation, publication_history.json == [], and compose bind-mount hygiene."""
    root = Path(repo_root)
    errors: List[str] = []
    details: Dict[str, Any] = {"repo_root": str(root)}

    # 1. publication_history.json == []
    pub_hist = resolve_data_dir(root) / "publication_history.json"
    if not pub_hist.is_file():
        errors.append(f"Missing publication_history.json at {pub_hist}")
    else:
        try:
            parsed = json.loads(pub_hist.read_text(encoding="utf-8"))
            details["publication_history"] = parsed
            if parsed != []:
                errors.append(f"publication_history.json must equal [], got {parsed!r}")
        except Exception as exc:
            errors.append(f"Invalid JSON in publication_history.json: {exc}")

    # 2. shared.paths resolution check (if implemented)
    try:
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        import shared.paths as sp  # type: ignore

        resolved = {
            "REPO_ROOT": str(getattr(sp, "REPO_ROOT", "")),
            "DATA_DIR": str(getattr(sp, "DATA_DIR", "")),
            "MODELS_DIR": str(getattr(sp, "MODELS_DIR", "")),
            "MODEL_CACHE_DIR": str(getattr(sp, "MODEL_CACHE_DIR", "")),
            "TMP_DIR": str(getattr(sp, "TMP_DIR", "")),
        }
        details["shared_paths"] = resolved
        if os.name == "nt":
            root_norm = os.path.normcase(os.path.abspath(str(root)))
            for k, val in resolved.items():
                val_norm = os.path.normcase(os.path.abspath(val))
                if not val_norm.startswith(root_norm):
                    errors.append(f"shared.paths.{k}={val!r} escapes repo root {root}")
    except ImportError:
        details["shared_paths"] = "not_available"

    # 3. Cache environment variables check (if set, must not point to C:\Users\... outside repo)
    env_checks: Dict[str, str] = {}
    root_norm = os.path.normcase(os.path.abspath(str(root)))
    for var in ("HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME", "PIP_CACHE_DIR", "TMPDIR", "TEMP", "TMP"):
        val = os.environ.get(var)
        if val:
            env_checks[var] = val
            if os.name == "nt":
                val_norm = os.path.normcase(os.path.abspath(val))
                if var in ("HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME", "PIP_CACHE_DIR") and not val_norm.startswith(root_norm):
                    errors.append(f"Cache env {var}={val!r} points outside {root}")
    details["env_vars"] = env_checks

    # 4. docker-compose.yml check (on host where file exists)
    compose_path = root / "docker-compose.yml"
    if compose_path.is_file():
        compose_txt = compose_path.read_text(encoding="utf-8")
        details["docker_compose_checked"] = True
        if "models_cache" in compose_txt:
            errors.append("docker-compose.yml still references shadowing 'models_cache' named volume")
    else:
        details["docker_compose_checked"] = False

    return {"passed": len(errors) == 0, "details": details, "errors": errors}


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Project Aether Black-Box Acceptance Auditor")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("audit-div1", help="Audit a Division 1 1-minute 9:16 MP4")
    p1.add_argument("video_path")
    p1.add_argument("--judge-out", default=None, help="Optional folder to extract keyframes & audio for Gate 2 judge")
    p1.add_argument("--transcribe", action="store_true")

    p2 = sub.add_parser("audit-div2", help="Audit a Division 2 output directory")
    p2.add_argument("output_dir")
    p2.add_argument("--min-shorts", type=int, default=4)
    p2.add_argument("--judge-out", default=None, help="Optional folder to extract keyframes & audio for short_1..N")

    p3 = sub.add_parser("audit-hygiene", help="Audit M: drive isolation and publication_history.json")
    p3.add_argument("--repo-root", default=str(REPO_ROOT))

    args = parser.parse_args()
    if args.cmd == "audit-div1":
        res = audit_video_file(args.video_path)
        if args.judge_out:
            res["judge_bundle"] = extract_judge_review_bundle(
                args.video_path, args.judge_out, transcribe_audio=args.transcribe
            )
    elif args.cmd == "audit-div2":
        res = audit_division2_output_dir(args.output_dir, min_shorts=args.min_shorts)
        if args.judge_out:
            bundles = {}
            for srep in res.get("shorts", []):
                fpath = srep["metrics"]["file_path"]
                sub_out = Path(args.judge_out) / Path(fpath).stem
                bundles[Path(fpath).name] = extract_judge_review_bundle(fpath, sub_out, num_keyframes=8)
            res["judge_bundles"] = bundles
    else:
        res = audit_workspace_hygiene(args.repo_root)

    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(_cli())
