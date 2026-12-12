"""
wsl2_gpu/tts_engine.py
Stage 2: Artifact-Free Neural Voiceover & Word-Level Alignment (Division 1).

1. Primary: `edge-tts` neural voices dynamically matched to any arbitrary style/tone.
2. In-process offline fallbacks (no external `piper` CLI delegation):
   a) `kokoro-onnx` (in-process ONNX if cached <= 500 MB under `TTS_MODELS_DIR` on M:)
   b) Windows SAPI COM (`win32com.client` in-process `SAPI.SpVoice` + `SpFileStream`)
   c) Emergency pure-Python formant stub (`_synthesize_formant_speech`)
3. Broadcast normalization (`loudnorm=I=-16:TP=-1.5:LRA=11` + highpass/de-ess) via
   `wsl2_gpu.media_tools.run_ffmpeg`, per-shot speech pacing targeting
   `post_trim_shot_dur - 0.3s` (never mid-word truncation), padded cleanly with trailing
   silence/room tone to exact `post_trim_shot_dur`.
4. Word-level alignment via cached Faster-Whisper (`data/models/ct2/distil-large-v3`
   or `tiny`) with strict monotonic timestamp validation (`end > start`, zero overlaps).
"""

from __future__ import annotations

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ.setdefault("OMP_NUM_THREADS", "4")

import asyncio
import json
import logging
import math
import shutil
import struct
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from shared.paths import (  # noqa: E402
    MODEL_CACHE_DIR,
    TMP_DIR,
    TTS_MODELS_DIR,
    configure_m_drive_isolation,
)
from wsl2_gpu.media_tools import run_ffmpeg  # noqa: E402

logger = logging.getLogger("TTSEngine")

# Persona / keyword -> Edge-TTS neural voice mapping
VOICE_MAP: Dict[str, str] = {
    "cyberpunk": "en-US-ChristopherNeural",
    "retro_cyberpunk": "en-US-ChristopherNeural",
    "narrator": "en-US-ChristopherNeural",
    "noir": "en-US-RogerNeural",
    "comic_noir": "en-US-RogerNeural",
    "grindhouse": "en-US-RogerNeural",
    "anime": "en-US-JennyNeural",
    "ghibli": "en-US-JennyNeural",
    "studio_ghibli_anime": "en-US-JennyNeural",
    "watercolor": "en-US-AriaNeural",
    "storybook": "en-US-AriaNeural",
    "cartoon": "en-US-GuyNeural",
    "pixar": "en-US-GuyNeural",
    "pixar_3d_cartoon": "en-US-GuyNeural",
    "voxel": "en-US-GuyNeural",
    "photoreal": "en-US-EricNeural",
    "photoreal_cinematic": "en-US-EricNeural",
    "documentary": "en-US-AndrewNeural",
}

_WHISPER_MODEL = None
_EDGE_TTS_CACHE: Dict[Tuple[str, str, str], bytes] = {}
_EDGE_TTS_CACHE_MAX = 64


def resolve_voice_for_style(voice_persona: str) -> str:
    """Dynamically matches any arbitrary style string or persona key to an Edge-TTS neural voice."""
    low = (voice_persona or "narrator").strip().lower()
    if low in VOICE_MAP:
        return VOICE_MAP[low]

    if any(k in low for k in ("watercolor", "storybook", "fairy", "poetic", "pastel", "dream", "gentle")):
        return "en-US-AriaNeural"
    if any(k in low for k in ("anime", "ghibli", "shinkai", "cel", "manga", "magic")):
        return "en-US-JennyNeural"
    if any(k in low for k in ("noir", "grindhouse", "16mm", "1970", "gritty", "gothic", "dark", "thriller")):
        return "en-US-RogerNeural"
    if any(k in low for k in ("documentary", "nature", "science", "history", "essay", "calm")):
        return "en-US-AndrewNeural"
    if any(k in low for k in ("voxel", "pixel", "cartoon", "pixar", "clay", "stop-motion", "playful", "comedy")):
        return "en-US-GuyNeural"
    if any(k in low for k in ("cyberpunk", "sci-fi", "scifi", "neon", "futur")):
        return "en-US-ChristopherNeural"
    return "en-US-EricNeural"


def get_whisper_model():
    """
    Lazily loads Faster-Whisper on CPU int8 (`cpu_threads=4`).
    When `AETHER_TTS_FAST_ALIGN=1` (default), prefers `tiny` (~0.3s/shot, <= 75 MB cached
    inside `data/models/ct2`) with `distil-large-v3` fallback; otherwise prefers
    `distil-large-v3` with `tiny` fallback.
    """
    global _WHISPER_MODEL
    if _WHISPER_MODEL is not None:
        return _WHISPER_MODEL

    configure_m_drive_isolation()
    fast_align = os.getenv("AETHER_TTS_FAST_ALIGN", "1").strip().lower() not in ("0", "false", "no")
    ct2_root = Path(MODEL_CACHE_DIR) / "ct2"
    local_distil = ct2_root / "distil-large-v3"
    local_tiny = ct2_root / "tiny"

    try:
        from faster_whisper import WhisperModel  # type: ignore

        def _try_tiny() -> Optional[Any]:
            if local_tiny.exists() and (local_tiny / "model.bin").exists():
                try:
                    return WhisperModel(
                        str(local_tiny),
                        device="cpu",
                        compute_type="int8",
                        cpu_threads=4,
                        local_files_only=True,
                    )
                except Exception as exc:
                    logger.debug(f"Local ct2/tiny load failed ({exc}); trying HuggingFace tiny.")
            try:
                return WhisperModel(
                    "tiny",
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=4,
                    download_root=str(ct2_root),
                )
            except Exception as exc:
                logger.debug(f"Faster-Whisper tiny load failed ({exc}).")
                return None

        def _try_distil() -> Optional[Any]:
            if local_distil.exists() and (local_distil / "model.bin").exists():
                try:
                    return WhisperModel(
                        str(local_distil),
                        device="cpu",
                        compute_type="int8",
                        cpu_threads=4,
                        local_files_only=True,
                    )
                except Exception as exc:
                    logger.debug(f"Cached ct2/distil-large-v3 load skipped ({exc}).")
            return None

        if fast_align:
            _WHISPER_MODEL = _try_tiny() or _try_distil()
        else:
            _WHISPER_MODEL = _try_distil() or _try_tiny()
    except Exception as e:
        logger.warning(f"Could not load faster-whisper model ({e})")
    return _WHISPER_MODEL


def _validate_monotonic_words(
    words: List[Dict[str, Any]],
    audio_dur: float,
) -> List[Dict[str, Any]]:
    """Enforces strictly monotonic, non-overlapping positive-duration word timestamps."""
    if not words:
        return []
    cleaned: List[Dict[str, Any]] = []
    cursor = 0.0
    for item in words:
        w_txt = str(item.get("word", "")).strip()
        if not w_txt:
            continue
        start = max(cursor, float(item.get("start", cursor)))
        end = max(start + 0.04, float(item.get("end", start + 0.08)))
        if audio_dur > 0.0:
            if start >= audio_dur:
                break
            end = min(audio_dur, end)
            if end <= start:
                end = min(audio_dur, start + 0.04)
        cursor = end
        cleaned.append(
            {
                "word": w_txt,
                "start": round(start, 3),
                "end": round(end, 3),
                "probability": round(float(item.get("probability", 1.0)), 3),
            }
        )
    return cleaned


def _align_words_faster_whisper(wav_path: Path, text: str) -> List[Dict[str, Any]]:
    """Extracts word timestamps via Faster-Whisper with validated monotonic ordering."""
    dur = get_audio_duration_seconds(wav_path)
    words: List[Dict[str, Any]] = []
    try:
        whisper = get_whisper_model()
        if whisper is not None:
            segments, _ = whisper.transcribe(
                str(wav_path),
                word_timestamps=True,
                beam_size=1,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            for seg in segments:
                for w in (seg.words or []):
                    clean_w = w.word.strip()
                    if clean_w:
                        words.append(
                            {
                                "word": clean_w,
                                "start": float(w.start),
                                "end": float(w.end),
                                "probability": float(getattr(w, "probability", 0.95)),
                            }
                        )
    except Exception as e:
        logger.info(f"Faster-Whisper alignment fallback: {e}")

    validated = _validate_monotonic_words(words, dur)
    if not validated:
        validated = _estimate_words(text, dur)
    return validated


def _compute_active_speech_gain_db(wav_path: Path, target_rms_dbfs: float = -16.0) -> float:
    """
    Computes deterministic gain (dB) from active-speech RMS (`|x| > 100/32768`),
    avoiding ffmpeg 4.4.2 single-pass `loudnorm` <3.0s integration attenuation bugs.
    """
    import numpy as np  # type: ignore

    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    if not raw:
        return 0.0
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if samples.size == 0:
        return 0.0
    active = samples[np.abs(samples) > (100.0 / 32768.0)]
    subset = active if active.size >= 64 else samples
    rms = float(np.sqrt(np.mean(np.square(subset))))
    if rms <= 1e-6:
        return 0.0
    rms_db = 20.0 * math.log10(rms)
    return max(-12.0, min(18.0, float(target_rms_dbfs) - rms_db))


def _normalize_and_pad_wav(
    input_audio_path: Path,
    output_wav_path: Path,
    *,
    sample_rate: int = 24000,
    target_duration_sec: Optional[float] = None,
    atempo: Optional[float] = None,
) -> Path:
    """
    Applies optional gentle pacing (`atempo <= 1.25`), bandpass speech cleanup
    (`highpass=f=80,lowpass=f=11000`), deterministic active-speech RMS normalization
    targeting `-16.0 dBFS` with true-peak limiting (`alimiter=limit=0.8414:level=disabled`,
    `-1.5 dBFS` ceiling), and optionally pads trailing silence to `target_duration_sec`.
    """
    configure_m_drive_isolation()
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_pre = Path(TMP_DIR) / f"tts_pre_{output_wav_path.stem}_{os.getpid()}.wav"
    tmp_wav = Path(TMP_DIR) / f"tts_norm_{output_wav_path.stem}_{os.getpid()}.wav"

    pre_af: List[str] = []
    if atempo is not None and 1.01 < float(atempo) <= 1.25:
        pre_af.append(f"atempo={float(atempo):.4f}")
    pre_af.extend(["highpass=f=80", "lowpass=f=11000"])

    try:
        run_ffmpeg(
            [
                "-y",
                "-i",
                str(input_audio_path),
                "-af",
                ",".join(pre_af),
                "-ar",
                str(sample_rate),
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(tmp_pre),
            ]
        )

        gain_db = _compute_active_speech_gain_db(tmp_pre, target_rms_dbfs=-16.0)
        norm_af: List[str] = [
            f"volume={gain_db:.3f}dB",
            "alimiter=limit=0.8414:level=disabled",
        ]
        if target_duration_sec is not None and target_duration_sec > 0.0:
            norm_af.append(f"apad=whole_dur={target_duration_sec:.4f}")

        cmd = [
            "-y",
            "-i",
            str(tmp_pre),
            "-af",
            ",".join(norm_af),
        ]
        if target_duration_sec is not None and target_duration_sec > 0.0:
            cmd.extend(["-t", f"{target_duration_sec:.4f}"])
        cmd.extend(["-ar", str(sample_rate), "-ac", "1", "-c:a", "pcm_s16le", str(tmp_wav)])

        run_ffmpeg(cmd)
        if tmp_wav.exists():
            shutil.move(str(tmp_wav), str(output_wav_path))
        return output_wav_path
    finally:
        for p in (tmp_pre, tmp_wav):
            if p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass


def _synthesize_edge_tts(
    text: str,
    temp_mp3: Path,
    voice: str,
    rate_str: str = "+0%",
) -> bool:
    """Runs Edge-TTS synthesis safely (with bounded in-memory cache) inside or outside an asyncio loop."""
    cache_key = (voice, rate_str, text)
    cached_bytes = _EDGE_TTS_CACHE.get(cache_key)
    if cached_bytes is not None:
        temp_mp3.parent.mkdir(parents=True, exist_ok=True)
        temp_mp3.write_bytes(cached_bytes)
        return len(cached_bytes) > 1000

    import edge_tts  # type: ignore

    async def _run():
        comm = edge_tts.Communicate(text, voice, rate=rate_str)
        await comm.save(str(temp_mp3))

    try:
        asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(asyncio.run, _run()).result()
    except RuntimeError:
        asyncio.run(_run())

    if temp_mp3.exists() and temp_mp3.stat().st_size > 1000:
        if len(_EDGE_TTS_CACHE) >= _EDGE_TTS_CACHE_MAX:
            _EDGE_TTS_CACHE.pop(next(iter(_EDGE_TTS_CACHE)))
        _EDGE_TTS_CACHE[cache_key] = temp_mp3.read_bytes()
        return True
    return False


def _synthesize_kokoro_inprocess(text: str, raw_wav: Path, sample_rate: int = 24000) -> bool:
    """In-process offline Kokoro ONNX neural TTS if <= 500 MB weights are cached on M:."""
    tts_dir = Path(TTS_MODELS_DIR)
    if not tts_dir.exists():
        return False
    onnx_candidates = list(tts_dir.glob("*.onnx"))
    voices_candidates = list(tts_dir.glob("voices*.bin")) + list(tts_dir.glob("voices*.json"))
    if not onnx_candidates or not voices_candidates:
        return False

    try:
        from kokoro_onnx import Kokoro  # type: ignore

        kokoro = Kokoro(str(onnx_candidates[0]), str(voices_candidates[0]))
        samples, sr = kokoro.create(text, voice="af_sarah", speed=1.0, lang="en-us")
        import numpy as np  # type: ignore

        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
        with wave.open(str(raw_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            wf.writeframes(pcm.tobytes())
        return raw_wav.exists() and raw_wav.stat().st_size > 1000
    except Exception as exc:
        logger.debug(f"Kokoro ONNX offline fallback unavailable: {exc}")
        return False


def _synthesize_windows_sapi_com(text: str, raw_wav: Path, rate: int = 1) -> bool:
    """In-process Windows SAPI COM synthesis via `win32com.client` (zero external CLI subprocess)."""
    if sys.platform != "win32":
        return False
    try:
        import pythoncom  # type: ignore
        import win32com.client  # type: ignore

        pythoncom.CoInitialize()
        voice = None
        stream = None
        try:
            voice = win32com.client.Dispatch("SAPI.SpVoice")
            stream = win32com.client.Dispatch("SAPI.SpFileStream")
            # SSFMCreateForWrite = 3
            stream.Open(str(raw_wav), 3, False)
            voice.AudioOutputStream = stream
            voice.Rate = int(max(-10, min(10, rate)))
            voice.Speak(text)
            stream.Close()
        finally:
            stream = None
            voice = None
            import gc
            gc.collect()
            pythoncom.CoUninitialize()
        return raw_wav.exists() and raw_wav.stat().st_size > 1000
    except Exception as exc:
        logger.debug(f"In-process Windows SAPI COM fallback failed: {exc}")
        return False


def synthesize_speech_wav(
    text: str,
    output_wav_path: Path,
    voice_persona: str = "narrator",
    sample_rate: int = 24000,
    target_duration_sec: Optional[float] = None,
) -> Tuple[Path, List[Dict[str, Any]]]:
    """
    Synthesizes artifact-free voiceover and extracts monotonic word timestamps.

    When `target_duration_sec` (`post_trim_shot_dur`) is provided, targets spoken
    speech duration `post_trim_shot_dur - 0.30s` (adjusting natural Edge-TTS speaking
    rate if needed rather than truncating mid-word) and pads trailing silence cleanly
    to match `target_duration_sec`.
    """
    configure_m_drive_isolation()
    output_wav_path = Path(output_wav_path)
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)

    clean_text = (text or "").strip() or "Watch closely as the story unfolds."
    voice = resolve_voice_for_style(voice_persona)
    tmp_dir = Path(TMP_DIR)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    raw_audio: Optional[Path] = None

    # 1. Primary: Edge-TTS Neural Voiceover
    temp_mp3 = tmp_dir / f"edge_{output_wav_path.stem}_{os.getpid()}.mp3"
    temp_wav = tmp_dir / f"edge_raw_{output_wav_path.stem}_{os.getpid()}.wav"
    atempo_factor: Optional[float] = None
    try:
        if _synthesize_edge_tts(clean_text, temp_mp3, voice=voice, rate_str="+0%"):
            run_ffmpeg(["-y", "-i", str(temp_mp3), "-ar", str(sample_rate), "-ac", "1", "-c:a", "pcm_s16le", str(temp_wav)])
            spoken_dur = get_audio_duration_seconds(temp_wav)
            if target_duration_sec is not None and target_duration_sec > 1.0:
                desired_speech_dur = max(0.6, float(target_duration_sec) - 0.30)
                if spoken_dur > desired_speech_dur + 0.25:
                    ratio = spoken_dur / desired_speech_dur
                    if ratio <= 1.22:
                        # Avoid redundant second Edge-TTS call; apply gentle natural atempo
                        atempo_factor = min(1.25, max(1.02, ratio))
                    else:
                        pct = int(round((ratio - 1.0) * 100.0))
                        pct = max(5, min(35, pct))
                        if _synthesize_edge_tts(clean_text, temp_mp3, voice=voice, rate_str=f"+{pct}%"):
                            run_ffmpeg(["-y", "-i", str(temp_mp3), "-ar", str(sample_rate), "-ac", "1", "-c:a", "pcm_s16le", str(temp_wav)])
            raw_audio = temp_wav
    except Exception as e:
        logger.warning(f"Edge-TTS synthesis error ({e}); trying in-process offline neural/COM fallback.")
    finally:
        if temp_mp3.exists():
            try:
                temp_mp3.unlink()
            except Exception:
                pass

    # 2. Offline In-Process Fallback A: Kokoro ONNX (<= 500 MB cached on M:)
    if raw_audio is None:
        kokoro_wav = tmp_dir / f"kokoro_{output_wav_path.stem}_{os.getpid()}.wav"
        if _synthesize_kokoro_inprocess(clean_text, kokoro_wav, sample_rate=sample_rate):
            raw_audio = kokoro_wav
            logger.info(f"✅ Kokoro ONNX offline TTS synthesized: {output_wav_path.name}")

    # 3. Offline In-Process Fallback B: Windows SAPI COM (no external CLI)
    if raw_audio is None:
        sapi_wav = tmp_dir / f"sapi_{output_wav_path.stem}_{os.getpid()}.wav"
        if _synthesize_windows_sapi_com(clean_text, sapi_wav, rate=1):
            if target_duration_sec is not None and target_duration_sec > 1.0:
                desired_speech_dur = max(0.6, float(target_duration_sec) - 0.30)
                spoken_dur = get_audio_duration_seconds(sapi_wav)
                if spoken_dur > desired_speech_dur + 0.25:
                    ratio = spoken_dur / desired_speech_dur
                    new_rate = max(2, min(9, int(round((ratio - 1.0) * 14.0)) + 1))
                    sapi_fast = tmp_dir / f"sapi_fast_{output_wav_path.stem}_{os.getpid()}.wav"
                    if _synthesize_windows_sapi_com(clean_text, sapi_fast, rate=new_rate):
                        try:
                            sapi_wav.unlink()
                        except Exception:
                            pass
                        sapi_wav = sapi_fast
            raw_audio = sapi_wav
            logger.info(f"✅ In-process Windows SAPI COM synthesized: {output_wav_path.name}")

    # 4. Absolute last-resort emergency stub
    if raw_audio is None:
        logger.warning(f"Using emergency formant speech stub for {output_wav_path.name}")
        raw_audio = tmp_dir / f"stub_{output_wav_path.stem}_{os.getpid()}.wav"
        _synthesize_formant_speech(clean_text, raw_audio, sample_rate)

    # Normalize & lock to exact target_duration_sec (gentle atempo <= 1.25x if slightly over, else trailing pad)
    spoken_dur_before_pad = get_audio_duration_seconds(raw_audio)
    if target_duration_sec is not None and target_duration_sec > 1.0 and atempo_factor is None:
        max_speech_dur = max(0.6, float(target_duration_sec) - 0.15)
        if spoken_dur_before_pad > max_speech_dur:
            atempo_factor = min(1.25, max(1.02, spoken_dur_before_pad / max_speech_dur))

    expected_spoken = spoken_dur_before_pad / (atempo_factor if atempo_factor else 1.0)
    effective_pad_dur = None
    if target_duration_sec is not None and target_duration_sec > 0.0:
        effective_pad_dur = max(float(target_duration_sec), expected_spoken)

    try:
        _normalize_and_pad_wav(
            raw_audio,
            output_wav_path,
            sample_rate=sample_rate,
            target_duration_sec=effective_pad_dur,
            atempo=atempo_factor,
        )
    finally:
        if raw_audio.exists() and raw_audio != output_wav_path:
            try:
                raw_audio.unlink()
            except Exception:
                pass

    word_timestamps = _align_words_faster_whisper(output_wav_path, clean_text)
    sidecar_json = output_wav_path.with_suffix(".words.json")
    with open(sidecar_json, "w", encoding="utf-8") as f:
        json.dump(word_timestamps, f, indent=2)

    logger.info(
        f"✅ Voiceover ready ({voice}): {output_wav_path.name} "
        f"({get_audio_duration_seconds(output_wav_path):.2f}s, {len(word_timestamps)} words)"
    )
    return output_wav_path, word_timestamps


def _estimate_words(text: str, duration: float) -> List[Dict[str, Any]]:
    """Linear fallback when ASR alignment is unavailable."""
    words = text.split()
    if not words:
        return []
    safe_dur = max(0.1 * len(words), float(duration))
    time_per_word = safe_dur / float(len(words))
    return [
        {
            "word": w,
            "start": round(i * time_per_word, 3),
            "end": round((i + 1) * time_per_word, 3),
            "probability": 0.9,
        }
        for i, w in enumerate(words)
    ]


def _synthesize_formant_speech(text: str, output_path: Path, sample_rate: int = 24000) -> Path:
    """Emergency test stub only; never used when Edge-TTS, Kokoro ONNX, or SAPI COM succeed."""
    words = text.split()
    total_audio_samples: List[int] = []
    base_f0 = 135.0

    for word_idx, word in enumerate(words):
        syllable_count = max(1, len(word) // 3)
        word_duration_sec = 0.18 + (syllable_count * 0.08)
        num_samples = max(1, int(word_duration_sec * sample_rate))
        pitch_drift = math.sin((word_idx / max(1, len(words))) * math.pi) * 15.0
        f0 = base_f0 + pitch_drift

        for i in range(num_samples):
            t = i / sample_rate
            env = math.sin((i / num_samples) * math.pi) ** 1.2
            vocal_wave = (
                0.55 * math.sin(2.0 * math.pi * f0 * t)
                + 0.25 * math.sin(2.0 * math.pi * (f0 * 2.1) * t)
                + 0.15 * math.sin(2.0 * math.pi * (f0 * 3.4) * t)
                + 0.05 * math.sin(2.0 * math.pi * (f0 * 5.2) * t)
            )
            sample_val = int(vocal_wave * env * 22000.0)
            total_audio_samples.append(max(-32767, min(32767, sample_val)))

        pause_samples = int(0.08 * sample_rate)
        if word.endswith((".", "!", "?", ":")):
            pause_samples = int(0.35 * sample_rate)
        elif word.endswith(","):
            pause_samples = int(0.18 * sample_rate)
        total_audio_samples.extend([0] * pause_samples)

    total_audio_samples.extend([0] * int(0.25 * sample_rate))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        raw_bytes = struct.pack(f"<{len(total_audio_samples)}h", *total_audio_samples)
        wf.writeframes(raw_bytes)

    return output_path


def get_audio_duration_seconds(wav_path: Path) -> float:
    """Returns the exact duration of a WAV file in seconds."""
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return frames / float(rate)
