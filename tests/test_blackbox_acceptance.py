"""Black-box acceptance and Gate 1 audit tests for Project Aether.

Fast self-tests of the black-box media auditor and state hygiene run in standard
`pytest tests/ -q` (~2-3s). Full Gate 1 live artifact & HTTP checks run when
`AETHER_RUN_ACCEPTANCE=1` is set.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import List

import av
import numpy as np
import pytest

from tests.media_acceptance_auditor import (
    REPO_ROOT,
    audit_division2_output_dir,
    audit_video_file,
    audit_workspace_hygiene,
    extract_judge_review_bundle,
    resolve_data_dir,
)


ACCEPTANCE_ENABLED = os.environ.get("AETHER_RUN_ACCEPTANCE", "0") == "1"


def _write_synthetic_mp4(
    out_path: Path,
    *,
    width: int = 1080,
    height: int = 1920,
    fps: int = 24,
    v_duration_sec: float = 3.0,
    a_duration_sec: float = 3.0,
    include_audio: bool = True,
    mode: str = "dynamic",
) -> Path:
    """Create a synthetic H.264 + AAC MP4 using PyAV for black-box auditor verification."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_v_frames = int(round(v_duration_sec * fps))
    sample_rate = 48000

    with av.open(str(out_path), mode="w") as container:
        v_stream = container.add_stream("libx264", rate=fps)
        v_stream.width = width
        v_stream.height = height
        v_stream.pix_fmt = "yuv420p"
        v_stream.options = {"preset": "ultrafast", "crf": "28"}

        a_stream = None
        if include_audio:
            a_stream = container.add_stream("aac", rate=sample_rate)
            a_stream.layout = "mono"

        # Generate video frames
        base_pattern = np.zeros((height, width, 3), dtype=np.uint8)
        for idx in range(total_v_frames):
            t = idx / float(fps)
            if mode == "black":
                rgb = np.zeros((height, width, 3), dtype=np.uint8)
            elif mode == "white":
                rgb = np.full((height, width, 3), 255, dtype=np.uint8)
            elif mode == "frozen" and 0.5 <= t <= 2.5:
                rgb = base_pattern
            else:
                # Smooth moving color gradient so consecutive frames differ measurably
                shift = int((idx * 17) % 200)
                rgb = np.empty((height, width, 3), dtype=np.uint8)
                rgb[:, :, 0] = (40 + shift) % 255
                rgb[:, :, 1] = (90 + (idx * 7)) % 255
                rgb[:, :, 2] = 140
                # Moving vertical band
                band_y = (idx * 30) % max(1, height - 120)
                rgb[band_y : band_y + 120, :, :] = 220
                if mode == "frozen" and t < 0.5:
                    base_pattern = rgb.copy()

            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = idx
            for packet in v_stream.encode(frame):
                container.mux(packet)

        for packet in v_stream.encode():
            container.mux(packet)

        if a_stream is not None:
            total_samples = int(round(a_duration_sec * sample_rate))
            chunk = 1024
            pts = 0
            for start in range(0, total_samples, chunk):
                n = min(chunk, total_samples - start)
                t_arr = (np.arange(start, start + n, dtype=np.float32)) / float(sample_rate)
                tone = (0.25 * np.sin(2.0 * math.pi * 440.0 * t_arr)).astype(np.float32)
                a_frame = av.AudioFrame.from_ndarray(tone.reshape(1, -1), format="flt", layout="mono")
                a_frame.sample_rate = sample_rate
                a_frame.pts = pts
                pts += n
                for packet in a_stream.encode(a_frame):
                    container.mux(packet)
            for packet in a_stream.encode():
                container.mux(packet)

    return out_path


# ─── ALWAYS-ON FAST BLACK-BOX AUDITOR SELF-TESTS & STATE HYGIENE ──────────────


def test_publication_history_is_clean_at_rest():
    """R4: data/publication_history.json must exist and equal []."""
    pub_path = resolve_data_dir(REPO_ROOT) / "publication_history.json"
    assert pub_path.is_file(), f"Missing {pub_path}"
    data = json.loads(pub_path.read_text(encoding="utf-8"))
    assert data == [], f"Expected publication_history.json == [], got {data!r}"


def test_auditor_accepts_valid_9_16_av_mp4(tmp_path: Path):
    mp4 = _write_synthetic_mp4(tmp_path / "valid.mp4", v_duration_sec=3.0, a_duration_sec=3.0)
    res = audit_video_file(mp4, min_duration=2.5, max_duration=3.5, require_non_silent_audio=True)
    assert res["passed"], f"Expected valid MP4 to pass, got errors: {res['errors']}"
    assert res["metrics"]["width"] == 1080
    assert res["metrics"]["height"] == 1920
    assert res["metrics"]["av_delta_ms"] <= 50.0


def test_auditor_rejects_black_and_white_frames(tmp_path: Path):
    black_mp4 = _write_synthetic_mp4(tmp_path / "black.mp4", mode="black")
    res_black = audit_video_file(black_mp4, min_duration=2.0, max_duration=4.0)
    assert not res_black["passed"]
    assert any("all-black" in e for e in res_black["errors"])

    white_mp4 = _write_synthetic_mp4(tmp_path / "white.mp4", mode="white")
    res_white = audit_video_file(white_mp4, min_duration=2.0, max_duration=4.0)
    assert not res_white["passed"]
    assert any("all-white" in e for e in res_white["errors"])


def test_auditor_rejects_frozen_span_over_1_5s(tmp_path: Path):
    frozen_mp4 = _write_synthetic_mp4(tmp_path / "frozen.mp4", v_duration_sec=3.5, a_duration_sec=3.5, mode="frozen")
    res = audit_video_file(frozen_mp4, min_duration=2.0, max_duration=5.0, max_frozen_span_sec=1.5)
    assert not res["passed"]
    assert any("frozen span" in e for e in res["errors"])


def test_auditor_rejects_av_desync_and_wrong_resolution_and_missing_audio(tmp_path: Path):
    desync_mp4 = _write_synthetic_mp4(tmp_path / "desync.mp4", v_duration_sec=3.0, a_duration_sec=3.3)
    res_desync = audit_video_file(desync_mp4, min_duration=2.0, max_duration=4.0, max_av_delta_ms=50.0)
    assert not res_desync["passed"]
    assert any("A/V duration delta" in e for e in res_desync["errors"])

    wrong_res_mp4 = _write_synthetic_mp4(tmp_path / "landscape.mp4", width=640, height=360)
    res_dim = audit_video_file(wrong_res_mp4, min_duration=2.0, max_duration=4.0)
    assert not res_dim["passed"]
    assert any("Resolution mismatch" in e for e in res_dim["errors"])

    silent_mp4 = _write_synthetic_mp4(tmp_path / "no_audio.mp4", include_audio=False)
    res_no_audio = audit_video_file(silent_mp4, min_duration=2.0, max_duration=4.0)
    assert not res_no_audio["passed"]
    assert any("Missing audio stream" in e for e in res_no_audio["errors"])


def test_judge_bundle_extractor_produces_keyframes_and_audio(tmp_path: Path):
    mp4 = _write_synthetic_mp4(tmp_path / "bundle_src.mp4", v_duration_sec=3.0, a_duration_sec=3.0)
    bundle_dir = tmp_path / "judge_bundle"
    manifest = extract_judge_review_bundle(mp4, bundle_dir, num_keyframes=6, transcribe_audio=False)
    assert len(manifest["keyframes"]) == 6
    assert Path(manifest["contact_sheet_path"]).is_file()
    assert Path(manifest["audio_summary"]["wav_path"]).is_file()
    assert Path(manifest["manifest_path"]).is_file()


# ─── GATE 1 LIVE ACCEPTANCE SUITE (OPT-IN VIA AETHER_RUN_ACCEPTANCE=1) ───────


@pytest.mark.skipif(not ACCEPTANCE_ENABLED, reason="Set AETHER_RUN_ACCEPTANCE=1 for Gate 1 acceptance checks")
def test_gate1_workspace_hygiene_and_m_drive_isolation():
    res = audit_workspace_hygiene(REPO_ROOT)
    assert res["passed"], f"Workspace hygiene failed: {res['errors']}"


@pytest.mark.skipif(not ACCEPTANCE_ENABLED, reason="Set AETHER_RUN_ACCEPTANCE=1 for Gate 1 acceptance checks")
def test_gate1_division1_narrative_outputs_audit():
    env_paths = os.environ.get("AETHER_DIV1_TEST_OUTPUTS", "").strip()
    candidates: List[Path] = []
    if env_paths:
        for raw in env_paths.replace(";", ",").split(","):
            p = Path(raw.strip())
            if p.is_file():
                candidates.append(p)
            elif p.is_dir():
                candidates.extend(sorted(p.rglob("*.mp4")))
    else:
        renders_dir = resolve_data_dir(REPO_ROOT) / "narrative_renders"
        if renders_dir.is_dir():
            for job_dir in sorted(renders_dir.iterdir()):
                master = job_dir / "master_narrative_short_1080p30.mp4"
                if master.is_file():
                    candidates.append(master)

    assert candidates, "No Division 1 narrative MP4 outputs found to audit"

    styles_seen = set()
    for mp4 in candidates:
        res = audit_video_file(
            mp4,
            min_duration=55.0,
            max_duration=65.0,
            min_fps=24.0,
            expected_width=1080,
            expected_height=1920,
            max_av_delta_ms=50.0,
            require_non_silent_audio=True,
        )
        assert res["passed"], f"Division 1 audit failed for {mp4}: {res['errors']}"

        meta_file = mp4.parent / "metadata.json"
        if meta_file.is_file():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            style = meta.get("style") or meta.get("genre")
            if style:
                styles_seen.add(str(style).strip().lower())

    if os.environ.get("AETHER_REQUIRE_TWO_STYLES", "1") == "1":
        assert len(styles_seen) >= 2 or len(candidates) >= 2, (
            f"Expected >= 2 distinct styles/runs for Division 1 acceptance, saw styles={styles_seen}, files={len(candidates)}"
        )


@pytest.mark.skipif(not ACCEPTANCE_ENABLED, reason="Set AETHER_RUN_ACCEPTANCE=1 for Gate 1 acceptance checks")
def test_gate1_division2_test_video_and_outputs_audit():
    out_root = resolve_data_dir(REPO_ROOT) / "output_shorts"
    assert out_root.is_dir(), f"Missing {out_root}"

    # Find directories produced from test_video.mp4 and any explicit representative dirs
    target_dirs: List[Path] = []
    env_dirs = os.environ.get("AETHER_DIV2_TEST_DIRS", "").strip()
    if env_dirs:
        for raw in env_dirs.replace(";", ",").split(","):
            p = Path(raw.strip())
            if p.is_dir():
                target_dirs.append(p)

    test_video_dirs: List[Path] = []
    for entry in sorted(out_root.iterdir()):
        if not entry.is_dir() or entry.name.endswith("_backup"):
            continue
        meta_file = entry / "metadata.json"
        if meta_file.is_file():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                src = str(meta.get("source_path", ""))
                if os.path.basename(src) == "test_video.mp4":
                    test_video_dirs.append(entry)
            except Exception:
                pass

    assert test_video_dirs, f"No Division 2 output directory found for test_video.mp4 under {out_root}"
    for d in test_video_dirs:
        if d not in target_dirs:
            target_dirs.append(d)

    for d in target_dirs:
        res = audit_division2_output_dir(d, min_shorts=4, min_duration=48.0, max_duration=62.0)
        assert res["passed"], f"Division 2 audit failed for {d}: {res['errors']}"

    hygiene = audit_workspace_hygiene(REPO_ROOT)
    assert hygiene["passed"], f"Post-audit hygiene check failed: {hygiene['errors']}"


@pytest.mark.skipif(not ACCEPTANCE_ENABLED, reason="Set AETHER_RUN_ACCEPTANCE=1 for Gate 1 acceptance checks")
def test_gate1_backend_http_and_range_streaming():
    import httpx

    base_url = os.environ.get("AETHER_BASE_URL", "http://127.0.0.1:8888").rstrip("/")
    with httpx.Client(base_url=base_url, timeout=15.0) as client:
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert "Project Aether" in r_root.text

        r_status = client.get("/api/status")
        assert r_status.status_code == 200
        status_json = r_status.json()
        for key in ("status", "current_stage", "gpu"):
            assert key in status_json

        r_videos = client.get("/api/videos")
        assert r_videos.status_code == 200
        assert "videos" in r_videos.json()

        r_gen_status = client.get("/api/generative/status")
        assert r_gen_status.status_code == 200
        assert "status" in r_gen_status.json()

        r_gen_videos = client.get("/api/generative/videos")
        assert r_gen_videos.status_code == 200
        gen_videos = r_gen_videos.json().get("videos", [])

        r_shorts = client.get("/api/shorts")
        assert r_shorts.status_code == 200
        shorts = r_shorts.json().get("shorts", [])

        # Verify HTTP 206 Partial Content Range streaming on available Division 2 short
        if shorts:
            video_url = shorts[0]["video_url"]
            r_range = client.get(video_url, headers={"Range": "bytes=0-1023"})
            assert r_range.status_code == 206, f"Expected 206 for {video_url}, got {r_range.status_code}"
            assert len(r_range.content) == 1024

        # Verify HTTP 206 Partial Content Range streaming on available Division 1 narrative video
        if gen_videos:
            n_url = gen_videos[0]["video_url"]
            r_n_range = client.get(n_url, headers={"Range": "bytes=0-1023"})
            assert r_n_range.status_code == 206, f"Expected 206 for {n_url}, got {r_n_range.status_code}"
            assert len(r_n_range.content) == 1024
