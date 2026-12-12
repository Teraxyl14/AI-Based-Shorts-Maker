"""
Non-GPU regression tests authored by Gate 2 Empirical Challenger Shard 1.
Covers HTTP/API security & validation contracts, Division 2 multi-segment &
trajectory geometry boundaries, Division 1 duration/style/tokenizer/VAE math,
and M: drive isolation hygiene.
"""

import http.client
import json
import os
import sys
import threading
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import wsl2_gpu.web_server as ws
from shared.paths import (
    PUBLICATION_HISTORY_PATH,
    _is_within_allowed_roots,
    configure_m_drive_isolation,
)
from shared.schemas import ShortCandidate as SchemaShortCandidate
from wsl2_gpu import extraction_memory as em
from wsl2_gpu.editorial_engine import EditorialEngine, detect_sponsor_segments
from wsl2_gpu.gpu_compositor import calculate_dynamic_topic_crop_2d
from wsl2_gpu.orchestrator import Orchestrator
from wsl2_gpu.render_spoke import render_smart_portrait_pan
from wsl2_gpu.script_director import NarrativeGenre, ScriptDirector
from wsl2_gpu.trajectory_solver import solve_trajectory
from wsl2_gpu.wan_engine import (
    UMT5TokenizerAdapter,
    WanCausal3DVAE,
    compute_closed_form_shot_plan,
)


@pytest.fixture()
def isolated_http_server(tmp_path, monkeypatch):
    """Spins up an isolated AetherHTTPServer on an ephemeral port using tmp_path for DATA_DIR."""
    data_dir = tmp_path / "data"
    narr_dir = data_dir / "narrative_renders"
    out_dir = data_dir / "output_shorts"
    in_dir = data_dir / "input_videos"
    tmp_dir = data_dir / "_tmp"
    for d in (narr_dir, out_dir, in_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Create a sample MP4-like file for Range tests and a sensitive JSON file in DATA_DIR
    sample_hash_dir = out_dir / "testhash123"
    sample_hash_dir.mkdir(parents=True, exist_ok=True)
    sample_mp4 = sample_hash_dir / "short_1.mp4"
    sample_mp4.write_bytes(bytes(range(256)) * 32)  # 8192 bytes

    (data_dir / "pipeline_status.json").write_text('{"secret_internal": true}', encoding="utf-8")

    monkeypatch.setattr(ws, "DATA_DIR", str(data_dir))
    monkeypatch.setattr(ws, "NARRATIVE_RENDERS_DIR", str(narr_dir))
    monkeypatch.setattr(ws, "OUTPUT_SHORTS_DIR", str(out_dir))
    monkeypatch.setattr(ws, "INPUT_VIDEOS_DIR", str(in_dir))
    monkeypatch.setattr(ws, "TMP_DIR", str(tmp_dir))
    monkeypatch.setattr(ws, "GENERATIVE_STATUS_PATH", str(data_dir / "generative_status.json"))
    monkeypatch.setattr(ws, "PIPELINE_STATUS_PATH", str(data_dir / "pipeline_status.json"))
    monkeypatch.setattr(ws, "STUDIO_CONFIG_PATH", str(data_dir / "studio_config.json"))
    monkeypatch.setattr(ws, "DAEMON_CONFIG_PATH", str(data_dir / "daemon_config.json"))

    saved_live = json.loads(json.dumps(ws.LIVE_STATE))
    server = ws.AetherHTTPServer(("127.0.0.1", 0), ws.AetherDashboardHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", port, in_dir
    finally:
        server.shutdown()
        server.server_close()
        ws.LIVE_STATE.clear()
        ws.LIVE_STATE.update(saved_live)


# ─── 1. HTTP / API Security & Validation Regressions ─────────────────────────


def test_http_path_traversal_blocked(isolated_http_server):
    base, port, _ = isolated_http_server
    c = httpx.Client(trust_env=False, timeout=5)

    assert c.get(f"{base}/api/shorts/stream?path=../../.env").status_code in (403, 404)
    assert c.get(f"{base}/api/media/narrative/..%2F../.env").status_code in (400, 403, 404)
    assert c.get(f"{base}/api/media/%2e%2e/%2e%2e/.env").status_code in (403, 404)

    # Raw unnormalized traversal check
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", "/api/media/../..")
    resp = conn.getresponse()
    resp.read()
    conn.close()
    assert resp.status == 403


def test_http_shorts_stream_rejects_non_media_data_json(isolated_http_server):
    """Regression: /api/shorts/stream?path=pipeline_status.json must NOT serve internal JSON ledgers."""
    base, _, _ = isolated_http_server
    c = httpx.Client(trust_env=False, timeout=5)
    r = c.get(f"{base}/api/shorts/stream?path=pipeline_status.json")
    assert r.status_code in (403, 404), f"Exposed internal DATA_DIR JSON via /api/shorts/stream: {r.status_code}"


def test_http_range_header_handling(isolated_http_server):
    base, _, _ = isolated_http_server
    c = httpx.Client(trust_env=False, timeout=5)
    url = f"{base}/api/media/testhash123/short_1.mp4"

    r_valid = c.get(url, headers={"Range": "bytes=0-1023"})
    assert r_valid.status_code == 206
    assert r_valid.headers.get("content-range") == "bytes 0-1023/8192"
    assert len(r_valid.content) == 1024

    r_oob = c.get(url, headers={"Range": "bytes=999999999-"})
    assert r_oob.status_code == 416

    r_suffix = c.get(url, headers={"Range": "bytes=-1"})
    assert r_suffix.status_code == 206
    assert r_suffix.headers.get("content-range") == "bytes 8191-8191/8192"

    r_bad = c.get(url, headers={"Range": "bytes=invalid"})
    assert r_bad.status_code == 200
    assert len(r_bad.content) == 8192


def test_http_generative_story_validation(isolated_http_server):
    base, _, _ = isolated_http_server
    c = httpx.Client(trust_env=False, timeout=5)

    for bad_payload in (
        {"topic": ""},
        {"topic": "   "},
        {"topic": "x", "target_duration_sec": 0},
        {"topic": "x", "target_duration_sec": 9999},
    ):
        r = c.post(f"{base}/api/generative/story", json=bad_payload)
        assert r.status_code == 400

    # Malformed JSON must return 400 Bad Request, not 500
    r_mal = c.post(
        f"{base}/api/generative/story",
        content=b"{not valid json",
        headers={"Content-Type": "application/json"},
    )
    assert r_mal.status_code == 400, f"Malformed JSON returned {r_mal.status_code}"


def test_http_ingest_validation_and_no_env_pollution(isolated_http_server, monkeypatch):
    """Regression: POST /api/ingest must reject invalid framing_mode/types with 400 and not mutate os.environ on failure."""
    base, _, in_dir = isolated_http_server
    c = httpx.Client(trust_env=False, timeout=5)
    monkeypatch.setenv("AETHER_FRAMING_MODE", "AUTO")
    monkeypatch.setenv("AETHER_TARGET_SHORTS", "4")

    # Nonexistent video with bad framing_mode must not overwrite os.environ
    r_missing = c.post(f"{base}/api/ingest", json={
        "video_name": "nonexistent_999.mp4",
        "framing_mode": "BOGUS_INVALID_MODE",
        "target_shorts_count": -5,
    })
    assert r_missing.status_code in (400, 404)
    assert os.environ.get("AETHER_FRAMING_MODE") == "AUTO"
    assert os.environ.get("AETHER_TARGET_SHORTS") == "4"

    # Non-integer target_shorts_count must return 400, not 500
    r_bad_int = c.post(f"{base}/api/ingest", json={
        "video_name": "nonexistent_999.mp4",
        "target_shorts_count": "abc",
    })
    assert r_bad_int.status_code == 400

    # Bad framing_mode on an existing video must be rejected with 400
    dummy_vid = in_dir / "existing_dummy.mp4"
    dummy_vid.write_bytes(b"\x00" * 64)
    with patch.object(ws, "_is_container_running", return_value=False), \
         patch.object(ws, "probe_video", return_value={"duration": 120.0, "width": 1920, "height": 1080}), \
         patch("wsl2_gpu.web_server.subprocess.Popen") as mock_popen:
        mock_popen.return_value.poll.return_value = None
        r_bad_mode = c.post(f"{base}/api/ingest", json={
            "video_name": "existing_dummy.mp4",
            "framing_mode": "BOGUS_INVALID_MODE",
        })
        assert r_bad_mode.status_code == 400, f"Accepted invalid framing_mode: {r_bad_mode.status_code}"


# ─── 2. Division 2 Multi-Segment, Geometry & Compositor Boundaries ───────────


def _build_sponsor_words(duration: float = 332.43):
    words = []
    t = 5.0
    i = 0
    while t < duration - 1.0:
        if 199.5 <= t <= 204.0:
            for tok in "This video is sponsored by NordVPN click the link in description".split():
                words.append({"word": tok, "start": round(t, 2), "end": round(t + 0.35, 2), "confidence": 0.99})
                t += 0.45
        elif 204.0 < t < 262.0:
            words.append({"word": "feature", "start": round(t, 2), "end": round(t + 0.3, 2), "confidence": 0.99})
            t += 1.0
        elif 262.0 <= t < 265.3:
            t = 265.3
        else:
            words.append({"word": f"topic{i}.", "start": round(t, 2), "end": round(t + 0.35, 2), "confidence": 0.99})
            t += 0.7
        i += 1
    return words


def test_div2_multisegment_fallback_332s_sponsor_gap():
    words = _build_sponsor_words(332.43)
    sp = detect_sponsor_segments(words)
    assert len(sp) == 1

    eng = EditorialEngine(min_duration=50.0, max_duration=60.0, target_shorts=4)
    cands = eng.select_fallback_shorts(words, shots=[], video_duration=332.43, existing=[], needed=4)
    assert len(cands) == 4
    for c in cands:
        intervals = c.segments if c.segments else [(c.start_time_seconds, c.end_time_seconds)]
        for a, b in intervals:
            for sps, spe, _ in sp:
                assert not (a < spe and b > sps)


def test_div2_orchestrator_ultrashort_135s_schema_compliance(monkeypatch):
    monkeypatch.setenv("AETHER_MIN_SHORT_DURATION", "50.0")
    monkeypatch.setenv("AETHER_MAX_SHORT_DURATION", "60.0")
    orch = Orchestrator.__new__(Orchestrator)
    words = _build_sponsor_words(135.0)
    res = orch._generate_fallback_shorts(135.0, existing=[], needed=4, source_path=None, transcript_words=words)
    assert len(res) >= 1
    # Any emitted candidate that claims to conform to ShortCandidate should validate cleanly or intentionally omit invalid slots
    for item in res:
        if item["start_time_seconds"] < 60.0:
            with pytest.raises(Exception):
                SchemaShortCandidate(
                    start_time_seconds=item["start_time_seconds"],
                    duration_seconds=item["duration_seconds"],
                    segments=item.get("segments"),
                )


def test_div2_extraction_memory_multisegment(tmp_path, monkeypatch):
    monkeypatch.setattr(em, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(em, "EXTRACTION_LEDGER_FILE", str(tmp_path / "extracted_ranges.json"))
    vid_p = tmp_path / "sample.mp4"
    vid_p.write_bytes(b"test_video_bytes")
    em.record_extracted_batch(
        str(vid_p),
        332.43,
        [{"start_time_seconds": 163.0, "end_time_seconds": 332.0, "duration_seconds": 51.9, "segments": [[163.0, 197.9], [315.0, 332.0]]}],
    )
    excl = em.get_excluded_intervals(str(vid_p), buffer_seconds=0.0)
    assert (163.0, 197.9) in excl
    assert (315.0, 332.0) in excl
    assert not any(a <= 200.0 and b >= 260.0 for a, b in excl)


@pytest.mark.parametrize("sw,sh", [(640.0, 320.0), (1920.0, 1080.0), (3832.0, 1600.0), (1080.0, 1920.0)])
def test_div2_solve_trajectory_geometries(sw, sh):
    events = [
        {"timestamp": 0.5, "frame_idx": 15, "track_id": 1, "label": "face", "bbox": (0.2, 0.4, 0.1, 0.2), "confidence": 0.95},
        {"timestamp": 2.0, "frame_idx": 60, "track_id": 1, "label": "face", "bbox": (0.8, 0.35, 0.1, 0.2), "confidence": 0.95},
    ]
    traj = solve_trajectory(
        spatial_events=events, scene_changes=[], fps=30.0, total_frames=90,
        src_width=sw, src_height=sh, crop_width=sh * (9.0 / 16.0),
    )
    arr = np.asarray(traj)
    assert arr.shape == (90, 4)
    assert not np.isnan(arr).any() and not np.isinf(arr).any()
    assert float((arr[:, 0] - arr[:, 2] / 2.0).min()) >= -1e-6
    assert float((arr[:, 0] + arr[:, 2] / 2.0).max()) <= 1.0 + 1e-6
    aspect = (arr[:, 2].max() * sw) / (arr[:, 3].max() * sh)
    assert abs(aspect - 9.0 / 16.0) < 1e-3


def test_div2_canvas_graphic_fit_115_boundary_and_zoom_parity():
    # On 1920x1080, crop_w_px=607.5, threshold=698.625
    below = calculate_dynamic_topic_crop_2d(0.5, 0.5, 697.0 / 1920.0, 0.4, src_w=1920.0, src_h=1080.0)
    above = calculate_dynamic_topic_crop_2d(0.5, 0.5, 700.0 / 1920.0, 0.4, src_w=1920.0, src_h=1080.0)
    assert below["needs_canvas_fit"] is False
    assert above["needs_canvas_fit"] is True

    dummy = torch.rand(1, 3, 1080, 1920)
    out = render_smart_portrait_pan(dummy, 0.5, w_crop_norm=0.295, h_crop_norm=0.93, cy_norm=0.45)
    assert tuple(out.shape) == (1, 3, 1920, 1080)


# ─── 3. Division 1 Duration, Style, Tokenizer & VAE Math ─────────────────────


@pytest.mark.parametrize("style", [
    "1920s silent film iris vignette",
    "voxel diorama",
    "bioluminescent deep sea documentary",
])
def test_div1_script_director_arbitrary_styles(style):
    director = ScriptDirector(llm_endpoint="http://127.0.0.1:19999")
    script = director.generate_story_script(
        topic="A clockmaker repairing a fallen star",
        genre=NarrativeGenre.CUSTOM_STYLE,
        style=style,
        target_duration_sec=60.0,
    )
    total_dur = sum(s.target_duration_sec for s in script.shots)
    assert 55.0 <= total_dur <= 65.0
    combined = " ".join(s.action_prompt + " " + s.dialogue for s in script.shots).lower()
    assert style.lower() in combined
    for leaked in ("cyberpunk", "martian", "memory chip"):
        assert leaked not in combined


@pytest.mark.parametrize("num_shots", [8, 10, 12])
def test_div1_shot_plan_55_to_65s(num_shots):
    plan = compute_closed_form_shot_plan(target_duration_sec=60.0, num_shots=num_shots)
    total = sum(p["post_trim_duration_sec"] for p in plan)
    assert len(plan) == num_shots
    assert 55.0 <= total <= 65.0
    assert all((p["raw_frames"] - 1) % 4 == 0 for p in plan)


def test_div1_shot_plan_num_shots_4_duration_compliance():
    """Regression: num_shots=4 with target_duration_sec=60.0 currently yields 31.25s (<55s) due to 129-frame cap."""
    plan = compute_closed_form_shot_plan(target_duration_sec=60.0, num_shots=4)
    total = sum(p["post_trim_duration_sec"] for p in plan)
    assert 55.0 <= total <= 65.0, f"num_shots=4 with target=60s produced {total}s instead of 55-65s"


def test_div1_umt5_tokenizer_and_vae_tiling_cpu():
    tok = UMT5TokenizerAdapter(max_length=512)
    for text in ("", "   ", "clockwork owl " * 100, "日本語 ✦ مرحبا 🦉"):
        ids, mask = tok.encode(text)
        assert tuple(ids.shape) == (1, 512)
        assert tuple(mask.shape) == (1, 512)
        assert 0 <= int(ids.min()) and int(ids.max()) < 256384

    vae = WanCausal3DVAE(dtype=torch.float32).eval()
    with torch.no_grad():
        dec = vae.decode(torch.randn(1, 16, 2, 16, 16), tile_x=64, tile_y=64)
        assert tuple(dec.shape) == (1, 3, 5, 128, 128)
        assert not torch.isnan(dec).any()


# ─── 4. M: Isolation & Hygiene ───────────────────────────────────────────────


def test_m_drive_isolation_and_clean_publication_history(monkeypatch):
    for key in ("HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME", "PIP_CACHE_DIR", "TMPDIR", "TEMP", "TMP"):
        monkeypatch.setenv(key, r"C:\Users\marut\AppData\Local\Temp\poison")

    applied = configure_m_drive_isolation(force=False)
    for key, val in applied.items():
        assert os.path.splitdrive(val)[0].upper() != "C:", f"{key} pointed to C:"
        assert _is_within_allowed_roots(val), f"{key} outside allowed roots: {val}"

    with open(PUBLICATION_HISTORY_PATH, "r", encoding="utf-8") as f:
        assert json.load(f) == []
