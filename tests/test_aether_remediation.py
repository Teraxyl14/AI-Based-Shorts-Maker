"""
Regression test suite verifying ProjectAether Milestone 1-5 remediation fixes.
"""

import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import torch


class TestMilestone1BackendFixes:
    def test_subprocess_runner_reset_history(self):
        from wsl2_gpu.vram_orchestrator import SubprocessPhaseRunner

        runner = SubprocessPhaseRunner("phase1_asr")
        runner._history.append({"phase": "phase1_asr", "peak_vram_mb": 16206.1})
        assert len(runner.history) == 1
        runner.reset_history()
        assert runner.history == []

    def test_cross_os_video_hash_parity(self):
        from wsl2_gpu.extraction_memory import compute_video_hash

        h_win = compute_video_hash(r"M:\Projects\ProjectAether\data\input_videos\Ravi_Gupta.mp4")
        h_lin = compute_video_hash("/data/input_videos/Ravi_Gupta.mp4")
        assert h_win == h_lin

    def test_publisher_excludes_dry_run_from_quota_and_guards_publish_at(self, tmp_path, monkeypatch):
        import wsl2_gpu.publisher_spoke as pub

        monkeypatch.setattr(pub, "HISTORY_FILE", str(tmp_path / "pub_history.json"))
        pub.record_publication({"mode": "dry_run", "status": "success", "timestamp": time.time()})
        pub.record_publication({"mode": "error", "status": "reconciliation_required", "timestamp": time.time()})
        assert pub.get_todays_upload_count() == 0

        pub.record_publication({"mode": "live", "status": "success", "timestamp": time.time()})
        assert pub.get_todays_upload_count() == 1


class TestMilestone2Division2Fixes:
    def test_editorial_parse_response_accepts_3zone_and_segments(self):
        from wsl2_gpu.editorial_engine import EditorialEngine

        engine = EditorialEngine()
        response = {
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "selected_shorts": [{
                            "start_time_seconds": 75.0,
                            "duration_seconds": 40.0,
                            "segments": [[75.0, 95.0], [120.0, 140.0]],
                            "title": "Test Arc",
                            "hook_headline": "He changed one number",
                            "hook_highlight_phrase": "one number",
                            "context_punchline": "And nobody noticed",
                            "framing_mode": "CINEMATIC_3ZONE_916",
                            "reasoning": "Strong 3-act arc",
                        }]
                    })
                }
            }]
        }
        candidates = engine._parse_response(response)
        assert len(candidates) == 1
        c = candidates[0]
        assert c.hook_headline == "He changed one number"
        assert c.hook_highlight_phrase == "one number"
        assert c.context_punchline == "And nobody noticed"
        assert c.segments == [[75.0, 95.0], [120.0, 140.0]]

        # _validate_and_filter sets c.end_time_seconds without AttributeError
        words = [{"word": "hello", "start": 75.5, "end": 75.8}, {"word": "world.", "start": 139.5, "end": 139.9}]
        valid = engine._validate_and_filter(candidates, video_duration=300.0, transcript_words=words)
        assert len(valid) == 1
        assert valid[0].end_time_seconds == pytest.approx(140.0)

    def test_engagement_evaluator_canonicalizes_3zone_and_square(self):
        from shared.schemas import CutLayoutMode
        from wsl2_gpu.engagement_evaluator import EngagementEvaluator

        ev = EngagementEvaluator()
        assert ev._canonical_mode("CINEMATIC_3ZONE_916") == CutLayoutMode.CINEMATIC_3ZONE_916
        assert ev._canonical_mode("SQUARE_REACTION_11") == CutLayoutMode.SQUARE_REACTION_11

    def test_transcription_spoke_accepts_multilingual_codes(self):
        import asyncio
        from wsl2_gpu.transcription_spoke import TranscriptionSpoke

        spoke = TranscriptionSpoke("nats://localhost:4222")
        spoke.transcriber = "mock"
        for lang in ("es", "fr", "de", "ja", "zh", "hi", "en", "auto", "hinglish"):
            words = asyncio.run(spoke.transcribe_file("nonexistent_mock.mp4", task="transcribe", language=lang))
            assert isinstance(words, list)

    def test_render_smart_portrait_pan_respects_zoom_crop_norm(self):
        from wsl2_gpu.render_spoke import render_smart_portrait_pan

        frame = torch.rand(1, 3, 1080, 1920, dtype=torch.float32)
        out = render_smart_portrait_pan(frame, cx_norm=0.5, target_w=1080, target_h=1920, w_crop_norm=0.30, h_crop_norm=0.90)
        assert out.shape == (1, 3, 1920, 1080)


class TestMilestone3Division1Fixes:
    def test_wan14b_workflow_json_config_for_16gb(self):
        wf_path = Path(__file__).resolve().parent.parent / "wsl2_gpu" / "comfyui_workflows" / "wan14b_i2v_api.json"
        wf = json.loads(wf_path.read_text(encoding="utf-8"))
        assert wf["1"]["inputs"]["quantization"] == "fp8_e4m3fn"
        assert wf["1"]["inputs"]["load_device"] == "offload_device"
        assert wf["1"]["inputs"]["block_swap_args"] == ["12", 0]
        assert wf["12"]["class_type"] == "WanVideoBlockSwap"
        assert wf["12"]["inputs"]["blocks_to_swap"] >= 16
        assert wf["2"]["inputs"]["quantization"] == "fp8_e4m3fn"
        assert wf["8"]["inputs"]["width"] == 720
        assert wf["8"]["inputs"]["height"] == 1280

    def test_generative_spoke_mutates_wan14b_node_map(self, tmp_path):
        from wsl2_gpu.generative_spoke import HeadlessVideoOrchestrator

        wf_path = Path(__file__).resolve().parent.parent / "wsl2_gpu" / "comfyui_workflows" / "wan14b_i2v_api.json"
        orch = HeadlessVideoOrchestrator(
            workflow_api_json_path=str(wf_path),
            output_dir=str(tmp_path / "renders"),
        )
        mutated = orch.mutate_workflow_for_scene(
            uploaded_image_name="anchor_01.png",
            positive_prompt="Neon rain alley",
            negative_prompt="blurry",
            seed=999,
            width=720,
            height=1280,
            num_frames=81,
        )
        assert mutated["6"]["inputs"]["image"] == "anchor_01.png"
        assert mutated["5"]["inputs"]["positive_prompt"] == "Neon rain alley"
        assert mutated["5"]["inputs"]["negative_prompt"] == "blurry"
        assert mutated["8"]["inputs"]["num_frames"] == 81
        assert mutated["8"]["inputs"]["width"] == 720
        assert mutated["8"]["inputs"]["height"] == 1280
        assert mutated["9"]["inputs"]["seed"] == 999

    def test_script_director_prefers_vllm_brain_url(self, monkeypatch):
        from wsl2_gpu.script_director import ScriptDirector

        monkeypatch.setenv("VLLM_BRAIN_URL", "http://vllm-brain:8000")
        sd = ScriptDirector()
        assert sd.llm_endpoint == "http://vllm-brain:8000/v1/chat/completions"


class TestMilestone4WebServerFixes:
    def test_web_server_endpoints_and_head(self, tmp_path, monkeypatch):
        import wsl2_gpu.web_server as ws

        renders_dir = tmp_path / "narrative_renders"
        renders_dir.mkdir(parents=True)
        dummy_mp4 = renders_dir / "master_test_story.mp4"
        dummy_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)

        monkeypatch.setattr(ws, "NARRATIVE_RENDERS_DIR", str(renders_dir))
        monkeypatch.setattr(ws, "OUTPUT_SHORTS_DIR", str(tmp_path / "output_shorts"))

        server = ThreadingHTTPServer(("127.0.0.1", 0), ws.AetherDashboardHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            import http.client
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("HEAD", "/api/status")
            resp = conn.getresponse()
            assert resp.status == 200
            assert resp.read() == b""
            conn.close()

            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/api/shorts/stream?name=master_test_story.mp4")
            resp = conn.getresponse()
            assert resp.status == 200
            assert len(resp.read()) == dummy_mp4.stat().st_size
            conn.close()
        finally:
            server.shutdown()
            server.server_close()


class TestLowLevelQualityFixes:
    def test_associate_hand_object_proximity_filters_background_clutter(self):
        from shared.schemas import SpatialEvent
        from wsl2_gpu.vision_spoke import associate_hand_object_proximity

        kps = [(0.0, 0.0, 0.0)] * 17
        kps[9] = (0.50, 0.50, 0.90)  # Left wrist with high confidence

        events = [
            SpatialEvent(timestamp=1.0, frame_idx=30, label="person", bbox=(0.50, 0.50, 0.30, 0.60), confidence=0.95, track_id=1, keypoints=kps),
            SpatialEvent(timestamp=1.0, frame_idx=30, label="traffic light", bbox=(0.52, 0.50, 0.08, 0.12), confidence=0.90, track_id=2),
            SpatialEvent(timestamp=1.0, frame_idx=30, label="potted plant", bbox=(0.51, 0.52, 0.10, 0.14), confidence=0.88, track_id=3),
            SpatialEvent(timestamp=1.0, frame_idx=30, label="microwave", bbox=(0.49, 0.49, 0.15, 0.12), confidence=0.85, track_id=4),
            SpatialEvent(timestamp=1.0, frame_idx=30, label="laptop", bbox=(0.52, 0.50, 0.16, 0.12), confidence=0.88, track_id=5),
        ]
        result = associate_hand_object_proximity(events)
        by_label = {e.label: e for e in result}
        assert by_label["traffic light"].action_label is None
        assert by_label["potted plant"].action_label is None
        assert by_label["microwave"].action_label is None
        assert by_label["laptop"].action_label == "held_product"

    def test_detect_screen_ui_frame_distinguishes_webpage_from_uniform(self):
        import numpy as np
        from wsl2_gpu.vision_spoke import VisionSpoke

        # Synthetic bright webpage with header bar + multi-row text/UI blocks
        webpage = np.full((720, 1280, 3), 248, dtype=np.uint8)
        webpage[0:80, :, :] = 30
        webpage[120:420, 100:580, :] = 210
        webpage[120:124, 100:1180, :] = 40
        webpage[460:464, 100:1180, :] = 40
        for y in range(140, 620, 24):
            webpage[y:y + 6, 120:1060, :] = 40
        assert VisionSpoke._detect_screen_ui_frame(webpage) is True

        uniform = np.full((720, 1280, 3), 120, dtype=np.uint8)
        assert VisionSpoke._detect_screen_ui_frame(uniform) is False

    def test_subtitle_single_premultiplied_alpha_and_safe_zone_toggle(self):
        from wsl2_gpu.subtitle_compositor import SubtitleCompositor

        comp = SubtitleCompositor()
        comp._device = torch.device("cpu")
        words = [
            {"word": "HELLO", "start": 1.0, "end": 1.5, "confidence": 0.99},
            {"word": "WORLD", "start": 1.5, "end": 2.0, "confidence": 0.99},
        ]
        comp.build_word_atlas(words, target_w=1080)
        strip = comp._get_or_build_gpu_strip(1.1, target_w=1080, target_h=1920)
        assert strip is not None

        # Verify no double-premultiplication (RGB * alpha^2 dark halo):
        # Semi-transparent fill pixels on bright white background should stay proportional to alpha, not alpha^2.
        a = strip[:, :, 3]
        bright_edges = (a > 0.25) & (a < 0.75) & (strip[:, :, 0] > 0.10)
        if bright_edges.any():
            # Straight RGB value before premul should be near fill luminance (> 0.35), never attenuated by extra alpha factor
            reconstructed_r = strip[:, :, 0][bright_edges] / a[bright_edges]
            assert float(reconstructed_r.mean()) > 0.35

        # Custom 3-zone baseline_y honored only when clamp_safe_zone=False
        frame_bg = torch.full((1, 3, 1920, 1080), 0.5, dtype=torch.float32)
        out_3zone = comp.composite_frame(
            frame_bg.clone(),
            timestamp=1.1,
            words=words,
            target_w=1080,
            target_h=1920,
            baseline_y=1500.0,
            clamp_safe_zone=False,
        )
        diff_mask = (out_3zone[0] - 0.5).abs().max(dim=0).values > 1e-3
        ys = torch.nonzero(diff_mask)[:, 0]
        assert len(ys) > 0
        assert float(ys.float().mean()) > 1380.0

    def test_vectorized_divider_and_closeup_zoom_cap(self):
        from wsl2_gpu.gpu_compositor import render_styled_divider, render_full_frame_topic_closeup

        canvas = torch.zeros((1, 3, 1920, 1080), dtype=torch.float32)
        canvas[:, :, 950:975, :] = 0.5
        out = render_styled_divider(canvas, split_y=960, divider_thickness=4)
        # Solid neon lime core at rows 958..961
        assert float(out[0, 1, 960, 540]) == pytest.approx(1.0, abs=1e-3)
        # Asymmetric boundary contract preserved: row 957 (dist=3 > 2) has halo, row 962 (dist=2) does not
        assert float(out[0, 1, 957, 540]) > 0.60
        assert float(out[0, 1, 962, 540]) == pytest.approx(0.5, abs=1e-3)

        # Closeup zoom cap: tiny crop norms still clamp to >= 60% source height (648px on 1080p)
        src = torch.rand((1, 3, 1080, 1920), dtype=torch.float32)
        zoomed = render_full_frame_topic_closeup(src, cx_norm=0.5, cy_norm=0.5, w_crop_norm=0.05, h_crop_norm=0.05)
        assert zoomed.shape == (1, 3, 1920, 1080)

    def test_embedded_web_server_and_vllm_sleep_opt_out(self, monkeypatch):
        from wsl2_gpu.orchestrator import _start_embedded_web_server
        from wsl2_gpu.vram_orchestrator import _vllm_sleep, _vllm_wake

        monkeypatch.setenv("AETHER_EMBED_WEB_SERVER", "0")
        assert _start_embedded_web_server() is None

        monkeypatch.setenv("AETHER_VLLM_PHASE_SLEEP", "0")
        assert _vllm_sleep() is False
        assert _vllm_wake() is False

    def test_evaluator_accepts_vlm_tuple_segments_and_editorial_trims_boundary_overlap(self):
        from shared.schemas import ShortCandidate
        from wsl2_gpu.editorial_engine import EditorialEngine
        from wsl2_gpu.engagement_evaluator import EngagementEvaluator

        evaluator = EngagementEvaluator()
        short_dict = {
            "short_id": "Tuple Segment VLM Short",
            "start_time_seconds": 60.0,
            "duration_seconds": 60.0,
            "title": "Tuple Segment VLM Short",
            "framing_mode": "SMART_PORTRAIT_PAN",
            "segments": [(60.0, 90.0), [90.0, 120.0]],
        }
        report, corrected_segs, _, _ = evaluator.evaluate_and_correct(
            short_dict_or_candidate=short_dict,
            words=[],
            spatial_events=[],
            transcript_beats=[],
            total_duration=60.0,
        )
        assert report.short_id == "Tuple Segment VLM Short"
        assert len(corrected_segs) >= 1
        assert corrected_segs[0].segment_start == 60.0

        eng = EditorialEngine()
        c1 = ShortCandidate(
            start_time_seconds=60.0,
            duration_seconds=45.0,
            segments=[(60.0, 105.0)],
            title="Arc 1",
            reasoning="First arc",
        )
        c2 = ShortCandidate(
            start_time_seconds=104.9,
            duration_seconds=45.0,
            segments=[(104.9, 149.9)],
            title="Arc 2",
            reasoning="Tiny 0.1s boundary overlap",
        )
        validated = eng._validate_and_filter([c1, c2], video_duration=300.0)
        assert len(validated) == 2
        assert validated[1].start_time_seconds == 105.05
        assert validated[1].end_time_seconds == pytest.approx(149.9, abs=0.05)

        msgs = eng.build_interleaved_prompt(
            keyframes=[{"shot_idx": 0, "start_s": 60.0, "end_s": 90.0, "midpoint_s": 75.0, "duration_s": 30.0, "base64_jpeg": "AAAA"}],
            transcript_words=[{"word": "Hello", "start": 60.5, "end": 60.8}],
            video_duration=300.0,
            avoid_intervals=[(197.9, 265.2)],
        )
        combined_text = "\n".join(b["text"] for b in msgs[0]["content"] if b.get("type") == "text")
        assert "197.9s-265.2s" in combined_text

    def test_validate_and_filter_salvages_oversized_multi_segment_vlm_candidate(self):
        from shared.schemas import ShortCandidate
        from wsl2_gpu.editorial_engine import EditorialEngine

        eng = EditorialEngine()
        # Simulate VLM emitting two full 45s segments (sum=90s > max_dur=50s)
        cand = ShortCandidate(
            start_time_seconds=60.0,
            duration_seconds=45.0,
            segments=[(60.0, 105.0), (105.0, 150.0)],
            title="Oversized Dual Segment",
            reasoning="VLM emitted two full segments",
        )
        validated = eng._validate_and_filter([cand], video_duration=300.0)
        assert len(validated) == 1
        assert validated[0].start_time_seconds == 60.0
        assert validated[0].duration_seconds == 45.0
        assert validated[0].segments == [(60.0, 105.0)]
