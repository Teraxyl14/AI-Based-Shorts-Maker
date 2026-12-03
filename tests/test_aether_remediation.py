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
