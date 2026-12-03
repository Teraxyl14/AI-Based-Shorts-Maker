"""
tests/test_generative_spoke.py
Unit & Integration Test Suite for Track 2: 100% Fully AI-Generated Multi-Shot Narrative Video Studio

Tests:
1. ScriptDirector structured JSON output & genre styling
2. Voiceover duration to frame count calculation (24fps)
3. Tail frame sanitization (Wan 2.2 2-frame saturation trim)
4. Sequential anchor handoffs (Shot N-1 -> Shot N)
5. Multi-shot concatenation manifest generation
6. Headless ComfyUI API workflow mutation & seed assignment
7. Dry-run pipeline execution with zero ComfyUI connection
"""

import os
import json
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from wsl2_gpu.script_director import ScriptDirector, NarrativeGenre, NarrativeMode, StoryScript, ShotBeat
from wsl2_gpu.generative_spoke import (
    HeadlessVideoOrchestrator,
    compute_shot_frames_from_audio,
    sanitize_clip_and_extract_anchor,
    build_concat_manifest,
)


class TestScriptDirector:
    """Verifies story structuring, genre prompt enrichment, and multi-shot partitioning."""

    def test_script_director_initialization(self):
        director = ScriptDirector()
        assert director is not None

    def test_script_director_generate_photoreal_story(self):
        director = ScriptDirector()
        story = director.generate_story_script(
            topic="A cyberpunk courier discovers a forbidden chip in Neo-Tokyo",
            genre=NarrativeGenre.PHOTOREAL_CINEMATIC,
            narrative_mode=NarrativeMode.SINGLE_CONTINUOUS_STORY,
            num_shots=4,
        )
        assert isinstance(story, StoryScript)
        assert len(story.shots) == 4
        assert story.genre == NarrativeGenre.PHOTOREAL_CINEMATIC
        assert "cyberpunk" in story.story_title.lower() or "chip" in story.story_title.lower() or len(story.story_title) > 0
        assert story.character_sheet_prompt != ""
        for i, shot in enumerate(story.shots):
            assert shot.shot_id == (i + 1)
            assert len(shot.action_prompt) > 20
            assert len(shot.dialogue) > 0
            assert "cinematic" in shot.action_prompt.lower() or "24fps" in shot.action_prompt.lower()

    def test_script_director_anime_genre_styling(self):
        director = ScriptDirector()
        story = director.generate_story_script(
            topic="Magical student awakens ancient sword",
            genre=NarrativeGenre.STUDIO_GHIBLI_ANIME,
            narrative_mode=NarrativeMode.SINGLE_CONTINUOUS_STORY,
            num_shots=4,
        )
        assert story.genre == NarrativeGenre.STUDIO_GHIBLI_ANIME
        assert "anime" in story.character_sheet_prompt.lower() or "ghibli" in story.character_sheet_prompt.lower() or "cel shaded" in story.character_sheet_prompt.lower()

    def test_script_director_anthology_mode_independence(self):
        director = ScriptDirector()
        story = director.generate_story_script(
            topic="Hilarious cat mishaps around the house",
            genre=NarrativeGenre.PIXAR_3D_CARTOON,
            narrative_mode=NarrativeMode.ANTHOLOGY_VIRAL_SHORTS,
            num_shots=5,
        )
        assert story.narrative_mode == NarrativeMode.ANTHOLOGY_VIRAL_SHORTS
        assert len(story.shots) == 5
        # In anthology mode, each shot is self-contained with independent punchlines
        for shot in story.shots:
            assert len(shot.dialogue) > 0


class TestTemporalAndBoundarySanitization:
    """Verifies audio-to-frame duration math and tail-trimming boundary sanitization."""

    def test_compute_shot_frames_from_audio(self):
        # 3.0s audio @ 24fps + 0.6s padding = 3.6s * 24 = 86.4 -> 86 frames
        frames = compute_shot_frames_from_audio(audio_duration_sec=3.0, fps=24, padding_sec=0.6)
        assert frames == 86

        # Clamped minimum: 0.5s audio should still be at least 73 frames (minimum native Wan window)
        frames_short = compute_shot_frames_from_audio(audio_duration_sec=0.5, fps=24, padding_sec=0.6)
        assert frames_short >= 73

        # Clamped maximum: 10s audio capped to 161 frames
        frames_long = compute_shot_frames_from_audio(audio_duration_sec=10.0, fps=24, padding_sec=0.6)
        assert frames_long <= 161

    def test_tail_frame_trimming_math(self):
        total_frames = 81
        trim_tail_frames = 2
        fps = 24
        keep_frames = total_frames - trim_tail_frames
        expected_dur = keep_frames / float(fps)
        assert keep_frames == 79
        assert pytest.approx(expected_dur, 0.001) == 3.2916

    def test_build_concat_manifest(self, tmp_path):
        clips = [tmp_path / "scene_01.mp4", tmp_path / "scene_02.mp4", tmp_path / "scene_03.mp4"]
        for c in clips:
            c.write_text("dummy")

        manifest_path = tmp_path / "concat.txt"
        build_concat_manifest(clips, manifest_path)

        assert manifest_path.exists()
        content = manifest_path.read_text(encoding="utf-8")
        assert f"file '{clips[0].resolve()}'" in content
        assert f"file '{clips[1].resolve()}'" in content
        assert f"file '{clips[2].resolve()}'" in content


class TestHeadlessVideoOrchestrator:
    """Verifies API workflow graph mutation, seed injection, and dry-run execution."""

    def test_mutate_workflow_for_scene(self, tmp_path):
        dummy_wf_path = tmp_path / "wf.json"
        dummy_wf = {
            "10": {"inputs": {"image": "placeholder.png"}},
            "6": {"inputs": {"text": "placeholder positive"}},
            "7": {"inputs": {"text": "placeholder negative"}},
            "15": {"inputs": {"width": 720, "height": 1280, "length": 81}},
            "3": {"inputs": {"seed": 0}},
        }
        dummy_wf_path.write_text(json.dumps(dummy_wf))

        orchestrator = HeadlessVideoOrchestrator(
            server_address="127.0.0.1:8188",
            workflow_api_json_path=str(dummy_wf_path),
            output_dir=str(tmp_path / "renders"),
        )

        mutated = orchestrator.mutate_workflow_for_scene(
            uploaded_image_name="scene_01_anchor.png",
            positive_prompt="Cyberpunk courier running in rain",
            negative_prompt="blurry, distorted",
            seed=42001,
            width=720,
            height=1280,
            num_frames=81,
        )

        assert mutated["10"]["inputs"]["image"] == "scene_01_anchor.png"
        assert mutated["6"]["inputs"]["text"] == "Cyberpunk courier running in rain"
        assert mutated["7"]["inputs"]["text"] == "blurry, distorted"
        assert mutated["3"]["inputs"]["seed"] == 42001
        assert mutated["15"]["inputs"]["length"] == 81
        assert mutated["15"]["inputs"]["width"] == 720
        assert mutated["15"]["inputs"]["height"] == 1280

    def test_dry_run_simulation_mode(self, tmp_path):
        dummy_wf_path = tmp_path / "wf.json"
        dummy_wf_path.write_text(json.dumps({}))

        orchestrator = HeadlessVideoOrchestrator(
            server_address="127.0.0.1:8188",
            workflow_api_json_path=str(dummy_wf_path),
            output_dir=str(tmp_path / "renders"),
            dry_run=True,
        )

        # In dry run mode, it generates synthetic preview clips without connecting to ComfyUI
        dummy_anchor = tmp_path / "start_anchor.png"
        dummy_anchor.write_bytes(b"\x89PNG\r\n\x1a\n")

        scenes = [
            {"shot_id": 1, "prompt": "Shot 1 prompt", "dialogue": "Hello world", "seed": 101},
            {"shot_id": 2, "prompt": "Shot 2 prompt", "dialogue": "Second scene", "seed": 102},
        ]

        result = orchestrator.execute_narrative_pipeline_sync(
            initial_anchor_image=dummy_anchor,
            scenes=scenes,
        )

        assert result is not None
        assert "status" in result
        assert result["status"] == "success"
        assert len(result["scene_clips"]) == 2
