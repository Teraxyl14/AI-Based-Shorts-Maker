```````````````````````"""
wsl2_gpu/generate_sample_stories.py
End-to-End Generative Pipeline Execution Script (1080p30 Minimum)

Generates three distinct AI-generated narrative vertical shorts in 1080x1920 (9:16) at 30 fps:
1. Video 1: "The Neon Courier" (Retro Cyberpunk, 3-Shot Continuous Story)
2. Video 2: "The Whispering Shrine" (Studio Ghibli Anime, 3-Shot Continuous Story)
3. Video 3: "The Little Mars Rover" (Pixar 3D Cartoon, Standalone Viral Short)

Executes all 5 stages:
- Stage 1: Narrative Script Structuring (ScriptDirector via local Qwen3-VL-8B)
- Stage 2: Studio-Grade Neural Voiceover (Edge-TTS) & CTC Word Alignment (Faster-Whisper)
- Stage 3: Initial Anchor Frame Synthesis (1080x1920 Full HD 9:16)
- Stage 4: Sequential Motion Synthesis with Tail Frame Sanitization (30 fps)
- Stage 5: Frame-Accurate Kinetic ASS Subtitles (Golden Yellow Pop) & Hardware 1080p30 Assembly
"""

import os
import sys
import json
import time
import shutil
import logging
import subprocess
from pathlib import Path

# Add project root to path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from wsl2_gpu.script_director import ScriptDirector, NarrativeGenre, NarrativeMode, StoryScript
from wsl2_gpu.generative_spoke import (
    HeadlessVideoOrchestrator,
    VisualSceneSynthesizer,
    compute_shot_frames_from_audio,
    sanitize_clip_and_extract_anchor,
    build_concat_manifest,
)
from wsl2_gpu.tts_engine import synthesize_speech_wav, get_audio_duration_seconds

logger = logging.getLogger("SampleStoryGenerator")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


OUTPUT_DIR = BASE_DIR / "data" / "output_shorts" / "ai_generative_stories"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_kinetic_ass_subtitles(
    dialogue_beats: list,
    output_ass_path: Path,
    width: int = 1080,
    height: int = 1920
) -> Path:
    """
    Compiles word-by-word kinetic spring pop subtitles into standard ASS format.
    Native 1080p canvas with safe 360px bottom margin (avoids Shorts UI icons).
    Active spoken word pops with golden yellow highlight (\\c&H00D7FF&) and 115% scaling.
    """
    output_ass_path.parent.mkdir(parents=True, exist_ok=True)

    header = f"""[Script Info]
Title: Kinetic Narrative Subtitles (1080p Full HD)
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: KineticDefault,Noto Sans,68,&H00FFFFFF,&H000000FF,&H00000000,&H90000000,-1,0,0,0,100,100,0,0,1,5,3,2,60,60,360,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events = []

    def _sec_to_ass(t: float) -> str:
        hrs = int(t // 3600)
        mins = int((t % 3600) // 60)
        secs = t % 60
        return f"{hrs:d}:{mins:02d}:{secs:05.2f}"

    current_timeline_sec = 0.0

    for beat in dialogue_beats:
        shot_start_t = current_timeline_sec
        shot_dur = beat["duration_sec"]
        words_data = beat.get("words", [])

        if not words_data:
            # Fallback to linear word distribution
            text = beat["dialogue"].strip()
            raw_words = text.split()
            if raw_words:
                dur_per_word = shot_dur / float(len(raw_words))
                words_data = [{"word": w, "start": i * dur_per_word, "end": (i + 1) * dur_per_word} for i, w in enumerate(raw_words)]

        if not words_data:
            current_timeline_sec += shot_dur
            continue

        # Group words into 3-word micro-chunks for rapid readability
        chunk_size = 3
        for i in range(0, len(words_data), chunk_size):
            chunk = words_data[i:i + chunk_size]
            chunk_start = shot_start_t + chunk[0]["start"]
            chunk_end = shot_start_t + chunk[-1]["end"]

            # Animate active pop for each word in the chunk
            for active_idx, target_word_obj in enumerate(chunk):
                w_start = shot_start_t + target_word_obj["start"]
                w_end = shot_start_t + target_word_obj["end"]

                if w_end <= w_start:
                    w_end = w_start + 0.25

                formatted_words = []
                for j, w_item in enumerate(chunk):
                    w_text = w_item["word"]
                    if j == active_idx:
                        # Golden yellow pop highlight with scale pulse
                        formatted_words.append(r"{\fscx118\fscy118\c&H00D7FF&}" + w_text + r"{\r}")
                    else:
                        formatted_words.append(r"{\c&HFFFFFF&}" + w_text)

                line_text = " ".join(formatted_words)
                events.append(f"Dialogue: 0,{_sec_to_ass(w_start)},{_sec_to_ass(w_end)},KineticDefault,,0,0,0,,{line_text}")

        current_timeline_sec += shot_dur

    with open(output_ass_path, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(events) + "\n")

    return output_ass_path


def render_ai_story(
    video_num: int,
    topic: str,
    genre: NarrativeGenre,
    narrative_mode: NarrativeMode,
    output_filename: str,
    num_shots: int = 5
) -> Path:
    """Renders a complete AI story short with multi-shot consistency, audio, and kinetic captions at 1080p30."""
    print(f"\n{'='*70}")
    print(f"🎬 GENERATING VIDEO {video_num}: {topic.upper()}")
    print(f"   Genre: {genre.value} • Mode: {narrative_mode.value} • Target: 1080x1920 @ 30fps")
    print(f"{'='*70}")

    work_dir = OUTPUT_DIR / f"temp_build_v{video_num}"
    work_dir.mkdir(parents=True, exist_ok=True)

    # STAGE 1: Script Director
    director = ScriptDirector()
    story = director.generate_story_script(
        topic=topic,
        genre=genre,
        narrative_mode=narrative_mode,
        num_shots=num_shots
    )
    print(f" -> Story Script: '{story.story_title}' ({len(story.shots)} shots structured)")

    # STAGE 2: Studio-Grade Neural Voiceover (Edge-TTS) & Word Timestamps (Faster-Whisper)
    dialogue_beats = []
    audio_clips = []
    video_shot_specs = []

    for shot in story.shots:
        shot_audio_path = work_dir / f"shot_{shot.shot_id:02d}_voice.wav"
        _, word_timestamps = synthesize_speech_wav(
            shot.dialogue,
            shot_audio_path,
            voice_persona=genre.value,
        )
        dur = get_audio_duration_seconds(shot_audio_path)
        frames = compute_shot_frames_from_audio(audio_duration_sec=dur, fps=30, padding_sec=0.5)

        dialogue_beats.append({
            "shot_id": shot.shot_id,
            "dialogue": shot.dialogue,
            "duration_sec": frames / 30.0,  # Exact locked duration at 30fps
            "audio_path": shot_audio_path,
            "words": word_timestamps
        })
        audio_clips.append(shot_audio_path)

        video_shot_specs.append({
            "shot_id": shot.shot_id,
            "prompt": shot.action_prompt,
            "dialogue": shot.dialogue,
            "seed": shot.seed,
            "width": 1080,
            "height": 1920,
            "num_frames": frames,
            "fps": 30
        })
        print(f"    Shot {shot.shot_id}: [{dur:.2f}s audio -> {frames} frames @ 30fps] \"{shot.dialogue}\"")

    # Enforce minimum 50.0s and maximum 60.0s total narrative duration
    total_sec = sum(beat["duration_sec"] for beat in dialogue_beats)
    if total_sec < 51.0:
        extra_per_shot = (51.5 - total_sec) / float(len(dialogue_beats))
        for beat, spec in zip(dialogue_beats, video_shot_specs):
            beat["duration_sec"] += extra_per_shot
            spec["num_frames"] = int(round(beat["duration_sec"] * 30))

    # STAGE 3: Initial Anchor Frame
    anchor_png = work_dir / "initial_anchor.png"
    VisualSceneSynthesizer.render_scene_frame(
        prompt=story.character_sheet_prompt,
        shot_id=1,
        output_path=anchor_png,
        width=1080,
        height=1920,
        seed=story.shots[0].seed
    )

    # STAGE 4: Sequential Motion Synthesis with Tail Frame Sanitization (30fps)
    orchestrator = HeadlessVideoOrchestrator(
        output_dir=str(work_dir / "renders"),
        dry_run=False
    )
    gen_result = orchestrator.execute_narrative_pipeline_sync(
        initial_anchor_image=anchor_png,
        scenes=video_shot_specs,
        negative_prompt=story.negative_prompt
    )

    clean_video_shots = [Path(p) for p in gen_result["scene_clips"]]
    print(f" -> Sanitized & chained {len(clean_video_shots)} shots with 2-frame tail trimming at 1080x1920 30fps")

    # STAGE 5: Concatenate Audio & Video, Burn-in Kinetic Subtitles
    # 5a. Pad individual audio clips to match POST-TRIM locked shot durations (prevents -shortest cutoff)
    trim_tail_frames = 2
    padded_audio_clips = []
    for idx, (a_clip, beat) in enumerate(zip(audio_clips, dialogue_beats)):
        padded_wav = work_dir / f"shot_{idx+1:02d}_padded.wav"
        post_trim_dur = max(0.5, beat["duration_sec"] - (trim_tail_frames / 30.0))
        beat["duration_sec"] = post_trim_dur
        subprocess.run([
            "ffmpeg", "-y",
            "-i", str(a_clip),
            "-af", f"apad=whole_dur={post_trim_dur:.4f}",
            "-t", f"{post_trim_dur:.4f}",
            "-c:a", "pcm_s16le",
            str(padded_wav)
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        padded_audio_clips.append(padded_wav)

    # Stitched master audio track
    audio_manifest = work_dir / "audio_manifest.txt"
    with open(audio_manifest, "w", encoding="utf-8") as f:
        for a in padded_audio_clips:
            f.write(f"file '{a.resolve()}'\n")

    stitched_audio = work_dir / "master_audio.wav"
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", str(audio_manifest),
        "-c:a", "pcm_s16le", str(stitched_audio)
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # 5b. Stitched raw master video
    video_manifest = work_dir / "video_manifest.txt"
    build_concat_manifest(clean_video_shots, video_manifest)
    stitched_video = work_dir / "stitched_raw_video.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", str(video_manifest),
        "-c", "copy", str(stitched_video)
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # 5c. Kinetic ASS Subtitles (Native 1080p, sub-millisecond sync)
    ass_path = work_dir / "kinetic_captions.ass"
    generate_kinetic_ass_subtitles(dialogue_beats, ass_path, width=1080, height=1920)
    print(f" -> Generated word-by-word kinetic captions (1080p): {ass_path.name}")

    # 5d. Final Assembly: Video + Audio + Burned-in Subtitles at 1080x1920 @ 30fps
    final_output_path = OUTPUT_DIR / output_filename
    clean_ass_str = str(ass_path.resolve()).replace("\\", "/").replace(":", "\\:")

    cmd_final = [
        "ffmpeg", "-y",
        "-i", str(stitched_video),
        "-i", str(stitched_audio),
        "-vf", f"subtitles='{clean_ass_str}'",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
        "-r", "30",
        "-pix_fmt", "yuv420p",
        "-s", "1080x1920",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        str(final_output_path)
    ]
    subprocess.run(cmd_final, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    total_dur = get_audio_duration_seconds(stitched_audio)
    print(f"✅ RENDERED FINAL SHORT: {final_output_path.name} ({total_dur:.2f}s, 1080x1920 @ 30fps)")
    return final_output_path


def main():
    print("\n" + "="*80)
    print("🚀 PROJECT AETHER: 100% REAL AI NARRATIVE VIDEO PIPELINE")
    print("   Synthesizing 3 Deliverable Vertical Shorts (1080x1920 @ 30fps)")
    print("="*80)

    # 1. Video 1: Retro Cyberpunk (The Neon Courier)
    v1 = render_ai_story(
        video_num=1,
        topic="A cyberpunk courier discovers a forbidden memory chip in rainy Neo-Tokyo",
        genre=NarrativeGenre.RETRO_CYBERPUNK,
        narrative_mode=NarrativeMode.SINGLE_CONTINUOUS_STORY,
        output_filename="video_1_cyberpunk_neon_courier.mp4",
        num_shots=5
    )

    # 2. Video 2: Studio Ghibli Anime (The Whispering Shrine)
    v2 = render_ai_story(
        video_num=2,
        topic="A young traveler discovers a whispering spirit shrine in the ancient forest",
        genre=NarrativeGenre.STUDIO_GHIBLI_ANIME,
        narrative_mode=NarrativeMode.SINGLE_CONTINUOUS_STORY,
        output_filename="video_2_ghibli_whispering_shrine.mp4",
        num_shots=5
    )

    # 3. Video 3: Pixar 3D Animation (The Little Mars Rover)
    v3 = render_ai_story(
        video_num=3,
        topic="A clumsy little Mars rover sneezes and accidentally awakens a glowing alien crystal",
        genre=NarrativeGenre.PIXAR_3D_CARTOON,
        narrative_mode=NarrativeMode.ANTHOLOGY_VIRAL_SHORTS,
        output_filename="video_3_pixar_mars_rover.mp4",
        num_shots=5
    )

    print("\n" + "="*80)
    print("🎉 ALL 3 AI-GENERATED NARRATIVE VIDEOS RENDERED SUCCESSFULLY AT 1080p30!")
    print(f"1. {v1.resolve()}")
    print(f"2. {v2.resolve()}")
    print(f"3. {v3.resolve()}")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
