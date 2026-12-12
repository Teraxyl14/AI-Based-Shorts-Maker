"""
wsl2_gpu/generate_sample_stories.py
End-to-End 1-Minute Arbitrary-Style Narrative Pipeline Runner (1080x1920 @ 30fps).

Executes the Division 1 pipeline:
- Stage 1: Arbitrary-Style 1-Minute Script Structuring (`ScriptDirector`)
- Stage 2: Neural Voiceover (`tts_engine`) & Word Alignment (Faster-Whisper)
- Stage 3: Native PyTorch Wan 2.1 14B synthesis (`wan_engine` via `generative_spoke.run_narrative_job`)
- Stage 4: PTS-Safe Concat (`media_tools`), Kinetic GPU Subtitles (`SubtitleCompositor`), 48 kHz AAC Mux
"""

from __future__ import annotations

import logging
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from shared.paths import OUTPUT_SHORTS_DIR, configure_m_drive_isolation  # noqa: E402
from wsl2_gpu.generative_spoke import run_narrative_job  # noqa: E402
from wsl2_gpu.script_director import NarrativeGenre, NarrativeMode  # noqa: E402

logger = logging.getLogger("SampleStoryGenerator")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

OUTPUT_DIR = Path(OUTPUT_SHORTS_DIR) / "ai_generative_stories"


def generate_kinetic_ass_subtitles(
    dialogue_beats: List[Dict[str, Any]],
    output_ass_path: Path,
    width: int = 1080,
    height: int = 1920,
) -> Path:
    """Generates word-by-word ASS subtitle sidecar (preserved for compatibility; live burn uses SubtitleCompositor)."""
    output_ass_path = Path(output_ass_path)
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
    events: List[str] = []

    def _sec_to_ass(t: float) -> str:
        hrs = int(t // 3600)
        mins = int((t % 3600) // 60)
        secs = t % 60
        return f"{hrs:d}:{mins:02d}:{secs:05.2f}"

    cursor = 0.0
    for beat in dialogue_beats:
        shot_dur = float(beat["duration_sec"])
        words_data = beat.get("words", [])
        if not words_data:
            raw_words = str(beat.get("dialogue", "")).strip().split()
            if raw_words:
                dpw = shot_dur / float(len(raw_words))
                words_data = [{"word": w, "start": i * dpw, "end": (i + 1) * dpw} for i, w in enumerate(raw_words)]
        for i in range(0, len(words_data), 3):
            chunk = words_data[i : i + 3]
            for active_idx, target_w in enumerate(chunk):
                w_start = cursor + float(target_w["start"])
                w_end = max(w_start + 0.15, cursor + float(target_w["end"]))
                parts = []
                for j, w_item in enumerate(chunk):
                    if j == active_idx:
                        parts.append(r"{\fscx118\fscy118\c&H00D7FF&}" + str(w_item["word"]) + r"{\r}")
                    else:
                        parts.append(r"{\c&HFFFFFF&}" + str(w_item["word"]))
                events.append(
                    f"Dialogue: 0,{_sec_to_ass(w_start)},{_sec_to_ass(w_end)},KineticDefault,,0,0,0,,{' '.join(parts)}"
                )
        cursor += shot_dur

    output_ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return output_ass_path


def render_ai_story(
    video_num: int,
    topic: str,
    genre: NarrativeGenre = NarrativeGenre.CUSTOM_STYLE,
    narrative_mode: NarrativeMode = NarrativeMode.SINGLE_CONTINUOUS_STORY,
    output_filename: str = "story_1080p30.mp4",
    num_shots: Optional[int] = 10,
    style: Optional[str] = None,
    target_duration_sec: float = 60.0,
    dry_run: Optional[bool] = None,
) -> Path:
    """Renders a complete ~60s 1080x1920 @ 30fps arbitrary-style narrative short via `run_narrative_job`."""
    configure_m_drive_isolation()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    res = run_narrative_job(
        {
            "topic": topic,
            "genre": genre.value if isinstance(genre, NarrativeGenre) else str(genre),
            "style": style,
            "narrative_mode": narrative_mode.value if isinstance(narrative_mode, NarrativeMode) else str(narrative_mode),
            "num_shots": num_shots,
            "target_duration_sec": target_duration_sec,
        },
        dry_run=dry_run,
    )
    src_mp4 = Path(res["master_video_path"])
    final_output_path = OUTPUT_DIR / output_filename
    if src_mp4.exists():
        shutil.copy2(src_mp4, final_output_path)
    logger.info(f"✅ RENDERED FINAL 1-MIN SHORT ({video_num}): {final_output_path}")
    return final_output_path


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate Division 1 1-minute sample narrative shorts")
    parser.add_argument("--dry-run", action="store_true", help="Explicit dry-run synthesis without GPU")
    args = parser.parse_args()
    dry = True if args.dry_run else False

    v1 = render_ai_story(
        video_num=1,
        topic="A lone clockmaker discovers a brass pocket watch that rewinds autumn leaves",
        genre=NarrativeGenre.CUSTOM_STYLE,
        style="watercolor storybook",
        narrative_mode=NarrativeMode.SINGLE_CONTINUOUS_STORY,
        output_filename="video_1_watercolor_clockmaker.mp4",
        num_shots=10,
        target_duration_sec=60.0,
        dry_run=dry,
    )
    v2 = render_ai_story(
        video_num=2,
        topic="A desert astronomer uncovers a buried observatory broadcasting radio chords",
        genre=NarrativeGenre.PHOTOREAL_CINEMATIC,
        style="1970s grindhouse 16mm",
        narrative_mode=NarrativeMode.SINGLE_CONTINUOUS_STORY,
        output_filename="video_2_16mm_observatory.mp4",
        num_shots=10,
        target_duration_sec=60.0,
        dry_run=dry,
    )
    print(f"Generated:\n1. {v1.resolve()}\n2. {v2.resolve()}")


if __name__ == "__main__":
    main()
