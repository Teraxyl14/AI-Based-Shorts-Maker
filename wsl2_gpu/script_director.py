"""
wsl2_gpu/script_director.py
Stage 1: Narrative Script & Shot Director for 100% Fully AI-Generated Shorts

Structures user topics into 4-to-5 sequential, character-consistent visual beats.
Supports 5 distinct visual genres and dual narrative modes:
- SINGLE_CONTINUOUS_STORY: 1 continuous story divided across 4-5 connected shots
- ANTHOLOGY_VIRAL_SHORTS: 4-5 independent, punchy viral micro-stories
"""

import os
import json
import logging
from enum import Enum
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field, asdict

logger = logging.getLogger("ScriptDirector")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


class NarrativeGenre(str, Enum):
    PHOTOREAL_CINEMATIC = "PHOTOREAL_CINEMATIC"
    STUDIO_GHIBLI_ANIME = "STUDIO_GHIBLI_ANIME"
    PIXAR_3D_CARTOON = "PIXAR_3D_CARTOON"
    COMIC_NOIR = "COMIC_NOIR"
    RETRO_CYBERPUNK = "RETRO_CYBERPUNK"


class NarrativeMode(str, Enum):
    SINGLE_CONTINUOUS_STORY = "SINGLE_CONTINUOUS_STORY"
    ANTHOLOGY_VIRAL_SHORTS = "ANTHOLOGY_VIRAL_SHORTS"


@dataclass
class ShotBeat:
    shot_id: int
    camera_direction: str
    action_prompt: str
    dialogue: str
    voice_persona: str = "narrator"
    target_duration_sec: float = 3.5
    frame_count: int = 81
    fps: int = 24
    seed: int = 42001


@dataclass
class StoryScript:
    story_title: str
    genre: NarrativeGenre
    narrative_mode: NarrativeMode
    character_sheet_prompt: str
    negative_prompt: str
    shots: List[ShotBeat] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["genre"] = self.genre.value
        d["narrative_mode"] = self.narrative_mode.value
        return d


GENRE_PROMPT_MODIFIERS = {
    NarrativeGenre.PHOTOREAL_CINEMATIC: {
        "style_prefix": "Cinematic 35mm film shot, photorealistic 8k, ARRI Alexa LF, natural volumetric lighting, shallow depth of field, subtle film grain, 24fps",
        "style_suffix": "masterpiece, realistic skin pores, photorealistic textures, dynamic range, color graded by Dehancer, 24fps motion blur",
        "negative": "cartoon, 3d render, anime, cgi, plastic, oversaturated, blurry, bad anatomy, duplicate, deformed, watermark, subtitles",
    },
    NarrativeGenre.STUDIO_GHIBLI_ANIME: {
        "style_prefix": "Studio Ghibli style hand-drawn anime aesthetic, Hayao Miyazaki color palette, Makoto Shinkai lighting, vibrant painted background",
        "style_suffix": "crisp cel shaded line art, emotive eyes, detailed lush scenery, watercolor highlights, 24fps classic Japanese animation",
        "negative": "photorealistic, 3d cgi render, photographic, realistic skin, muted colors, live action, noisy, western comic, watermark",
    },
    NarrativeGenre.PIXAR_3D_CARTOON: {
        "style_prefix": "Pixar Disney 3D animation style, modern Renderman CGI, subsurface scattering, expressive stylized character design, warm playful lighting",
        "style_suffix": "tactile cloth textures, soft specular highlights, volumetric dust motes, studio lighting, award-winning animated feature look",
        "negative": "photorealistic, live action, 2d flat anime, harsh shadows, gritty, scary, uncanny valley, watermark",
    },
    NarrativeGenre.COMIC_NOIR: {
        "style_prefix": "Graphic novel comic noir style, Frank Miller Sin City high-contrast chiaroscuro, heavy black ink outlines, atmospheric fog",
        "style_suffix": "monochrome with selective electric red or cyan accents, halftone dot patterns, dramatic low-angle shadows, 24fps cinematic grit",
        "negative": "colorful, cheerful, soft lighting, 3d render, photorealistic, flat, children cartoon, watermark",
    },
    NarrativeGenre.RETRO_CYBERPUNK: {
        "style_prefix": "Neo-Tokyo retro cyberpunk 1980s aesthetic, neon-drenched rain-slicked city streets, holographic advertising reflections, Syd Mead concept art",
        "style_suffix": "anamorphic lens flare, teal and orange cinematic grade, atmospheric steam, chrome reflections, gritty dystopian atmosphere, 24fps",
        "negative": "daylight, sunny, rustic, medieval, cartoon, flat, washed out colors, low contrast, watermark",
    },
}


class ScriptDirector:
    """Generates structured narrative scripts with invariant character anchors and genre aesthetics."""

    def __init__(self, llm_endpoint: Optional[str] = None):
        raw_url = (
            llm_endpoint
            or os.getenv("VLLM_BRAIN_URL")
            or os.getenv("AETHER_VLLM_URL")
            or "http://vllm-brain:8000/v1/chat/completions"
        ).rstrip("/")
        if not raw_url.endswith("/v1/chat/completions"):
            raw_url = f"{raw_url}/v1/chat/completions"
        self.llm_endpoint = raw_url

    def generate_story_script(
        self,
        topic: str,
        genre: NarrativeGenre = NarrativeGenre.PHOTOREAL_CINEMATIC,
        narrative_mode: NarrativeMode = NarrativeMode.SINGLE_CONTINUOUS_STORY,
        num_shots: int = 4,
    ) -> StoryScript:
        """Generates a complete multi-shot story script with character turnaround prompt and shot beats."""
        genre_info = GENRE_PROMPT_MODIFIERS.get(genre, GENRE_PROMPT_MODIFIERS[NarrativeGenre.PHOTOREAL_CINEMATIC])

        # Try generating via local LLM if available; fall back to deterministic template generator
        llm_script = self._try_llm_generation(topic, genre, narrative_mode, num_shots)
        if llm_script:
            return llm_script

        return self._generate_fallback_script(topic, genre, narrative_mode, num_shots, genre_info)

    def _try_llm_generation(
        self,
        topic: str,
        genre: NarrativeGenre,
        narrative_mode: NarrativeMode,
        num_shots: int
    ) -> Optional[StoryScript]:
        """Queries local vLLM / Qwen3-VL endpoint with strict JSON schema for 50-60s narrative shorts."""
        try:
            import urllib.request
            prompt_instruction = (
                f"You are an expert Hollywood film director and visual storyboard artist. "
                f"Create a {num_shots}-shot video script for a 9:16 vertical short that lasts between 50 and 60 seconds total.\n"
                f"Topic: {topic}\n"
                f"Visual Genre: {genre.value}\n"
                f"Narrative Mode: {narrative_mode.value} "
                f"({'1 continuous story across all shots' if narrative_mode == NarrativeMode.SINGLE_CONTINUOUS_STORY else 'Each shot is a standalone viral micro-scene'}).\n"
                f"CRITICAL PACING: Total runtime must be between 50 and 60 seconds. Each shot must have around 25 to 30 words of spoken dialogue (~10-12s of speech per shot).\n"
                f"Respond with pure JSON conforming to this schema:\n"
                f'{{"story_title": "...", "character_sheet_prompt": "...", "shots": [{{"shot_id": 1, "camera_direction": "...", "action_prompt": "...", "dialogue": "..."}}]}}'
            )
            payload = {
                "model": "Qwen/Qwen3-VL-8B-Instruct-FP8",
                "messages": [{"role": "user", "content": prompt_instruction}],
                "temperature": 0.7,
                "max_tokens": 1000
            }
            req = urllib.request.Request(
                self.llm_endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=30) as response:
                data = json.loads(response.read().decode("utf-8"))
                content = data["choices"][0]["message"]["content"]
                # Clean potential markdown wrapping
                if "```json" in content:
                    content = content.split("```json")[1].split("```")[0]
                elif "```" in content:
                    content = content.split("```")[1].split("```")[0]
                parsed = json.loads(content.strip())
                shots = []
                genre_info = GENRE_PROMPT_MODIFIERS.get(genre, GENRE_PROMPT_MODIFIERS[NarrativeGenre.PHOTOREAL_CINEMATIC])
                for idx, s in enumerate(parsed.get("shots", [])[:num_shots]):
                    action = f"{genre_info['style_prefix']} — {s.get('action_prompt', '')} — {genre_info['style_suffix']}"
                    shots.append(ShotBeat(
                        shot_id=idx + 1,
                        camera_direction=s.get("camera_direction", "Cinematic camera movement"),
                        action_prompt=action,
                        dialogue=s.get("dialogue", "No dialogue"),
                        seed=42000 + idx + 1
                    ))
                return StoryScript(
                    story_title=parsed.get("story_title", topic[:40]),
                    genre=genre,
                    narrative_mode=narrative_mode,
                    character_sheet_prompt=f"{genre_info['style_prefix']} — {parsed.get('character_sheet_prompt', topic)} — {genre_info['style_suffix']}",
                    negative_prompt=genre_info["negative"],
                    shots=shots
                )
        except Exception as e:
            logger.info(f"Local LLM script director offline or skipped ({e}); using deterministic storyboard engine.")
            return None

    def _generate_fallback_script(
        self,
        topic: str,
        genre: NarrativeGenre,
        narrative_mode: NarrativeMode,
        num_shots: int,
        genre_info: Dict[str, str],
    ) -> StoryScript:
        """Deterministic, highly cinematic narrative script generator when LLM is offline."""
        title = topic.strip().capitalize()
        char_desc = f"Protagonist character from {topic}, highly detailed facial features, consistent wardrobe and hair, expressive eyes"
        char_sheet = f"{genre_info['style_prefix']} — {char_desc}, neutral backdrop studio turnaround portrait — {genre_info['style_suffix']}"

        shots: List[ShotBeat] = []

        if narrative_mode == NarrativeMode.SINGLE_CONTINUOUS_STORY:
            story_arcs = [
                (
                    "Hook & Setup",
                    "Close-up slow push-in shot",
                    f"Introducing {topic}, protagonist glances toward camera with determination",
                    "It started like any other delivery through the rain-slicked streets. But the moment this encrypted memory chip touched my hands, every terminal in the sector began scanning my bio-signature."
                ),
                (
                    "Escalation & Discovery",
                    "Dynamic tracking handheld shot",
                    f"Protagonist springs into intense action, moving through environmental obstacles related to {topic}",
                    "Every escape corridor was locked down by corporate enforcement. Someone on the inside had deliberately leaked the protocol, setting an ambush for anyone foolish enough to decipher the code."
                ),
                (
                    "Complication & Pursuit",
                    "Fast-paced tracking profile shot",
                    f"Sirens echo as shadows close in around {topic}, headlights piercing the atmospheric haze",
                    "Drones circled overhead, their searchlights cutting through the smog. I had less than twenty seconds to bypass the firewall before the entire network fried my neural implant."
                ),
                (
                    "Climactic Revelation",
                    "Low-angle dramatic dolly shot",
                    f"Protagonist confronts the critical revelation of {topic}, intense visual effects and lighting shift",
                    "When the decryption finally completed, the data wasn't corporate secrets at all. It was a digital ghost—the archived consciousness of the city's architect, crying out for help."
                ),
                (
                    "Payoff & Cliffhanger",
                    "Slow cinematic pull-back crane shot",
                    f"The aftermath of {topic}, protagonist walking toward horizon with resolved expression",
                    "Now that I know the truth, there is no turning back. They think they can erase what happened here, but the data is already flowing through the underground."
                ),
            ]
        else:
            story_arcs = [
                (
                    "Viral Hook 1",
                    "Intimate eye-level close-up",
                    f"The wildest untold secret about {topic}",
                    "Did you know that deep beneath the red Martian dunes, scientists recently detected an electromagnetic frequency that NASA has refused to declassify for over thirty years? Watch closely."
                ),
                (
                    "Viral Discovery 2",
                    "Fast dynamic whip-pan",
                    f"An unexpected perspective on {topic} with sudden action",
                    "When the automated rover was running its routine soil sample drills, its seismic sensor caught an acoustic resonance that sounded almost like a metallic heartbeat responding directly to the drill."
                ),
                (
                    "Viral Escalation 3",
                    "Macro high-detail slow motion",
                    f"The critical visual detail of {topic} revealed",
                    "As the dust settled across the solar panels, an ancient crystalline structure emerged from the bedrock, pulsing with an iridescent turquoise energy that defies every known law of physics."
                ),
                (
                    "Viral Turning Point 4",
                    "Dramatic side tracking profile",
                    f"The final shocking outcome of {topic}",
                    "The rover's telemetry went completely dark for twelve minutes. When the signal finally re-established, the coordinates of the entire crater had mysteriously shifted by three hundred meters."
                ),
                (
                    "Viral Call-To-Action 5",
                    "Panoramic sweeping cinematic",
                    f"Epic cinematic conclusion of {topic}",
                    "Do you believe this was an ancient technological relic or a natural anomaly? Let me know your theory in the comments, and subscribe for part two tomorrow."
                ),
            ]

        for i in range(min(num_shots, len(story_arcs))):
            _, cam, action, dialogue = story_arcs[i]
            full_action = f"{genre_info['style_prefix']} — {cam}: {action} — {genre_info['style_suffix']}"
            shots.append(ShotBeat(
                shot_id=i + 1,
                camera_direction=cam,
                action_prompt=full_action,
                dialogue=dialogue,
                seed=42000 + (i + 1) * 7,
                frame_count=81,
                target_duration_sec=3.375
            ))

        return StoryScript(
            story_title=title[:50],
            genre=genre,
            narrative_mode=narrative_mode,
            character_sheet_prompt=char_sheet,
            negative_prompt=genre_info["negative"],
            shots=shots
        )
