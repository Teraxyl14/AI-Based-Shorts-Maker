"""
wsl2_gpu/script_director.py
Stage 1: Arbitrary-Style 1-Minute Narrative Script & Shot Director (Division 1).

Structures any user topic and ANY arbitrary visual/narrative style into a closed-form
1-minute (~58-62s) multi-shot vertical (9:16) storyboard:
- Default 10 shots x 97 raw frames @ 16fps (trim 4 tail frames -> 5.8125s/shot -> 58.125s)
- Dynamically balances frame budgets when `num_shots` or `target_duration_sec` is overridden
- Expands ANY free-text `style` string into rich visual style prefixes, camera/lighting cues,
  and style-consistent negative prompts (no 3-preset restriction)
- Uses local `VLLM_BRAIN_URL` (Qwen3-VL-8B-Instruct-FP8) when online, or dynamic
  topic+style-grounded narrative arc planning when offline (zero unrelated boilerplate)
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from wsl2_gpu.wan_engine import compute_closed_form_shot_plan

logger = logging.getLogger("ScriptDirector")


class NarrativeGenre(str, Enum):
    PHOTOREAL_CINEMATIC = "PHOTOREAL_CINEMATIC"
    STUDIO_GHIBLI_ANIME = "STUDIO_GHIBLI_ANIME"
    PIXAR_3D_CARTOON = "PIXAR_3D_CARTOON"
    COMIC_NOIR = "COMIC_NOIR"
    RETRO_CYBERPUNK = "RETRO_CYBERPUNK"
    CUSTOM_STYLE = "CUSTOM_STYLE"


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
    target_duration_sec: float = 5.8125
    frame_count: int = 97
    trim_tail_frames: int = 4
    fps: int = 16
    seed: int = 42001
    sub_window_frames: List[int] = field(default_factory=list)


@dataclass
class StoryScript:
    story_title: str
    genre: NarrativeGenre
    narrative_mode: NarrativeMode
    character_sheet_prompt: str
    negative_prompt: str
    shots: List[ShotBeat] = field(default_factory=list)
    style: Optional[str] = None
    target_duration_sec: float = 60.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["genre"] = self.genre.value if isinstance(self.genre, Enum) else str(self.genre)
        d["narrative_mode"] = self.narrative_mode.value if isinstance(self.narrative_mode, Enum) else str(self.narrative_mode)
        return d


GENRE_PROMPT_MODIFIERS: Dict[NarrativeGenre, Dict[str, str]] = {
    NarrativeGenre.PHOTOREAL_CINEMATIC: {
        "style_prefix": "Cinematic 35mm film shot, photorealistic, ARRI Alexa LF, natural volumetric lighting, shallow depth of field, subtle film grain",
        "style_suffix": "rich physical textures, natural skin detail, dynamic cinematic color grade, cohesive 9:16 vertical framing",
        "negative": "cartoon, 3d render, anime, cgi, plastic, oversaturated, blurry, bad anatomy, duplicate, deformed, watermark, subtitles, text",
    },
    NarrativeGenre.STUDIO_GHIBLI_ANIME: {
        "style_prefix": "Hand-drawn Japanese anime aesthetic, painterly watercolor backgrounds, warm atmospheric light, expressive cel-shaded line art",
        "style_suffix": "lush foliage and sky detail, emotive character animation, delicate brush texture, cohesive 9:16 vertical composition",
        "negative": "photorealistic, 3d cgi render, photographic skin, harsh noisy grain, watermark, subtitles, text, deformed anatomy",
    },
    NarrativeGenre.PIXAR_3D_CARTOON: {
        "style_prefix": "Stylized 3D animated feature aesthetic, subsurface scattering, expressive appealing character design, warm volumetric studio lighting",
        "style_suffix": "tactile fabric and surface shaders, soft specular rim light, Pixar-grade animation polish, cohesive 9:16 vertical composition",
        "negative": "photorealistic, 2d flat sketch, uncanny valley, harsh compression artifacts, watermark, subtitles, text",
    },
    NarrativeGenre.COMIC_NOIR: {
        "style_prefix": "Graphic novel noir aesthetic, high-contrast chiaroscuro ink work, dramatic shadows, atmospheric fog, selective accent hue",
        "style_suffix": "crisp ink crosshatching, bold silhouette framing, moody cinematic noir grit, cohesive 9:16 vertical composition",
        "negative": "bright pastel, cheerful flat cartoon, soft washed out lighting, blurry, watermark, subtitles, text",
    },
    NarrativeGenre.RETRO_CYBERPUNK: {
        "style_prefix": "Retro 1980s neon cyberpunk aesthetic, rain-slicked reflections, volumetric mist, anamorphic highlights, tactile analog sci-fi",
        "style_suffix": "teal and amber contrast grade, intricate environmental storytelling, atmospheric depth, cohesive 9:16 vertical composition",
        "negative": "flat daylight, rustic medieval, low contrast, washed out, blurry, watermark, subtitles, text",
    },
    NarrativeGenre.CUSTOM_STYLE: {
        "style_prefix": "Masterfully directed vertical 9:16 visual storytelling, cohesive lighting and color harmony, crisp detail",
        "style_suffix": "consistent subject identity, smooth cinematic motion, clean composition, zero artifacts",
        "negative": "blurry, deformed, flickering, low quality, compression artifacts, watermark, subtitles, overlaid text",
    },
}


def build_dynamic_style_profile(
    style: Optional[str],
    genre: NarrativeGenre = NarrativeGenre.PHOTOREAL_CINEMATIC,
) -> Dict[str, str]:
    """
    Dynamically expands ANY arbitrary free-text `style` description into rich visual
    prefixes, lighting/material cues, voice persona hint, and style-consistent negative prompts.
    """
    base = GENRE_PROMPT_MODIFIERS.get(genre, GENRE_PROMPT_MODIFIERS[NarrativeGenre.CUSTOM_STYLE])
    clean_style = (style or "").strip()
    if not clean_style:
        return {
            **base,
            "style_label": genre.value.replace("_", " ").title(),
            "voice_persona": genre.value.lower(),
        }

    low = clean_style.lower()
    # Dynamic medium & lighting enrichment driven by style descriptors
    enrichment_tokens: List[str] = []
    anti_tokens: List[str] = ["blurry", "deformed", "flickering", "watermark", "subtitles", "overlaid text", "low quality"]

    if any(k in low for k in ("watercolor", "gouache", "storybook", "pastel", "ink", "sketch", "painting", "oil", "impressionist")):
        enrichment_tokens.append("tactile pigment granulation, expressive brushwork, visible paper grain, luminous layered washes")
        anti_tokens.extend(["photorealistic 3d render", "plastic cgi", "harsh digital sharpening"])
    elif any(k in low for k in ("clay", "stop-motion", "stop motion", "plasticine", "felt", "miniature", "diorama")):
        enrichment_tokens.append("miniature tilt-shift depth of field, handcrafted surface fingerprints, soft practical studio key light")
        anti_tokens.extend(["2d flat drawing", "smooth glossy cgi", "motion blur smear"])
    elif any(k in low for k in ("voxel", "pixel", "isometric", "8-bit", "16-bit", "low-poly", "low poly")):
        enrichment_tokens.append("crisp geometric edges, clean volumetric block lighting, miniature architectural clarity")
        anti_tokens.extend(["photorealistic skin", "muddy organic blur", "messy noise"])
    elif any(k in low for k in ("16mm", "grindhouse", "vhs", "analog", "vintage", "70s", "80s", "90s", "retro", "film", "documentary")):
        enrichment_tokens.append("organic celluloid halation, natural optical lens vignette, authentic vintage color emulsion, handheld immediacy")
        anti_tokens.extend(["sterile modern cgi", "plastic airbrushed skin", "over-smoothed digital look"])
    elif any(k in low for k in ("noir", "monochrome", "black and white", "chiaroscuro", "gothic")):
        enrichment_tokens.append("dramatic hard-key shadows, sculptural rim lighting, deep tonal contrast, atmospheric haze")
        anti_tokens.extend(["bright neon pastel", "flat even lighting"])
    elif any(k in low for k in ("anime", "manga", "cel", "ghibli", "shinkai", "cyberpunk")):
        enrichment_tokens.append("expressive line weight, luminous atmospheric bloom, layered cel shading, rich environmental depth")
        anti_tokens.extend(["photorealistic photograph", "uncanny 3d skin"])
    elif any(k in low for k in ("3d", "pixar", "cgi", "unreal", "octane")):
        enrichment_tokens.append("physically based subsurface scattering, global illumination bounce, tactile micro-textures")
        anti_tokens.extend(["flat 2d sketch", "grainy camcorder"])
    else:
        enrichment_tokens.append("cohesive art direction, deliberate lighting contrast, tactile surface detail, cinematic framing")

    prefix = f"{clean_style} visual aesthetic, {enrichment_tokens[0]}, vertical 9:16 portrait composition"
    suffix = f"faithful {clean_style} texture and palette consistency throughout every frame, smooth natural motion"
    neg = ", ".join(dict.fromkeys(anti_tokens))

    return {
        "style_prefix": prefix,
        "style_suffix": suffix,
        "negative": neg,
        "style_label": clean_style,
        "voice_persona": clean_style,
    }


_TOPIC_STOPWORDS = {
    "about", "after", "again", "against", "along", "already", "also", "among", "another",
    "around", "because", "before", "behind", "below", "beneath", "beside", "between",
    "beyond", "could", "discovers", "during", "enters", "every", "explores", "finds",
    "follows", "from", "guides", "hers", "herself", "himself", "into", "itself", "journeys",
    "learns", "looks", "meets", "other", "over", "saves", "several", "should", "since",
    "some", "steps", "such", "that", "their", "them", "then", "there", "these", "they",
    "this", "those", "through", "toward", "travels", "uncovers", "under", "until", "wanders",
    "watches", "where", "which", "while", "with", "within", "without", "would",
}


def _lower_leading_article(phrase: str) -> str:
    if phrase and re.match(r"^(A|An|The)\s+", phrase):
        return phrase[0].lower() + phrase[1:]
    return phrase


def _extract_topic_elements(topic: str) -> Dict[str, Any]:
    """
    Extracts clean title, lead subject, pivotal object/entity, setting phrase,
    and key content terms from any user topic without truncating premise entities.
    """
    clean = re.sub(r"\s+", " ", (topic or "An unexpected discovery").strip())
    words = clean.split()
    short_title = " ".join(words[:7]).strip(".,!?")

    # 1. Lead subject (before first main verb / relative clause)
    clause = re.split(
        r"\b(?:that|which|who|where|when|while|as|discovers|finds|uncovers|explores|meets|follows|enters|watches|builds|creates|learns|chases|guides|awakens|opens|unlocks|loses|saves|faces|journeys|travels|wanders|steps|looks|walks|runs|flies|sails)\b|[,;:]",
        clean,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()
    clause_words = [w.strip(".,!?;:\"'") for w in clause.split() if w.strip(".,!?;:\"'")]
    if not clause_words:
        clause_words = [w.strip(".,!?;:\"'") for w in words[:5]]
    lead_subject = _lower_leading_article(" ".join(clause_words[:6])) or "a lone traveler"

    # 2. Pivotal object / entity introduced after main action verb (before relative/prep clause)
    obj_match = re.search(
        r"\b(?:discovers|finds|uncovers|meets|follows|enters|builds|creates|chases|awakens|opens|unlocks|saves|faces|carries|holds|sees)\s+(.+?)(?=\s+\b(?:that|which|who|where|when|while|through|across|into|inside|within|around|toward|along|in|on|at)\b|[,;:.!?]|$)",
        clean,
        flags=re.IGNORECASE,
    )
    premise_object = ""
    if obj_match:
        obj_words = [w.strip(".,!?;:\"'") for w in obj_match.group(1).split() if w.strip(".,!?;:\"'")]
        premise_object = _lower_leading_article(" ".join(obj_words[:6]))

    # 3. Setting phrase after spatial preposition (e.g. "through a misty mountain village")
    setting_match = re.search(
        r"\b(?:through|across|into|inside|within|around|beneath|above|along)\s+((?:a|an|the)\s+[^,;:.!?]+|[^,;:.!?]+)",
        clean,
        flags=re.IGNORECASE,
    )
    setting_phrase = ""
    if setting_match:
        set_words = [w.strip(".,!?;:\"'") for w in setting_match.group(1).split() if w.strip(".,!?;:\"'")]
        # Drop trailing relative clauses if any
        for cut_idx, sw in enumerate(set_words):
            if sw.lower() in ("that", "which", "who", "where", "when", "while"):
                set_words = set_words[:cut_idx]
                break
        setting_phrase = _lower_leading_article(" ".join(set_words[:6]))

    if not premise_object:
        premise_object = lead_subject
    if not setting_phrase:
        setting_phrase = "a quiet changing world"

    # 4. Key content words for entity-preservation verification
    key_terms: List[str] = []
    for raw_w in words:
        w = raw_w.strip(".,!?;:\"'()[]{}").lower()
        if len(w) >= 4 and w not in _TOPIC_STOPWORDS and w not in key_terms:
            key_terms.append(w)

    return {
        "topic": clean,
        "title": short_title.title() if short_title else "Untitled Narrative",
        "subject": clean,
        "short_subject": lead_subject,
        "lead_subject": lead_subject,
        "premise_object": premise_object,
        "setting_phrase": setting_phrase,
        "key_terms": key_terms,
    }


def _trim_dialogue_to_word_budget(dialogue: str, max_words: int = 15) -> str:
    """Keeps per-shot spoken dialogue concise so TTS fits cleanly within `shot.target_duration_sec - 0.30s`."""
    clean = re.sub(r"\s+", " ", (dialogue or "").strip())
    words = clean.split()
    if len(words) <= max_words:
        return clean

    logger.warning(f"Trimming verbose shot dialogue ({len(words)} words > {max_words} word budget).")
    clipped = words[:max_words]
    joined = " ".join(clipped)
    # Prefer ending at a natural sentence or clause boundary if at least half the budget remains
    min_keep = max(5, max_words // 2)
    for sep in (". ", "! ", "? "):
        idx = joined.rfind(sep)
        if idx != -1 and len(joined[: idx + 1].split()) >= min_keep:
            return joined[: idx + 1].strip()
    comma_idx = joined.rfind(", ")
    if comma_idx != -1 and len(joined[:comma_idx].split()) >= min_keep:
        return joined[:comma_idx].strip() + "."
    return joined.rstrip(",;:-") + "."


class ScriptDirector:
    """Generates arbitrary-style ~1-minute narrative scripts with closed-form shot pacing."""

    def __init__(self, llm_endpoint: Optional[str] = None):
        raw_url = (
            llm_endpoint
            or os.getenv("VLLM_BRAIN_URL")
            or os.getenv("AETHER_VLLM_URL")
            or "http://vllm-brain:8000/v1/chat/completions"
        ).rstrip("/")
        if not raw_url.endswith("/v1/chat/completions"):
            if raw_url.endswith("/v1"):
                raw_url = f"{raw_url}/chat/completions"
            else:
                raw_url = f"{raw_url}/v1/chat/completions"
        self.llm_endpoint = raw_url

    def generate_story_script(
        self,
        topic: str,
        genre: NarrativeGenre = NarrativeGenre.PHOTOREAL_CINEMATIC,
        narrative_mode: NarrativeMode = NarrativeMode.SINGLE_CONTINUOUS_STORY,
        num_shots: Optional[int] = None,
        style: Optional[str] = None,
        target_duration_sec: float = 60.0,
        fps: int = 16,
        trim_tail_frames: int = 4,
    ) -> StoryScript:
        """
        Generates a complete multi-shot story script adhering to ANY free-text `style`
        and closed-form `target_duration_sec` (default 60s -> 10 shots x 97f @ 16fps, trim 4 -> 58.125s).
        """
        if isinstance(genre, str):
            genre = getattr(NarrativeGenre, genre.upper(), NarrativeGenre.CUSTOM_STYLE)
        if isinstance(narrative_mode, str):
            narrative_mode = getattr(NarrativeMode, narrative_mode.upper(), NarrativeMode.SINGLE_CONTINUOUS_STORY)

        shot_plan = compute_closed_form_shot_plan(
            target_duration_sec=float(target_duration_sec),
            num_shots=num_shots,
            fps=fps,
            trim_tail_frames=trim_tail_frames,
        )
        style_info = build_dynamic_style_profile(style, genre)

        llm_script = self._try_llm_generation(
            topic=topic,
            genre=genre,
            narrative_mode=narrative_mode,
            shot_plan=shot_plan,
            style_info=style_info,
            style=style,
            target_duration_sec=float(target_duration_sec),
        )
        if llm_script:
            return llm_script

        return self._generate_topic_grounded_script(
            topic=topic,
            genre=genre,
            narrative_mode=narrative_mode,
            shot_plan=shot_plan,
            style_info=style_info,
            style=style,
            target_duration_sec=float(target_duration_sec),
        )

    def _resolve_vllm_bases(self) -> List[str]:
        """Derives candidate vLLM base URLs (configured endpoint first, localhost fallback if needed)."""
        base = self.llm_endpoint
        if base.endswith("/v1/chat/completions"):
            base = base[: -len("/v1/chat/completions")]
        elif base.endswith("/v1"):
            base = base[: -len("/v1")]
        base = base.rstrip("/")
        bases = [base]
        if "vllm-brain" in base and os.getenv("AETHER_VLLM_NO_LOCALHOST_FALLBACK", "0") != "1":
            bases.append("http://127.0.0.1:8000")
        return bases

    def _ensure_vllm_awake(self, base_url: str, wake_timeout: float = 90.0) -> bool:
        """
        Checks `GET {base}/is_sleeping`; if sleeping (`--enable-sleep-mode`), calls
        `POST {base}/wake_up` and polls `/is_sleeping` until ready.
        """
        wake_timeout = max(60.0, float(os.getenv("AETHER_VLLM_WAKE_TIMEOUT", str(wake_timeout))))
        try:
            with urllib.request.urlopen(f"{base_url}/is_sleeping", timeout=5) as resp:
                info = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            logger.debug(f"vLLM sleep probe failed at {base_url}: {exc}")
            return False

        if not info.get("is_sleeping", False):
            return True

        logger.info(f"Waking sleeping vllm-brain at {base_url} (timeout={wake_timeout:.0f}s)...")
        try:
            wake_req = urllib.request.Request(f"{base_url}/wake_up", data=b"", method="POST")
            with urllib.request.urlopen(wake_req, timeout=wake_timeout) as wresp:
                if wresp.status >= 400:
                    return False
        except Exception as exc:
            logger.warning(f"vllm-brain /wake_up failed at {base_url}: {exc}")
            return False

        deadline = time.time() + wake_timeout
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"{base_url}/is_sleeping", timeout=5) as resp:
                    status_data = json.loads(resp.read().decode("utf-8"))
                    if not status_data.get("is_sleeping", False):
                        logger.info(f"vllm-brain awake and ready at {base_url}.")
                        return True
            except Exception:
                pass
            time.sleep(0.5)

        logger.warning(f"vllm-brain did not finish waking within {wake_timeout:.0f}s at {base_url}.")
        return False

    def _resolve_model_name(self, base_url: str) -> str:
        """Reads served model id from `/v1/models` if available, else defaults to Qwen3-VL-8B-Instruct-FP8."""
        try:
            with urllib.request.urlopen(f"{base_url}/v1/models", timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = data.get("data") or []
                if models and models[0].get("id"):
                    return str(models[0]["id"])
        except Exception:
            pass
        return "Qwen/Qwen3-VL-8B-Instruct-FP8"

    def _call_vllm_json(
        self,
        chat_url: str,
        model_id: str,
        prompt_instruction: str,
        max_tokens: int = 1500,
        temperature: float = 0.65,
    ) -> Dict[str, Any]:
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt_instruction}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            chat_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        llm_timeout = float(os.getenv("AETHER_VLLM_SCRIPT_TIMEOUT", "420"))
        with urllib.request.urlopen(req, timeout=llm_timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        if "```json" in content:
            content = content.split("```json", 1)[1].split("```", 1)[0]
        elif "```" in content:
            content = content.split("```", 1)[1].split("```", 1)[0]
        return json.loads(content.strip())

    def _try_llm_generation(
        self,
        topic: str,
        genre: NarrativeGenre,
        narrative_mode: NarrativeMode,
        shot_plan: List[Dict[str, Any]],
        style_info: Dict[str, str],
        style: Optional[str],
        target_duration_sec: float,
    ) -> Optional[StoryScript]:
        """Queries local vLLM / Qwen3-VL endpoint (waking if sleeping) with strict JSON schema & word-count guard."""
        try:
            n_shots = len(shot_plan)
            total_planned = sum(s["post_trim_duration_sec"] for s in shot_plan)
            avg_shot_s = total_planned / max(1, n_shots)
            target_words_per_shot = max(12, min(16, int(round((avg_shot_s - 0.30) * 2.55))))
            min_w_shot = max(11, target_words_per_shot - 1)
            max_w_shot = min(16, target_words_per_shot + 2)
            target_total_min = max(40, int(round(total_planned * 2.05)))  # ~120 for 58.1s
            if n_shots == 10 and total_planned >= 55.0:
                target_total_min = max(120, target_total_min)

            active_base: Optional[str] = None
            for cand_base in self._resolve_vllm_bases():
                if self._ensure_vllm_awake(cand_base, wake_timeout=90.0):
                    active_base = cand_base
                    break
            if active_base is None:
                return None

            model_id = self._resolve_model_name(active_base)
            chat_url = f"{active_base}/v1/chat/completions"
            meta = _extract_topic_elements(topic)
            key_terms: List[str] = list(meta.get("key_terms") or [])

            prompt_instruction = (
                f"Write a {n_shots}-shot vertical 9:16 narrative script (~{total_planned:.0f}s total).\n"
                f"Topic: {topic}\n"
                f"Visual Style: {style_info['style_label']}\n"
                f"Narrative Mode: {narrative_mode.value}\n"
                f"Requirements:\n"
                f"1. Output EXACTLY {n_shots} shots in chronological narrative arc (hook -> journey -> climax -> resolution).\n"
                f"2. Each shot's spoken narration (`dlg`) MUST be {min_w_shot}-{max_w_shot} natural spoken words "
                f"(aim for {n_shots * min_w_shot}-{n_shots * max_w_shot} words total so there is no dead air).\n"
                f"3. Explicitly name and sustain the core subject ({meta['lead_subject']}), "
                f"pivotal element ({meta['premise_object']}), and setting ({meta['setting_phrase']}) in the narration; "
                f"never use vague pronouns like 'it' before introducing the entity, and keep a consistent narrative voice.\n"
                f"4. `cam` = 2-4 words of camera direction; `vis` = 6-10 words of concrete visual action in the requested style.\n"
                f'Output ONLY raw compact JSON: {{"t":"short title","s":[["cam","vis","dlg"],...]}}'
            )

            parsed = self._call_vllm_json(chat_url, model_id, prompt_instruction, max_tokens=800, temperature=0.65)
            raw_shots = parsed.get("shots") or parsed.get("s") or []
            if len(raw_shots) < n_shots:
                logger.info(f"LLM returned {len(raw_shots)}/{n_shots} shots; retrying with explicit length reminder.")
                raw_shots = []

            def _parse_shots(raw_list: List[Any]) -> List[Tuple[str, str, str]]:
                out_list: List[Tuple[str, str, str]] = []
                for idx, plan_item in enumerate(shot_plan):
                    s = raw_list[idx] if idx < len(raw_list) else None
                    if isinstance(s, (list, tuple)) and len(s) >= 3:
                        cam = str(s[0]).strip()
                        act = str(s[1]).strip()
                        raw_dlg = str(s[2]).strip()
                    elif isinstance(s, dict):
                        cam = str(s.get("camera_direction") or s.get("cam") or "Smooth vertical tracking shot").strip()
                        act = str(s.get("action_prompt") or s.get("vis") or topic).strip()
                        raw_dlg = str(s.get("dialogue") or s.get("dlg") or "").strip()
                    else:
                        cam, act, raw_dlg = "Smooth vertical tracking shot", topic, ""
                    max_words = max(9, min(17, int(round((plan_item["post_trim_duration_sec"] - 0.25) * 2.8))))
                    dlg = _trim_dialogue_to_word_budget(raw_dlg, max_words=max_words) if raw_dlg else ""
                    out_list.append((cam, act, dlg))
                return out_list

            def _passes_guard(parsed_tuples: List[Tuple[str, str, str]]) -> Tuple[bool, str]:
                if len(parsed_tuples) < n_shots or any(not t[2] for t in parsed_tuples):
                    return False, "missing shots or empty dialogue"
                word_counts = [len(t[2].split()) for t in parsed_tuples]
                total_w = sum(word_counts)
                avg_w = total_w / max(1, len(word_counts))
                if total_w < target_total_min or avg_w < 11.0:
                    return False, f"under-length narration ({total_w} words, avg {avg_w:.1f}/shot < {target_total_min})"
                if key_terms:
                    joined_dlg = " ".join(t[2].lower() for t in parsed_tuples)
                    matched = [k for k in key_terms if k in joined_dlg]
                    min_req = max(1, min(3, (len(key_terms) + 1) // 2))
                    if len(matched) < min_req:
                        missing_terms = [k for k in key_terms if k not in joined_dlg]
                        return False, f"missing topic entities in dialogue: {missing_terms[:5]}"
                return True, ""

            shot_tuples = _parse_shots(raw_shots) if len(raw_shots) >= n_shots else []
            ok, reason = _passes_guard(shot_tuples)
            if not ok:
                logger.info(f"LLM script guard triggered ({reason}); running corrective pass...")
                repair_prompt = (
                    f"{prompt_instruction}\n\n"
                    f"CRITICAL CORRECTION: Your previous draft failed ({reason}). "
                    f"Every single one of the {n_shots} shots MUST have {min_w_shot}-{max_w_shot} spoken words in `dlg` "
                    f"(total >= {target_total_min} words) and MUST explicitly mention {meta['lead_subject']}, "
                    f"{meta['premise_object']}, and {meta['setting_phrase']}."
                )
                if shot_tuples:
                    repair_prompt += f"\nPrevious draft to expand and fix: {json.dumps(parsed)}"
                parsed2 = self._call_vllm_json(chat_url, model_id, repair_prompt, max_tokens=850, temperature=0.55)
                raw_shots2 = parsed2.get("shots") or parsed2.get("s") or []
                if len(raw_shots2) >= n_shots:
                    cand_tuples = _parse_shots(raw_shots2)
                    ok2, reason2 = _passes_guard(cand_tuples)
                    if ok2 or sum(len(t[2].split()) for t in cand_tuples) > sum(len(t[2].split()) for t in shot_tuples):
                        parsed = parsed2
                        shot_tuples = cand_tuples
                        ok, reason = ok2, reason2

            if len(shot_tuples) < n_shots:
                return None

            # If only a few individual shots remain slightly under-length while topic is coherent,
            # expand those short shots smoothly with grounded clauses (never falling below target_total_min).
            fallback_script = self._generate_topic_grounded_script(
                topic=topic,
                genre=genre,
                narrative_mode=narrative_mode,
                shot_plan=shot_plan,
                style_info=style_info,
                style=style,
                target_duration_sec=target_duration_sec,
            )
            if not ok:
                logger.info(f"LLM script still short after repair ({reason}); supplementing with grounded beats.")
                total_w = sum(len(t[2].split()) for t in shot_tuples)
                if total_w < int(target_total_min * 0.7):
                    return fallback_script
                for i in range(n_shots):
                    cam, act, dlg = shot_tuples[i]
                    if len(dlg.split()) < 11:
                        shot_tuples[i] = (cam, act, fallback_script.shots[i].dialogue)
                ok_after, _ = _passes_guard(shot_tuples)
                if not ok_after:
                    return fallback_script

            shots: List[ShotBeat] = []
            for idx, plan_item in enumerate(shot_plan):
                cam, act, dlg = shot_tuples[idx]
                full_action = f"{style_info['style_prefix']} — {cam}: {act} — {style_info['style_suffix']}"
                shots.append(
                    ShotBeat(
                        shot_id=idx + 1,
                        camera_direction=cam,
                        action_prompt=full_action,
                        dialogue=dlg,
                        voice_persona=style_info["voice_persona"],
                        target_duration_sec=plan_item["post_trim_duration_sec"],
                        frame_count=plan_item["raw_frames"],
                        trim_tail_frames=plan_item["trim_tail_frames"],
                        fps=plan_item["native_fps"],
                        seed=42000 + (idx + 1) * 17,
                        sub_window_frames=list(plan_item.get("sub_window_frames") or [plan_item["raw_frames"]]),
                    )
                )

            story_title = str(parsed.get("story_title") or parsed.get("t") or meta["title"])[:80]
            char_sheet = str(parsed.get("character_sheet_prompt") or topic)
            return StoryScript(
                story_title=story_title,
                genre=genre,
                narrative_mode=narrative_mode,
                character_sheet_prompt=f"{style_info['style_prefix']} — {char_sheet} — {style_info['style_suffix']}",
                negative_prompt=style_info["negative"],
                shots=shots,
                style=style_info["style_label"] if style else None,
                target_duration_sec=target_duration_sec,
            )
        except Exception as e:
            logger.info(f"Local LLM script director offline or skipped ({e}); using topic-grounded arc planner.")
            return None

    def _generate_topic_grounded_script(
        self,
        topic: str,
        genre: NarrativeGenre,
        narrative_mode: NarrativeMode,
        shot_plan: List[Dict[str, Any]],
        style_info: Dict[str, str],
        style: Optional[str],
        target_duration_sec: float,
    ) -> StoryScript:
        """
        Deterministic topic-and-style-grounded 10/12-shot narrative planner when vLLM is offline.
        Preserves lead subject, pivotal object, and setting across 13-16 word narration beats
        (~130-160 words total across 10 shots, zero dead air).
        """
        meta = _extract_topic_elements(topic)
        subj = meta["subject"]
        lead_subj = meta["lead_subject"]
        pivotal_obj = meta["premise_object"]
        setting = meta["setting_phrase"]
        style_lbl = style_info["style_label"]

        # 12 structured narrative beats (13-16 words/shot so 10 shots = ~135-155 spoken words)
        arc_templates_continuous = [
            (
                "Slow vertical push-in establishing shot",
                f"Atmospheric opening scene introducing {lead_subj} inside {setting}, delicate light catching key textures",
                f"Before dusk, {lead_subj} works quietly alone inside {setting}.",
            ),
            (
                "Eye-level medium tracking shot",
                f"{lead_subj} pausing in stillness while subtle golden light gathers near {setting}",
                "At first every evening feels ordinary, yet a soft shimmer stirs beyond the doorway.",
            ),
            (
                "Intimate close-up detail shot",
                f"Close focus revealing {pivotal_obj} resting beside {lead_subj} with luminous detail",
                f"Then {lead_subj} discovers {pivotal_obj}, trembling softly with warm, unexpected light.",
            ),
            (
                "Dynamic lateral dolly movement",
                f"{pivotal_obj} rising gently to guide {lead_subj} out into {setting}",
                f"Lifting into the cool evening breeze, {pivotal_obj} invites {lead_subj} to follow closely.",
            ),
            (
                "Low-angle upward reveal",
                f"Dramatic perspective showing {pivotal_obj} illuminating winding paths through {setting}",
                f"Every winding lane across {setting} awakens under its gentle, steady golden glow.",
            ),
            (
                "Handheld follow shot with depth",
                f"{lead_subj} walking steadily behind {pivotal_obj} across stone steps in {setting}",
                f"Footsteps echo softly over damp stone as {pivotal_obj} weaves through drifting silver mist.",
            ),
            (
                "Over-the-shoulder tension frame",
                f"{lead_subj} hesitating at a shadowy turn before trusting {pivotal_obj} forward",
                "Where shadows deepen along the ridge, quiet courage keeps each steady step moving forward.",
            ),
            (
                "Macro slow-motion focal beat",
                f"Radiant close-up of {pivotal_obj} flaring brightly and warming the air around {lead_subj}",
                f"In one breathless moment, {pivotal_obj} blooms with warmth and parts the heavy fog.",
            ),
            (
                "Sweeping arc around centerpiece",
                f"Full visual climax revealing {lead_subj} and {pivotal_obj} uniting {setting} in warm light",
                f"Across {setting}, sleeping windows flicker awake as shared light answers from every home.",
            ),
            (
                "Balanced medium portrait resolution",
                f"Calm aftermath with {lead_subj} smiling beside {pivotal_obj} inside glowing {setting}",
                f"Standing in {setting}, {lead_subj} feels the long lonely night end.",
            ),
            (
                "Slow pull-back wide shot",
                f"Wider framing revealing {setting} aglow under twilight sky with {pivotal_obj} drifting above",
                f"From above, every quiet turn through {setting} leads toward newfound warmth.",
            ),
            (
                "Lingering final horizon frame",
                f"Poetic closing vista of {pivotal_obj} soaring gently over {setting} into soft dusk",
                f"Above {setting}, {pivotal_obj} leaves a warm, lasting glow across dusk.",
            ),
        ]

        arc_templates_anthology = [
            (
                "Punchy eye-level opening hook",
                f"Striking hero tableau of {subj} framed cleanly for vertical portrait",
                f"Look closely as {lead_subj} encounters {pivotal_obj} inside {setting} tonight.",
            ),
            (
                "Crisp macro close-up",
                f"Fine physical detail and texture of {pivotal_obj} highlighted by directional key light",
                f"Every delicate surface of {pivotal_obj} catches warm light with remarkable handcrafted precision.",
            ),
            (
                "Smooth overhead reveal",
                f"Top-down compositional geometry of {setting} showing spatial rhythm and depth",
                f"From high above {setting}, winding paths and glowing details form one harmonious pattern.",
            ),
            (
                "Tracking side profile",
                f"Kinetic movement of {lead_subj} following {pivotal_obj} through {setting}",
                f"As {lead_subj} moves forward, light and motion weave together across every passing frame.",
            ),
            (
                "Wide environmental contrast shot",
                f"Expansive vertical view placing {lead_subj} and {pivotal_obj} inside {setting}",
                f"Stepping back reveals how deeply {setting} amplifies every subtle shadow and color.",
            ),
            (
                "Low-angle dramatic perspective",
                f"Heroic upward composition of {pivotal_obj} rising over {setting}",
                "Shift the camera angle slightly lower, and even a quiet moment turns monumental.",
            ),
            (
                "Soft rack-focus transition",
                f"Foreground textures parting to spotlight {pivotal_obj} and {lead_subj}",
                f"Softly blurred foreground layers part to draw your eye directly toward {pivotal_obj}.",
            ),
            (
                "Dynamic golden-hour or accent-lit frame",
                f"Warm rim lighting sculpting the silhouette of {lead_subj} in {setting}",
                "Rich warm rim light transforms one fleeting second into a vivid, lasting memory.",
            ),
            (
                "Intimate character or subject beat",
                f"Expressive close portrait of {lead_subj} illuminated by {pivotal_obj}",
                f"In that close expression of {lead_subj} lives the quiet emotion anchoring every scene.",
            ),
            (
                "Clean pull-back finale",
                f"Resolved closing composition of {setting} holding steady visual harmony",
                f"Layer by layer, {setting} glows alive in calm balance before the final fade.",
            ),
            (
                "Atmospheric aftermath frame",
                f"Calm closing texture of {pivotal_obj} glowing gently above {setting}",
                "Sometimes one minute of visual storytelling is enough to see beauty completely anew.",
            ),
            (
                "Final signature still-motion frame",
                f"Iconic closing vista of {subj}",
                f"Carry that quiet spark from {setting} forward long after the final frame fades.",
            ),
        ]

        templates = arc_templates_continuous if narrative_mode == NarrativeMode.SINGLE_CONTINUOUS_STORY else arc_templates_anthology
        n_shots = len(shot_plan)
        shots: List[ShotBeat] = []

        for idx, plan_item in enumerate(shot_plan):
            t_idx = min(len(templates) - 1, int(round(idx * (len(templates) - 1) / max(1, n_shots - 1)))) if n_shots > 1 else 0
            cam, act, raw_dlg = templates[t_idx]
            max_words = max(10, min(17, int(round((plan_item["post_trim_duration_sec"] - 0.25) * 2.8))))
            dlg = _trim_dialogue_to_word_budget(raw_dlg, max_words=max_words)
            full_action = f"{style_info['style_prefix']} — {cam}: {act} — {style_info['style_suffix']}"
            shots.append(
                ShotBeat(
                    shot_id=idx + 1,
                    camera_direction=cam,
                    action_prompt=full_action,
                    dialogue=dlg,
                    voice_persona=style_info["voice_persona"],
                    target_duration_sec=plan_item["post_trim_duration_sec"],
                    frame_count=plan_item["raw_frames"],
                    trim_tail_frames=plan_item["trim_tail_frames"],
                    fps=plan_item["native_fps"],
                    seed=42000 + (idx + 1) * 17,
                    sub_window_frames=list(plan_item.get("sub_window_frames") or [plan_item["raw_frames"]]),
                )
            )

        char_sheet = (
            f"{style_info['style_prefix']} — Central subject and environment design for {subj}, "
            f"consistent visual identity in {style_lbl} — {style_info['style_suffix']}"
        )

        return StoryScript(
            story_title=meta["title"][:64],
            genre=genre,
            narrative_mode=narrative_mode,
            character_sheet_prompt=char_sheet,
            negative_prompt=style_info["negative"],
            shots=shots,
            style=style_lbl if style else None,
            target_duration_sec=target_duration_sec,
        )
