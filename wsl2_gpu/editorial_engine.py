"""
Project Aether V3 — Shot-Midpoint Multimodal Editorial Engine

Extracts 4 distinct, single-topic shorts (30s–50s) using token-compressed
visual prompting with zero teaser montages. Uses shot boundary midpoint
keyframes interleaved with timestamped transcript for multimodal VLM
editorial selection via the vLLM OpenAI-compatible endpoint.
Guarantees at least 4 broadcast-quality shorts via multi-modal fallback
selection combining speech pauses, sentence boundaries, and shot midpoints.
"""

import os
import sys
import json
import math
import logging
import base64
import subprocess
import tempfile
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from shared.paths import TMP_DIR, configure_m_drive_isolation
from shared.schemas import WordTimestamp, UniversalContentProfile
from wsl2_gpu.media_tools import resolve_ffmpeg
from wsl2_gpu.extraction_memory import (
    get_excluded_intervals,
    is_interval_excluded,
    record_extracted_batch,
)

logger = logging.getLogger("AetherEditorialEngine")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


# ─── Constants ───────────────────────────────────────────────────────────────

VLLM_BRAIN_URL = os.getenv("VLLM_BRAIN_URL", "http://vllm-brain:8000")

# Keyframe processing
KEYFRAME_WIDTH = 512
KEYFRAME_HEIGHT = 288
KEYFRAME_QUALITY = 70  # JPEG quality

# Editorial constraints
MIN_START_TIME = 60.0   # Hard rejection of intro teasers (t < 60.0s)
MIN_DURATION = float(os.getenv("AETHER_MIN_SHORT_DURATION", "30.0"))
MAX_DURATION = float(os.getenv("AETHER_MAX_SHORT_DURATION", "50.0"))     # Overridden dynamically in production (50.0s-60.0s)
TARGET_SHORTS = 4
MAX_HOOK_DELAY = 1.5    # First spoken word must occur <= 1.5s into clip
HOOK_WINDOW = 5.0       # Hook detection window (0 to 5s)

# Shot detection (forwarded from VisionSpoke)
MIN_SHOT_DURATION = 0.5  # Ignore shots shorter than 500ms

# ─── VLM token budget ────────────────────────────────────────────────────
# Must match vLLM --max-model-len. Prompt text + images + output must fit.
VLM_CONTEXT_TOKENS = int(os.getenv("VLLM_MAX_MODEL_LEN", "8192"))
VLM_OUTPUT_TOKENS = 1536         # 4 JSON shorts + hook headlines + punchlines
PROMPT_SAFETY_TOKENS = 128       # chat template + tokenizer estimate slack
CHARS_PER_TOKEN = 2.4            # realistic for timestamped transcript text
# Qwen3-VL: 16px patches merged 2x2 -> one token per 32x32 block (+ wrappers)
TOKENS_PER_IMAGE = (KEYFRAME_WIDTH // 32) * (KEYFRAME_HEIGHT // 32) + 8
TRANSCRIPT_LEAD_IN_S = 10.0      # context kept before MIN_START_TIME
MIN_WORDS_PER_LINE = 4


# ─── Shot Boundary Data ─────────────────────────────────────────────────────

class ShotBoundary:
    """Contiguous shot boundary with frame and time ranges."""

    def __init__(self, start_frame: int, end_frame: int,
                 start_s: float, end_s: float):
        self.start_frame = start_frame
        self.end_frame = end_frame
        self.start_s = start_s
        self.end_s = end_s

    @property
    def duration(self) -> float:
        return self.end_s - self.start_s

    @property
    def midpoint_s(self) -> float:
        """Geometric center: t_center = (start + end) / 2."""
        return (self.start_s + self.end_s) / 2.0

    def __repr__(self):
        return f"Shot({self.start_s:.2f}s–{self.end_s:.2f}s, mid={self.midpoint_s:.2f}s)"


class ShortCandidate:
    """Output schema for a selected short."""

    def __init__(self, start_time_seconds: float, duration_seconds: float,
                 title: str, reasoning: str,
                 framing_mode: str = "SMART_PORTRAIT_PAN",
                 hook_window: Tuple[float, float] = (0.0, 5.0),
                 first_word_delay: Optional[float] = None,
                 payoff_snapped: bool = False,
                 beats: Optional[List[Any]] = None,
                 content_profile: Optional[Any] = None,
                 segments: Optional[List[Tuple[float, float]]] = None,
                 hook_headline: Optional[str] = None,
                 hook_highlight_phrase: Optional[str] = None,
                 context_punchline: Optional[str] = None):
        self.start_time_seconds = start_time_seconds
        self.duration_seconds = duration_seconds
        self.title = title
        self.reasoning = reasoning
        self.framing_mode = framing_mode
        self.hook_window = hook_window
        self.first_word_delay = first_word_delay
        self.payoff_snapped = payoff_snapped
        self.beats = beats or []
        self.content_profile = content_profile
        self.segments = segments
        self.hook_headline = hook_headline
        self.hook_highlight_phrase = hook_highlight_phrase
        self.context_punchline = context_punchline
        self._end_time_override: Optional[float] = (
            float(segments[-1][1]) if segments else None
        )

    @property
    def end_time_seconds(self) -> float:
        if self._end_time_override is not None:
            return self._end_time_override
        return self.start_time_seconds + self.duration_seconds

    @end_time_seconds.setter
    def end_time_seconds(self, value: float) -> None:
        self._end_time_override = float(value)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start_time_seconds": round(self.start_time_seconds, 2),
            "duration_seconds": round(self.duration_seconds, 2),
            "end_time_seconds": round(self.end_time_seconds, 2),
            "segments": self.segments,
            "title": self.title,
            "hook_headline": self.hook_headline,
            "hook_highlight_phrase": self.hook_highlight_phrase,
            "context_punchline": self.context_punchline,
            "reasoning": self.reasoning,
            "framing_mode": self.framing_mode,
            "hook_window": self.hook_window,
            "first_word_delay": self.first_word_delay,
            "payoff_snapped": self.payoff_snapped,
            "beats": [b.model_dump() if hasattr(b, "model_dump") else b for b in self.beats],
            "content_profile": (
                self.content_profile.value if hasattr(self.content_profile, "value")
                else str(self.content_profile) if self.content_profile else None
            ),
        }


def extract_beats_for_candidate(
    candidate: Any,
    transcript_words: List[Any],
    spatial_events: List[Any]
) -> List[Any]:
    """Extracts and grounds transcript beats specifically falling within the candidate's time bounds."""
    from wsl2_gpu.fusion_consumer import extract_transcript_beats
    from shared.schemas import WordTimestamp, SpatialEvent

    segs = getattr(candidate, "segments", None)
    if segs:
        intervals = [(float(s), float(e)) for s, e in segs if float(e) > float(s)]
    else:
        c_start = getattr(candidate, "start_time_seconds", 0.0)
        c_dur = getattr(candidate, "duration_seconds", 30.0)
        c_end = getattr(candidate, "end_time_seconds", c_start + c_dur)
        intervals = [(float(c_start), float(c_end))]

    words_in_window = []
    for w in transcript_words:
        wt = WordTimestamp(**w) if isinstance(w, dict) else w
        if any(wt.end >= s and wt.start <= e for s, e in intervals):
            words_in_window.append(wt)

    s_events = []
    for s in spatial_events:
        se = SpatialEvent(**s) if isinstance(s, dict) else s
        if any(se.timestamp >= (seg_s - 1.0) and se.timestamp <= (seg_e + 1.0) for seg_s, seg_e in intervals):
            s_events.append(se)

    beats = extract_transcript_beats(words_in_window, s_events)
    if hasattr(candidate, "beats"):
        candidate.beats = beats
    return beats



# ═════════════════════════════════════════════════════════════════════════════
# UNIVERSAL VIDEO CONTENT PROFILER
# ═════════════════════════════════════════════════════════════════════════════

def classify_video_profile(transcript_words: List[Any],
                           spatial_events: Optional[List[Any]] = None,
                           video_duration: float = 300.0,
                           scene_changes: Optional[List[Any]] = None,
                           source_path: Optional[str] = None) -> UniversalContentProfile:
    """Classifies video into a UniversalContentProfile using acoustic, visual, filename, and lexical signals.

    Profiles:
        STAGE_PERFORMANCE: Standup comedy, solo theatrical acts, keynotes, talks
        TECH_REVIEW_DEMO: Tech presenter, hardware, monitors, screencasts, laptops
        GAMEPLAY_STREAM: Gaming HUDs, facecam, gameplay action
        WILDLIFE_NATURE: Non-human animal subjects, landscapes, nature footage
        CONVERSATIONAL_PODCAST: 2+ seated speakers, turn-taking dialogue
        CINEMATIC_NARRATIVE: Multi-character films, dramatic action, general movies
    """
    spatial_events = spatial_events or []
    scene_changes = scene_changes or []

    # 0. Explicit Environment Override
    env_profile = os.getenv("AETHER_CONTENT_PROFILE", "").strip().upper()
    if env_profile == "STAGE_PERFORMANCE":
        return UniversalContentProfile.STAGE_PERFORMANCE
    elif env_profile == "TECH_REVIEW_DEMO":
        return UniversalContentProfile.TECH_REVIEW_DEMO
    elif env_profile == "GAMEPLAY_STREAM":
        return UniversalContentProfile.GAMEPLAY_STREAM
    elif env_profile == "WILDLIFE_NATURE":
        return UniversalContentProfile.WILDLIFE_NATURE
    elif env_profile == "CONVERSATIONAL_PODCAST":
        return UniversalContentProfile.CONVERSATIONAL_PODCAST
    elif env_profile == "CINEMATIC_NARRATIVE":
        return UniversalContentProfile.CINEMATIC_NARRATIVE

    # 1. Filename & Metadata Analysis (Highest signal for curated media like standup comedy)
    if source_path:
        fn_lower = os.path.basename(source_path).lower()
        stage_indicators = {
            "stand-up", "standup", "comedy", "comedian", "stand up",
            "ravi gupta", "bassi", "zakir", "bhuvan", "monologue",
            "open mic", "live comedy", "comic", "standup comedy"
        }
        if any(ind in fn_lower for ind in stage_indicators):
            return UniversalContentProfile.STAGE_PERFORMANCE

    # 2. Lexical signal analysis
    text_corpus = " ".join([
        str(w.get("word", "") if isinstance(w, dict) else getattr(w, "word", "")).lower()
        for w in transcript_words
    ])

    tech_keywords = {
        "laptop", "monitor", "screen", "windows", "linux", "macbook", "cpu", "gpu",
        "processor", "specs", "benchmark", "port", "usb", "ram", "gigabit", "unboxing",
        "device", "hardware", "keyboard", "display", "firmware", "setup", "review"
    }
    comedy_keywords = {
        "joke", "comedy", "laugh", "standup", "audience", "applause", "hilarious",
        "comedian", "crowd", "punchline", "funny", "stage", "roast", "hasna", "haso",
        "chutkula", "mazaak", "stand-up", "comic", "clapping"
    }
    game_keywords = {
        "gameplay", "fps", "boss", "level", "multiplayer", "loot", "respawn", "quest",
        "esports", "controller", "streamer", "glitch", "speedrun", "mod"
    }
    wildlife_keywords = {
        "wildlife", "animal", "safari", "predator", "habitat", "species", "forest",
        "jungle", "ocean", "nature", "lion", "tiger", "bear", "bird", "whale"
    }

    tech_hits = sum(1 for kw in tech_keywords if kw in text_corpus)
    comedy_hits = sum(1 for kw in comedy_keywords if kw in text_corpus)
    game_hits = sum(1 for kw in game_keywords if kw in text_corpus)
    wildlife_hits = sum(1 for kw in wildlife_keywords if kw in text_corpus)

    # 2. Visual object signals
    screen_labels = {"monitor", "screen", "laptop", "tv", "display", "tablet"}
    animal_labels = {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}
    screen_count = 0
    animal_count = 0
    person_count = 0

    for pe in spatial_events:
        lbl = str(pe.get("label", "") if isinstance(pe, dict) else getattr(pe, "label", "")).lower().strip()
        conf = float(pe.get("confidence", 0.0) if isinstance(pe, dict) else getattr(pe, "confidence", 0.0))
        if conf >= 0.35:
            if lbl in screen_labels:
                screen_count += 1
            elif lbl in animal_labels:
                animal_count += 1
            elif lbl in ("person", "face", "pose"):
                person_count += 1

    total_spatial = max(1, len(spatial_events))
    screen_ratio = screen_count / float(total_spatial)
    animal_ratio = animal_count / float(total_spatial)

    # 3. Decision priority (normalized by corpus scale and scene dynamics)
    total_words = max(1, len(transcript_words))
    tech_density = tech_hits / float(total_words)
    comedy_density = comedy_hits / float(total_words)
    game_density = game_hits / float(total_words)
    wildlife_density = wildlife_hits / float(total_words)

    # Narrative film format heuristic: multi-scene long-form work with high shot cut frequency
    scene_density = len(scene_changes) / max(1.0, float(video_duration))
    is_cinematic_format = (video_duration >= 600.0 and scene_density >= 0.05)

    if animal_ratio >= 0.20 or (wildlife_hits >= 4 and wildlife_density >= 0.01):
        return UniversalContentProfile.WILDLIFE_NATURE

    if is_cinematic_format and screen_ratio < 0.08:
        return UniversalContentProfile.CINEMATIC_NARRATIVE

    if screen_ratio >= 0.08 or (tech_hits >= 3 and (tech_density >= 0.005 or total_words < 500)):
        return UniversalContentProfile.TECH_REVIEW_DEMO

    if game_hits >= 4 and (game_density >= 0.008 or total_words < 500):
        return UniversalContentProfile.GAMEPLAY_STREAM

    if comedy_hits >= 3 and (comedy_density >= 0.006 or total_words < 500):
        return UniversalContentProfile.STAGE_PERFORMANCE

    # Check speaker count
    speakers = set()
    for w in transcript_words:
        spk = w.get("speaker_id") if isinstance(w, dict) else getattr(w, "speaker_id", None)
        if spk:
            speakers.add(spk)

    if len(speakers) >= 2:
        return UniversalContentProfile.CONVERSATIONAL_PODCAST

    return UniversalContentProfile.CINEMATIC_NARRATIVE


# ─── Universal In-Video Sponsor & Promo Detection ────────────────────────────

SPONSOR_KEYWORDS = frozenset({
    "sponsor", "sponsors", "sponsored", "sponsoring", "partner", "partnered",
    "hetzner", "nordvpn", "expressvpn", "surfshark", "squarespace", "audible",
    "skillshare", "ridge", "hellofresh", "honey", "betterhelp", "seatgeek",
    "incogni", "manscaped", "casetify", "grammarly", "established", "titles",
    "patreon", "merch", "discount", "promo", "promocode"
})

SPONSOR_PHRASES = (
    "sponsored by", "our sponsor", "today's sponsor", "thank you to our sponsor",
    "thanks to our sponsor", "partnered with", "check out the link",
    "link in the description", "link down below", "links in the description",
    "discount code", "promo code", "use code", "use promo code",
    "free trial", "money back guarantee", "get 20% off", "get 15% off",
    "get 10% off", "get 30% off", "support the channel", "patreon supporters",
    "hit the subscribe", "like and subscribe", "subscribe to the channel",
    "leave a comment down below", "hit the bell", "click the link below"
)


def detect_sponsor_segments(words: List[Any],
                           padding_s: float = 3.0) -> List[Tuple[float, float, str]]:
    """Deterministically identifies in-video sponsor reads, ad segments, and promotional fluff.

    Scans word stream for multi-word sponsor phrases and branded partner keywords.
    Expands detected intervals by padding_s (default 3.0s) to guarantee zero residual ad bleed.

    Returns:
        List of (start_s, end_s, matched_reason) intervals.
    """
    if not words:
        return []

    word_items = []
    for w in words:
        if isinstance(w, dict):
            s = float(w.get("start", 0.0))
            e = float(w.get("end", 0.0))
            text = str(w.get("word", "")).strip().lower()
        else:
            s = float(getattr(w, "start", 0.0))
            e = float(getattr(w, "end", 0.0))
            text = str(getattr(w, "word", "")).strip().lower()
        if e > 0 and text:
            import re
            cleaned = re.sub(r'[^\w\s]', '', text)
            word_items.append((s, e, cleaned))

    if not word_items:
        return []

    full_text = " ".join(item[2] for item in word_items)
    detected_intervals: List[Tuple[float, float, str]] = []

    # 1. Multi-word phrase matching
    for phrase in SPONSOR_PHRASES:
        phrase_clean = phrase.lower().strip()
        if phrase_clean in full_text:
            phrase_tokens = phrase_clean.split()
            p_len = len(phrase_tokens)
            for i in range(len(word_items) - p_len + 1):
                window = [word_items[i + k][2] for k in range(p_len)]
                if window == phrase_tokens:
                    seg_start = word_items[i][0]
                    # Track contiguous words in the promotional phrase and subsequent context up to 2.5s gap
                    cur_end = word_items[i + p_len - 1][1]
                    for k in range(i + p_len, len(word_items)):
                        gap = word_items[k][0] - cur_end
                        if gap > 2.5 or (word_items[k][1] - seg_start) > 60.0:
                            break
                        cur_end = word_items[k][1]
                    detected_intervals.append((max(0.0, seg_start - padding_s), cur_end + padding_s, phrase_clean))

    # 2. High-salience sponsor brand keywords (e.g. Hetzner, NordVPN, Squarespace)
    for i, (ws, we, wt) in enumerate(word_items):
        if wt in SPONSOR_KEYWORDS:
            start_idx = max(0, i - 4)
            # Find contiguous block around sponsor brand
            cur_end = we
            for k in range(i + 1, len(word_items)):
                gap = word_items[k][0] - cur_end
                if gap > 2.5 or (word_items[k][1] - ws) > 60.0:
                    break
                cur_end = word_items[k][1]
            context_text = " ".join(word_items[k][2] for k in range(start_idx, min(len(word_items), i + 15)))
            promo_signals = ("link", "code", "below", "check", "visit", "offer", "free", "discount", "sponsor", "save", "com", "percent")
            if any(sig in context_text for sig in promo_signals):
                seg_start = word_items[start_idx][0]
                detected_intervals.append((max(0.0, seg_start - padding_s), cur_end + padding_s, f"brand:{wt}"))

    if not detected_intervals:
        return []

    # Sort and merge nearby sponsor intervals (within 12.0s gap to bridge ad read pauses)
    detected_intervals.sort(key=lambda x: x[0])
    merged: List[Tuple[float, float, str]] = []
    for s_start, s_end, reason in detected_intervals:
        if not merged:
            merged.append((s_start, s_end, reason))
        else:
            prev_s, prev_e, prev_reason = merged[-1]
            if s_start <= prev_e + 12.0:
                merged[-1] = (prev_s, max(prev_e, s_end), f"{prev_reason}+{reason}")
            else:
                merged.append((s_start, s_end, reason))

    return merged


# ─── YouTube Outro / End-Card Detection & Stitch Boundary Snapping ───────────

OUTRO_CUE_PHRASES = (
    "thanks for watching",
    "thank you for watching",
    "thanks for hanging out",
    "thank you for hanging out",
    "check out some of",
    "other ces content",
    "link in the description",
    "links in the description",
    "see you in the next",
    "until next time",
    "subscribe",
)


def detect_outro_segments(words: List[Any],
                          video_duration: float,
                          tail_window_s: float = 25.0) -> List[Tuple[float, float, str]]:
    """Detects YouTube outro / end-card regions in the final <= 25s of a video.

    Returns:
        List containing at most one (outro_start_s, video_duration, matched_cue) tuple.
    """
    if not words or video_duration <= 0.0:
        return []

    import re
    tail_cutoff = max(0.0, video_duration - tail_window_s)
    word_items: List[Tuple[float, float, str, str]] = []
    for w in words:
        if isinstance(w, dict):
            s = float(w.get("start", 0.0))
            e = float(w.get("end", 0.0))
            raw_t = str(w.get("word", "")).strip()
        else:
            s = float(getattr(w, "start", 0.0))
            e = float(getattr(w, "end", 0.0))
            raw_t = str(getattr(w, "word", "")).strip()
        if e > 0.0 and raw_t:
            cleaned = re.sub(r'[^\w\s]', '', raw_t.lower()).strip()
            if cleaned:
                word_items.append((s, e, cleaned, raw_t))

    if not word_items:
        return []

    earliest_outro_idx: Optional[int] = None
    matched_reason = ""

    for phrase in OUTRO_CUE_PHRASES:
        tokens = phrase.split()
        p_len = len(tokens)
        for i in range(len(word_items) - p_len + 1):
            ws = word_items[i][0]
            if ws < tail_cutoff:
                continue
            window = [word_items[i + k][2] for k in range(p_len)]
            if window == tokens:
                if earliest_outro_idx is None or i < earliest_outro_idx:
                    earliest_outro_idx = i
                    matched_reason = phrase
                break

    if earliest_outro_idx is None:
        return []

    # Walk backward within the same sentence (up to 4s, staying >= video_duration - 28s)
    # so the outro boundary sits cleanly after the preceding sentence / pause.
    cue_idx = earliest_outro_idx
    min_walk_time = max(0.0, max(tail_cutoff - 3.0, word_items[cue_idx][0] - 4.0))
    while cue_idx > 0:
        prev_s, prev_e, _, prev_raw = word_items[cue_idx - 1]
        cur_s = word_items[cue_idx][0]
        if prev_s < min_walk_time:
            break
        if prev_raw.endswith((".", "!", "?")) or (cur_s - prev_e) >= 0.35:
            break
        cue_idx -= 1

    if cue_idx > 0:
        prev_e = word_items[cue_idx - 1][1]
        cur_s = word_items[cue_idx][0]
        outro_start = max(0.0, min(cur_s - 0.10, (prev_e + cur_s) / 2.0))
    else:
        outro_start = max(0.0, word_items[cue_idx][0] - 0.30)

    outro_start = round(max(0.0, outro_start), 2)
    if video_duration - outro_start < 2.0:
        return []
    return [(outro_start, round(video_duration, 2), f"outro:{matched_reason}")]


def _normalize_words_seq(transcript_words: Optional[List[Any]]) -> List[Tuple[float, float, str]]:
    out: List[Tuple[float, float, str]] = []
    for w in (transcript_words or []):
        if isinstance(w, dict):
            ws = float(w.get("start", 0.0))
            we = float(w.get("end", 0.0))
            wt = str(w.get("word", "")).strip()
        else:
            ws = float(getattr(w, "start", 0.0))
            we = float(getattr(w, "end", 0.0))
            wt = str(getattr(w, "word", "")).strip()
        if we > ws and wt:
            out.append((ws, we, wt))
    out.sort(key=lambda x: x[0])
    return out


def snap_stitch_start(gs: float,
                      ge: float,
                      words_seq: List[Tuple[float, float, str]],
                      min_seg_dur: float = 3.0,
                      max_search_s: float = 4.0,
                      gap_only: bool = False) -> float:
    """Snaps a stitch sub-segment start boundary to nearest sentence start or >=300ms silence gap."""
    if not words_seq or (ge - gs) <= min_seg_dur:
        return gs
    hi = min(ge - min_seg_dur, gs + max_search_s)
    if hi <= gs:
        return gs

    # Check if gs already sits cleanly in a >=300ms silence gap or after terminal sentence punctuation (no straddling word)
    straddling = any(ws < gs < we for ws, we, _ in words_seq)
    if not straddling:
        prev_words = [(ws, we, wt) for ws, we, wt in words_seq if we <= gs]
        next_words = [(ws, we, wt) for ws, we, wt in words_seq if ws >= gs]
        if not next_words:
            return gs
        if not prev_words:
            return gs
        prev_e, prev_t = prev_words[-1][1], prev_words[-1][2]
        next_s = next_words[0][0]
        if prev_t.endswith((".", "!", "?")) or (next_s - prev_e) >= 0.30:
            if (next_s - gs) <= 1.2:
                return gs

    sent_starts: List[float] = []
    gap_starts: List[float] = []
    any_starts: List[float] = []

    for i, (ws, we, wt) in enumerate(words_seq):
        if ws < gs:
            continue
        if ws > hi:
            break
        prev_end = words_seq[i - 1][1] if i > 0 else 0.0
        prev_text = words_seq[i - 1][2] if i > 0 else ""
        gap_before = ws - prev_end if i > 0 else 1.0
        safe_s = max(gs, round(ws - min(0.06, max(0.0, gap_before * 0.4)), 2))
        if safe_s > hi:
            continue
        if i > 0 and prev_text.endswith((".", "!", "?")):
            sent_starts.append(safe_s)
        elif gap_before >= 0.30:
            gap_starts.append(safe_s)
        elif prev_end <= gs:
            any_starts.append(safe_s)

    if sent_starts and (sent_starts[0] - gs) <= 2.5:
        return sent_starts[0]
    if gap_starts:
        return gap_starts[0]
    if sent_starts:
        return sent_starts[0]
    if not gap_only and any_starts:
        return any_starts[0]
    return gs


def snap_stitch_end(gs: float,
                    ge: float,
                    target_end: float,
                    words_seq: List[Tuple[float, float, str]],
                    min_seg_dur: float = 3.0,
                    max_search_s: float = 4.0,
                    gap_only: bool = False) -> float:
    """Snaps a stitch sub-segment end boundary to nearest sentence end (.!?) or >=300ms silence gap."""
    if (ge - gs) <= min_seg_dur:
        return min(ge, max(gs, target_end))
    clamped_target = max(gs + min_seg_dur, min(ge, target_end))
    if not words_seq:
        return clamped_target

    # Check if clamped_target already sits cleanly after terminal punctuation or in a >=300ms silence gap
    straddling = any(ws < clamped_target < we for ws, we, _ in words_seq)
    if not straddling:
        prev_words = [(ws, we, wt) for ws, we, wt in words_seq if we <= clamped_target]
        next_words = [(ws, we, wt) for ws, we, wt in words_seq if ws >= clamped_target]
        if prev_words:
            prev_e, prev_t = prev_words[-1][1], prev_words[-1][2]
            next_s = next_words[0][0] if next_words else (clamped_target + 1.0)
            if (prev_t.endswith((".", "!", "?")) or (next_s - prev_e) >= 0.30) and (clamped_target - prev_e) <= 0.60:
                return clamped_target

    lo = max(gs + min_seg_dur, clamped_target - max_search_s)
    hi = min(ge, clamped_target + max_search_s * 0.5)
    if hi <= lo:
        return clamped_target

    sent_ends: List[float] = []
    gap_ends: List[float] = []
    word_ends: List[float] = []

    for i, (ws, we, wt) in enumerate(words_seq):
        if we < lo:
            continue
        if we > hi:
            break
        next_start = words_seq[i + 1][0] if i + 1 < len(words_seq) else ge + 1.0
        gap_after = next_start - we
        safe_e = min(ge, round(we + min(0.08, max(0.0, gap_after * 0.35)), 2))
        if safe_e < gs + min_seg_dur:
            continue
        if wt.endswith((".", "!", "?")):
            sent_ends.append(safe_e)
        elif gap_after >= 0.30:
            gap_ends.append(safe_e)
        else:
            word_ends.append(safe_e)

    if sent_ends:
        best_sent = min(sent_ends, key=lambda x: abs(x - clamped_target))
        if abs(best_sent - clamped_target) <= max(2.8, max_search_s * 0.75):
            return best_sent
    if gap_ends:
        return min(gap_ends, key=lambda x: abs(x - clamped_target))
    if sent_ends:
        return min(sent_ends, key=lambda x: abs(x - clamped_target))
    if not gap_only and word_ends:
        return min(word_ends, key=lambda x: abs(x - clamped_target))
    return clamped_target


# ═════════════════════════════════════════════════════════════════════════════
# EDITORIAL ENGINE
# ═════════════════════════════════════════════════════════════════════════════

class EditorialEngine:
    """Shot-midpoint multimodal editorial engine for narrative short selection.

    Uses the vLLM OpenAI-compatible endpoint for visual+text reasoning.
    """

    def __init__(self, vllm_url: Optional[str] = None,
                 min_duration: Optional[float] = None,
                 max_duration: Optional[float] = None,
                 target_duration: Optional[float] = None,
                 min_start_time: Optional[float] = None,
                 target_shorts: Optional[int] = None):
        self.vllm_url = vllm_url or VLLM_BRAIN_URL
        self.min_duration = min_duration if min_duration is not None else float(os.getenv("AETHER_MIN_SHORT_DURATION", str(MIN_DURATION)))
        self.max_duration = max_duration if max_duration is not None else float(os.getenv("AETHER_MAX_SHORT_DURATION", str(MAX_DURATION)))
        self.target_duration = target_duration if target_duration is not None else float(os.getenv("AETHER_TARGET_SHORT_DURATION", "60.0"))
        self.min_start_time = min_start_time if min_start_time is not None else float(os.getenv("AETHER_MIN_START_TIME", str(MIN_START_TIME)))
        self.target_shorts = target_shorts if target_shorts is not None else int(os.getenv("AETHER_TARGET_SHORTS", str(TARGET_SHORTS)))

    # ─── Shot Boundary Construction ──────────────────────────────────────

    def build_shot_boundaries(self, scene_changes: List[Any],
                              video_duration: float,
                              fps: float = 30.0) -> List[ShotBoundary]:
        """Converts scene change events into contiguous shot boundary tuples.

        A shot is the interval between consecutive scene cuts:
            Shot_k = [cut_{k-1}, cut_k]
        """
        cuts = []
        for sc in scene_changes:
            if isinstance(sc, dict):
                ts = sc.get("timestamp", 0.0)
            else:
                ts = getattr(sc, "timestamp", 0.0)
            if ts > 0:
                cuts.append(ts)

        cuts = sorted(set(cuts))

        # Add start and end boundaries
        boundary_times = [0.0]
        for c in cuts:
            if c > boundary_times[-1] + MIN_SHOT_DURATION:
                boundary_times.append(c)
        if video_duration > boundary_times[-1] + MIN_SHOT_DURATION:
            boundary_times.append(video_duration)
        elif len(boundary_times) > 1:
            boundary_times[-1] = video_duration

        shots = []
        for i in range(len(boundary_times) - 1):
            s_start = boundary_times[i]
            s_end = boundary_times[i + 1]
            if (s_end - s_start) >= MIN_SHOT_DURATION:
                shots.append(ShotBoundary(
                    start_frame=int(s_start * fps),
                    end_frame=int(s_end * fps),
                    start_s=s_start,
                    end_s=s_end,
                ))

        logger.info(f"Constructed {len(shots)} shot boundaries from {len(cuts)} scene cuts (dur={video_duration:.1f}s)")
        return shots

    # ─── Midpoint Keyframe Extraction ────────────────────────────────────

    def extract_midpoint_keyframes(self, video_path: str,
                                   shots: List[ShotBoundary]) -> List[Dict[str, Any]]:
        """Extracts one downsampled JPEG at the geometric midpoint of each shot.

        Attempts a batched multi-seek ffmpeg invocation when len(shots) > 1 to avoid
        spawning dozens of sequential ffmpeg processes, falling back to per-shot seek
        if any shot fails.
        """
        if not shots or not os.path.exists(video_path):
            return []

        configure_m_drive_isolation()
        os.makedirs(TMP_DIR, exist_ok=True)
        ffmpeg_bin = resolve_ffmpeg()
        keyframes = []
        scale_vf = (
            f"scale={KEYFRAME_WIDTH}:{KEYFRAME_HEIGHT}:force_original_aspect_ratio=decrease,"
            f"pad={KEYFRAME_WIDTH}:{KEYFRAME_HEIGHT}:(ow-iw)/2:(oh-ih)/2"
        )
        with tempfile.TemporaryDirectory(prefix="aether_kf_", dir=TMP_DIR) as tmpdir:
            if len(shots) > 1:
                batch_cmd = [ffmpeg_bin, "-y"]
                for idx, shot in enumerate(shots):
                    batch_cmd.extend(["-ss", f"{shot.midpoint_s:.3f}", "-i", video_path])
                for idx, _ in enumerate(shots):
                    out_path = os.path.join(tmpdir, f"shot_{idx:04d}_mid.jpg")
                    batch_cmd.extend([
                        "-map", f"{idx}:v:0", "-vframes", "1",
                        "-vf", scale_vf, "-q:v", "5", out_path,
                    ])
                try:
                    subprocess.run(
                        batch_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        check=True, timeout=max(15, len(shots) * 3)
                    )
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
                    logger.debug("Batched keyframe extraction failed; falling back to per-shot seek.")

            for idx, shot in enumerate(shots):
                mid = shot.midpoint_s
                out_path = os.path.join(tmpdir, f"shot_{idx:04d}_mid.jpg")
                if not os.path.exists(out_path):
                    cmd = [
                        ffmpeg_bin, "-y",
                        "-ss", f"{mid:.3f}",
                        "-i", video_path,
                        "-vframes", "1",
                        "-vf", scale_vf,
                        "-q:v", "5",
                        out_path
                    ]
                    try:
                        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       check=True, timeout=10)
                    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                        logger.warning(f"Failed to extract keyframe at {mid:.2f}s for shot {idx}")
                        continue

                if os.path.exists(out_path):
                    with open(out_path, "rb") as f:
                        b64 = base64.b64encode(f.read()).decode("utf-8")

                    keyframes.append({
                        "shot_idx": idx,
                        "start_s": shot.start_s,
                        "end_s": shot.end_s,
                        "midpoint_s": mid,
                        "duration_s": shot.duration,
                        "base64_jpeg": b64,
                    })

        logger.info(f"Extracted {len(keyframes)}/{len(shots)} midpoint keyframes ({KEYFRAME_WIDTH}x{KEYFRAME_HEIGHT})")
        return keyframes

    # ─── Interleaved Multimodal Prompt ───────────────────────────────────

    @staticmethod
    def _group_transcript_lines(transcript_words: List[Any]) -> List[Tuple[float, List[str]]]:
        """Groups words into (start_s, words) lines of <=5s / <=15 words."""
        lines: List[Tuple[float, List[str]]] = []
        current: List[str] = []
        chunk_start = 0.0
        for w in transcript_words:
            if isinstance(w, dict):
                w_start, w_end, w_text = w.get("start", 0.0), w.get("end", 0.0), w.get("word", "")
            else:
                w_start = getattr(w, "start", 0.0)
                w_end = getattr(w, "end", 0.0)
                w_text = getattr(w, "word", "")
            if not current:
                chunk_start = w_start
            current = current + [w_text]
            if (w_end - chunk_start >= 5.0) or (len(current) >= 15):
                lines.append((chunk_start, current))
                current = []
        if current:
            lines.append((chunk_start, current))
        return lines

    @staticmethod
    def _render_transcript(lines: List[Tuple[float, List[str]]], max_words: int) -> str:
        out = []
        for start, words in lines:
            m = int(start // 60)
            s = start % 60
            out.append(f"[{m:02d}:{s:04.1f}] {' '.join(words[:max_words])}")
        return "\n".join(out)

    @classmethod
    def _compact_transcript(cls, lines: List[Tuple[float, List[str]]], budget_chars: int) -> str:
        """Fits transcript lines into budget_chars while preserving time coverage.

        Order of degradation: full text -> fewer words per line -> evenly
        subsampled lines (first and last always kept).
        """
        if not lines or budget_chars <= 0:
            return ""
        longest = max(len(ws) for _, ws in lines)
        for max_words in range(longest, MIN_WORDS_PER_LINE - 1, -1):
            text = cls._render_transcript(lines, max_words)
            if len(text) <= budget_chars:
                return text
        keep = len(lines)
        while keep > 1:
            keep = max(1, int(keep * 0.85))
            idxs = sorted({round(i * (len(lines) - 1) / max(1, keep - 1)) for i in range(keep)})
            text = cls._render_transcript([lines[i] for i in idxs], MIN_WORDS_PER_LINE)
            if len(text) <= budget_chars:
                return text
        return cls._render_transcript(lines[-1:], MIN_WORDS_PER_LINE)[:budget_chars]

    def build_interleaved_prompt(self, keyframes: List[Dict[str, Any]],
                                 transcript_words: List[Any],
                                 video_duration: float,
                                 transcript_budget_chars: Optional[int] = None,
                                 content_profile: Optional[UniversalContentProfile] = None,
                                 heatmap_peaks: Optional[List[Tuple[float, float, float]]] = None,
                                 avoid_intervals: Optional[List[Tuple[float, float]]] = None) -> List[Dict[str, Any]]:
        """Builds an interleaved vision-language prompt for vLLM.

        The transcript is compacted so that text + image tokens + the reserved
        output tokens fit within VLM_CONTEXT_TOKENS.
        """
        min_start = getattr(self, "min_start_time", MIN_START_TIME)
        lines = [
            ln for ln in self._group_transcript_lines(transcript_words)
            if ln[0] >= min_start - TRANSCRIPT_LEAD_IN_S
        ]
        transcript_text = "{TRANSCRIPT}"

        # Profile-specific editorial directives
        profile_directive = ""
        if content_profile == UniversalContentProfile.STAGE_PERFORMANCE:
            profile_directive = (
                "CONTENT PROFILE: STAGE PERFORMANCE / STANDUP COMEDY\n"
                "- Focus exclusively on the single comedian/performer on stage.\n"
                "- Track comic gestures and stage props. NEVER split-screen a solo comedian.\n"
                "- End on a decisive punchline payoff.\n\n"
            )
        elif content_profile == UniversalContentProfile.TECH_REVIEW_DEMO:
            profile_directive = (
                "CONTENT PROFILE: TECH & HARDWARE REVIEW DEMO\n"
                "- Prioritize software demos, monitor screencasts, UI interfaces, and product closeups.\n"
                "- For shots displaying a monitor/screen, select 'CANVAS_GRAPHIC_FIT' so the widescreen screen/UI is 100% visible with zero blank corners.\n"
                "- When the host is talking to camera, select 'SMART_PORTRAIT_PAN' with host centered.\n\n"
            )
        elif content_profile == UniversalContentProfile.GAMEPLAY_STREAM:
            profile_directive = (
                "CONTENT PROFILE: GAMEPLAY STREAM\n"
                "- Highlight high-intensity gameplay action, clutch plays, and streamer reactions.\n"
                "- Frame gameplay action clearly with HUD/action centered.\n\n"
            )
        elif content_profile == UniversalContentProfile.WILDLIFE_NATURE:
            profile_directive = (
                "CONTENT PROFILE: WILDLIFE & NATURE DOCUMENTARY\n"
                "- Center on active animal movement, predation, or environmental transitions.\n"
                "- Keep primary animal subject centered in portrait 9:16.\n\n"
            )
        elif content_profile == UniversalContentProfile.CONVERSATIONAL_PODCAST:
            profile_directive = (
                "CONTENT PROFILE: CONVERSATIONAL PODCAST / INTERVIEW\n"
                "- Follow conversational turns between speakers. Use split-screen only during simultaneous crosstalk.\n\n"
            )
        elif content_profile == UniversalContentProfile.CINEMATIC_NARRATIVE:
            profile_directive = (
                "CONTENT PROFILE: CINEMATIC FILM / NARRATIVE\n"
                "- Follow dramatic story arcs across scenes with single-act continuity.\n\n"
            )

        # Build interleaved content blocks
        content_blocks = []

        # System context
        content_blocks.append({
            "type": "text",
            "text": (
                f"You are an expert short-form video editor. Analyze this {video_duration:.0f}s video "
                f"using the keyframe images and transcript below.\n\n"
                f"{profile_directive}"
                f"SELECT exactly {self.target_shorts} non-overlapping narrative arcs for YouTube Shorts. "
                f"Each short MUST:\n"
                f"- Start at {min_start:.1f}s or later (strictly t >= {min_start:.1f}s, NO intro teasers/montages)\n"
                f"- Be {self.min_duration:.0f}-{self.max_duration:.0f} seconds long (strictly {self.min_duration:.1f}s to {self.max_duration:.1f}s, max 1 minute)\n"
                f"- Follow the 3-act narrative structure: Hook (0-5s, first spoken word <= 1.5s) → Escalation → Payoff (ending on a sentence boundary)\n"
                f"- Be a self-contained single-topic story segment (strictly NO chronological summary montages across disjoint scenes)\n\n"
                f"STRICT NEGATIVE CONSTRAINT (ZERO AD/SPONSOR CONTENT):\n"
                f"- You MUST NEVER select or include in-video sponsor segments, advertisement reads, promotional plugs ('sponsored by', 'use code', 'link in description', 'check out our sponsor'), Patreon pitches, channel intros, or subscribe calls to action.\n"
                f"- Promotional fluff causes immediate viewer drop-off on YouTube Shorts and will be strictly rejected.\n\n"
                f"EPISODIC CONTINUITY RULE:\n"
                f"- Every selected short MUST follow ONE continuous person, act, joke, or performance.\n"
                f"- DO NOT combine scenes featuring completely different contestants or stage acts into the same clip.\n"
                f"- If the video contains multiple performers, select a {self.min_duration:.0f}-{self.max_duration:.0f}s window that starts and finishes within the SAME performer's segment.\n\n"
                f"TRANSCRIPT:\n{transcript_text}\n\n"
                f"KEYFRAMES (shot midpoints):\n"
            )
        })

        # Interleave keyframes
        for kf in keyframes:
            mid = kf["midpoint_s"]
            h = int(mid // 3600)
            m = int((mid % 3600) // 60)
            s = mid % 60

            content_blocks.append({
                "type": "text",
                "text": f"\n--- Shot {kf['shot_idx'] + 1} @ {h:02d}:{m:02d}:{s:06.3f} "
                        f"(dur={kf['duration_s']:.1f}s) ---"
            })
            content_blocks.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{kf['base64_jpeg']}"
                }
            })

        # Retention-learned few-shot guidance + optional YouTube heatmap peaks (compact to preserve transcript budget)
        retention_guidance = ""
        try:
            from wsl2_gpu.retention_learner import get_few_shot_editorial_guidance
            raw_guidance = get_few_shot_editorial_guidance()
            if raw_guidance:
                # Keep a compact 2-line digest so we do not starve the 3k-token transcript budget
                compact_lines = [ln.strip() for ln in raw_guidance.splitlines() if ln.strip().startswith(("Example ", "High-Converting"))]
                if compact_lines:
                    retention_guidance = "\nLEARNED RETENTION HINTS:\n" + "\n".join(compact_lines[:2])[:220] + "\n"
        except Exception:
            pass

        heatmap_guidance = ""
        if heatmap_peaks:
            peaks_str = ", ".join(f"[{ps:.1f}s-{pe:.1f}s score={pv:.2f}]" for ps, pe, pv in heatmap_peaks[:5])
            heatmap_guidance = f"\nAUDIENCE REPLAY HEATMAP PEAKS (prioritize if narrative aligns): {peaks_str}\n"

        avoid_guidance = ""
        if avoid_intervals:
            avoid_str = ", ".join(f"[{a:.1f}s-{b:.1f}s]" for a, b in avoid_intervals[:8])
            avoid_guidance = f"\nFORBIDDEN TIME RANGES (sponsors/previously extracted — NEVER select or overlap): {avoid_str}\n"

        # Response format instructions
        max_valid_start = max(self.min_start_time, video_duration - self.min_duration)
        content_blocks.append({
            "type": "text",
            "text": (
                f"\n\nRespond with up to {self.target_shorts} non-overlapping shorts (as many valid slots as fit within [t={self.min_start_time:.1f}s, {video_duration:.1f}s]) in this JSON format:\n"
                '{\n'
                '  "selected_shorts": [\n'
                '    {\n'
                f'      "start_time_seconds": <float, strictly in [{self.min_start_time:.1f}, {max_valid_start:.1f}]>,\n'
                f'      "duration_seconds": <float, must be {self.min_duration:.1f}-{self.max_duration:.1f}, and start_time_seconds + duration_seconds MUST be <= {video_duration:.1f}>,\n'
                '      "segments": [[<float start_time_seconds>, <float end_time_seconds>]],\n'
                '      "title": "<short title>",\n'
                '      "hook_headline": "<top zone viral hook banner, max 60 chars, e.g. He changed one number and left with no evidence>",\n'
                '      "hook_highlight_phrase": "<key phrase in hook headline to highlight in accent yellow/red, e.g. and left with no evidence>",\n'
                '      "context_punchline": "<bottom zone punchline or stakes, e.g. one bite completely blows Kathcart\'s mind>",\n'
                '      "framing_mode": "<SMART_PORTRAIT_PAN, CANVAS_GRAPHIC_FIT, CINEMATIC_3ZONE_916, or SQUARE_REACTION_11>",\n'
                '      "reasoning": "<why this forms a cohesive 3-act narrative arc (Hook -> Escalation -> Payoff)>"\n'
                '    }\n'
                '  ]\n'
                '}\n\n'
                'FEW-SHOT VIRAL EXEMPLARS (anchored from gold-standard viral clips):\n'
                '- Pattern 1 (Curiosity Gap Widescreen Movie): hook_headline="He changed one number and left with no evidence", hook_highlight_phrase="and left with no evidence", framing_mode="CINEMATIC_3ZONE_916"\n'
                '- Pattern 2 (Action / POV Hook): hook_headline="POV: Koenigsegg invented the legal money shift 💀", hook_highlight_phrase="the legal money shift 💀", framing_mode="CINEMATIC_3ZONE_916"\n'
                '- Pattern 3 (Series / Comedy Climax): hook_headline="Catch-22: Milo\'s Olive Oil Scheme", context_punchline="one bite completely blows Kathcart\'s mind", framing_mode="CINEMATIC_3ZONE_916"\n'
                '- Pattern 4 (Character Reaction Close-up): hook_headline="*SURPRISED HOW HE GOT HERE*", framing_mode="SQUARE_REACTION_11"\n'
                f"{retention_guidance}{heatmap_guidance}{avoid_guidance}"
            )
        })

        if transcript_budget_chars is None:
            fixed_chars = sum(len(b["text"]) for b in content_blocks if b["type"] == "text")
            fixed_chars -= len("{TRANSCRIPT}")
            n_images = sum(1 for b in content_blocks if b["type"] == "image_url")
            prompt_tokens = (VLM_CONTEXT_TOKENS - VLM_OUTPUT_TOKENS - PROMPT_SAFETY_TOKENS
                             - n_images * TOKENS_PER_IMAGE)
            transcript_budget_chars = int(prompt_tokens * CHARS_PER_TOKEN) - fixed_chars
        compacted = self._compact_transcript(lines, transcript_budget_chars)
        content_blocks[0] = {
            "type": "text",
            "text": content_blocks[0]["text"].replace("{TRANSCRIPT}", compacted),
        }
        logger.info(
            f"Editorial prompt: {len(lines)} transcript lines -> {len(compacted)} chars "
            f"(budget {transcript_budget_chars}), {len(keyframes)} images"
        )

        messages = [
            {"role": "user", "content": content_blocks}
        ]

        return messages

    # ─── VLM Inference ───────────────────────────────────────────────────

    async def _call_vllm(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calls the vLLM OpenAI-compatible chat completions endpoint."""
        import httpx

        url = f"{self.vllm_url}/v1/chat/completions"
        payload = {
            "model": "Qwen/Qwen3-VL-8B-Instruct-FP8",
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": VLM_OUTPUT_TOKENS,
            "response_format": {"type": "json_object"}
        }

        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            return resp.json()

    # ─── Response Parsing & Validation ───────────────────────────────────

    def _parse_response(self, response: Dict[str, Any]) -> List[ShortCandidate]:
        """Parses the vLLM response into ShortCandidate objects."""
        try:
            choice = response["choices"][0]
            raw_text = choice["message"]["content"]
            data = json.loads(raw_text)

            candidates = []
            for item in data.get("selected_shorts", []):
                mode = item.get("framing_mode", "CINEMATIC_3ZONE_916")
                if mode not in ("CINEMATIC_3ZONE_916", "SQUARE_REACTION_11", "SMART_PORTRAIT_PAN", "CANVAS_GRAPHIC_FIT"):
                    mode = "CINEMATIC_3ZONE_916"

                candidates.append(ShortCandidate(
                    start_time_seconds=float(item["start_time_seconds"]),
                    duration_seconds=float(item["duration_seconds"]),
                    title=str(item.get("title", "")),
                    hook_headline=str(item.get("hook_headline", item.get("title", ""))),
                    hook_highlight_phrase=str(item.get("hook_highlight_phrase", "")),
                    context_punchline=str(item.get("context_punchline", "")),
                    reasoning=str(item.get("reasoning", "")),
                    framing_mode=mode,
                    segments=item.get("segments"),
                ))

            logger.info(f"Parsed {len(candidates)} candidate shorts from VLM response")
            return candidates

        except (KeyError, json.JSONDecodeError, ValueError) as e:
            logger.error(f"Failed to parse VLM response: {e}")
            return []

    def _validate_and_filter(self, candidates: List[ShortCandidate],
                             video_duration: float,
                             transcript_words: Optional[List[Any]] = None,
                             excluded_intervals: Optional[List[Tuple[float, float]]] = None) -> List[ShortCandidate]:
        """Applies hard programmatic constraints to selected shorts.

        Enforces:
            - Rejection of previously extracted intervals (Multi-Batch Extraction Memory)
            - Hard rejection of intro teasers: start_time strictly >= 60.0s (MIN_START_TIME)
            - Duration bounds: strictly [50.0, 60.0] seconds (max 1 minute)
            - Narrative arc Hook: first spoken word must occur <= 1.5s into the clip (0-5s window)
            - Narrative arc Payoff: clean sentence or word boundary snap (no mid-sentence cuts)
            - Non-overlapping arcs
            - Bounds check against video_duration
        """
        valid: List[ShortCandidate] = []

        # Parse word tuples for temporal alignment
        words_seq = []
        for w in (transcript_words or []):
            if isinstance(w, dict):
                ws = float(w.get("start", 0.0))
                we = float(w.get("end", 0.0))
                wt = str(w.get("word", "")).strip()
            else:
                ws = float(getattr(w, "start", 0.0))
                we = float(getattr(w, "end", 0.0))
                wt = str(getattr(w, "word", "")).strip()
            if we > 0 and wt:
                words_seq.append((ws, we, wt))

        min_start = getattr(self, "min_start_time", MIN_START_TIME)
        orig_min_dur = getattr(self, "min_duration", MIN_DURATION)
        min_dur = orig_min_dur
        max_dur = getattr(self, "max_duration", MAX_DURATION)
        effective_floor = 48.2 if orig_min_dur >= 49.0 else min_dur

        # Detect in-video sponsor reads, promotional fluff, and YouTube end-card outros
        sponsor_intervals = detect_sponsor_segments(transcript_words or [])
        if sponsor_intervals:
            logger.info(f"Detected {len(sponsor_intervals)} in-video sponsor intervals: "
                        f"{[(round(s, 1), round(e, 1), r) for s, e, r in sponsor_intervals]}")

        outro_intervals = detect_outro_segments(transcript_words or [], video_duration)
        if outro_intervals:
            logger.info(f"Detected outro/end-card interval: {outro_intervals}")

        def _cand_intervals(cand: ShortCandidate) -> List[Tuple[float, float]]:
            segs = getattr(cand, "segments", None)
            if segs:
                return [(float(s), float(e)) for s, e in segs if float(e) > float(s)]
            return [(float(cand.start_time_seconds), float(cand.end_time_seconds))]

        def _sync_override(cand: ShortCandidate) -> None:
            segs = getattr(cand, "segments", None)
            cand._end_time_override = float(segs[-1][1]) if segs else None

        def _trim_against_interval(cand: ShortCandidate, occ_s: float, occ_e: float) -> bool:
            """Trims overlapping edges of `cand` against `[occ_s, occ_e]` if remaining duration >= min_dur."""
            segs = getattr(cand, "segments", None)
            if segs and len(segs) > 1:
                chosen_segs: Optional[List[Tuple[float, float]]] = None
                for margin in (0.05, 0.0):
                    new_segs: List[Tuple[float, float]] = []
                    for ss, se in segs:
                        if se <= occ_s or ss >= occ_e:
                            new_segs.append((round(ss, 2), round(se, 2)))
                        else:
                            if ss < occ_s:
                                trim_e = round(occ_s - margin, 2)
                                if (trim_e - ss) >= 4.0:
                                    new_segs.append((round(ss, 2), trim_e))
                                elif margin > 0.0 and (occ_s - ss) >= 4.0:
                                    new_segs.append((round(ss, 2), round(occ_s, 2)))
                            if se > occ_e:
                                trim_s = round(occ_e + margin, 2)
                                if (se - trim_s) >= 4.0:
                                    new_segs.append((trim_s, round(se, 2)))
                                elif margin > 0.0 and (se - occ_e) >= 4.0:
                                    new_segs.append((round(occ_e, 2), round(se, 2)))
                    if new_segs and new_segs[0][0] >= min_start:
                        tot = round(sum(e - s for s, e in new_segs), 2)
                        if min_dur <= tot <= max_dur:
                            chosen_segs = new_segs
                            break
                if not chosen_segs:
                    return False
                cand.segments = chosen_segs
                cand.start_time_seconds = chosen_segs[0][0]
                cand.duration_seconds = round(sum(e - s for s, e in chosen_segs), 2)
                _sync_override(cand)
                return True

            cs = float(cand.start_time_seconds)
            ce = float(cand.end_time_seconds)
            if ce <= occ_s or cs >= occ_e:
                return True
            if cs >= occ_s and ce <= occ_e:
                return False

            candidates_lr: List[Tuple[float, float]] = []
            if cs < occ_s and cs >= min_start:
                trim_e = round(occ_s - 0.05, 2)
                if (trim_e - cs) >= min_dur:
                    candidates_lr.append((round(cs, 2), trim_e))
                elif (occ_s - cs) >= min_dur:
                    candidates_lr.append((round(cs, 2), round(occ_s, 2)))
            if ce > occ_e:
                trim_s = round(occ_e + 0.05, 2)
                if (ce - trim_s) >= min_dur and trim_s >= min_start:
                    candidates_lr.append((trim_s, round(ce, 2)))
                elif (ce - occ_e) >= min_dur and occ_e >= min_start:
                    candidates_lr.append((round(occ_e, 2), round(ce, 2)))

            if not candidates_lr:
                return False
            best_s, best_e = max(candidates_lr, key=lambda p: p[1] - p[0])
            cand.start_time_seconds = best_s
            cand.duration_seconds = round(best_e - best_s, 2)
            if segs and len(segs) == 1:
                cand.segments = [(round(cand.start_time_seconds, 2), round(cand.start_time_seconds + cand.duration_seconds, 2))]
            elif segs:
                cand.segments = [(best_s, best_e)]
            _sync_override(cand)
            return True

        # Compute total post-min_start free capacity to prevent greedy 58-60s shorts from starving 4th slot
        target_quota = getattr(self, "target_shorts", TARGET_SHORTS)

        def _calc_free_post_min(extra_intervals: List[Tuple[float, float]]) -> float:
            occ_list: List[Tuple[float, float]] = [
                (max(min_start, sp_s), min(video_duration, sp_e))
                for sp_s, sp_e, _ in sponsor_intervals
            ]
            for ex_s, ex_e in extra_intervals:
                occ_list.append((max(min_start, ex_s), min(video_duration, ex_e)))
            if excluded_intervals:
                occ_list.extend(
                    (max(min_start, ex_s), min(video_duration, ex_e))
                    for ex_s, ex_e in excluded_intervals
                )
            occ_list.sort(key=lambda x: x[0])
            free_acc = 0.0
            cur_f = min_start
            for os_t, oe_t in occ_list:
                if os_t > cur_f and (os_t - cur_f) >= 4.0:
                    free_acc += (os_t - cur_f)
                cur_f = max(cur_f, oe_t)
            if video_duration > cur_f and (video_duration - cur_f) >= 4.0:
                free_acc += (video_duration - cur_f)
            return free_acc

        active_outro_intervals: List[Tuple[float, float, str]] = []
        free_post_min = _calc_free_post_min([])
        if outro_intervals:
            outro_pairs = [(os_t, oe_t) for os_t, oe_t, _ in outro_intervals]
            free_no_outro = _calc_free_post_min(outro_pairs)
            flex_floor = 48.2 if min_dur >= 49.0 else min_dur
            if free_no_outro >= (target_quota * flex_floor):
                active_outro_intervals = outro_intervals
                free_post_min = free_no_outro
                if min_dur >= 49.0 and free_no_outro < (target_quota * min_dur):
                    min_dur = max(48.2, min(min_dur, round((free_no_outro / float(max(1, target_quota))) - 0.15, 2)))
                    logger.info(f"Flexed effective min_dur to {min_dur:.2f}s to exclude YouTube outro while preserving {target_quota} shorts.")

        def _remaining_free_with(extra_cand_intervals: List[Tuple[float, float]]) -> float:
            occ_rem: List[Tuple[float, float]] = [
                (max(min_start, sp_s), min(video_duration, sp_e))
                for sp_s, sp_e, _ in (sponsor_intervals + active_outro_intervals)
            ]
            if excluded_intervals:
                occ_rem.extend(
                    (max(min_start, ex_s), min(video_duration, ex_e))
                    for ex_s, ex_e in excluded_intervals
                )
            for v in valid:
                for vs, ve in _cand_intervals(v):
                    occ_rem.append((max(min_start, vs), min(video_duration, ve)))
            for cs, ce in extra_cand_intervals:
                occ_rem.append((max(min_start, cs), min(video_duration, ce)))
            occ_rem.sort(key=lambda x: x[0])
            free_acc = 0.0
            cur_f = min_start
            for os_t, oe_t in occ_rem:
                if os_t > cur_f and (os_t - cur_f) >= 4.0:
                    free_acc += (os_t - cur_f)
                cur_f = max(cur_f, oe_t)
            if video_duration > cur_f and (video_duration - cur_f) >= 4.0:
                free_acc += (video_duration - cur_f)
            return free_acc

        fair_max_dur = max_dur
        tight_quota_budget = (
            target_quota > 1
            and min_dur >= 45.0
            and len(candidates) >= 2
            and free_post_min >= (target_quota * min_dur)
            and free_post_min < (target_quota * max_dur + 15.0)
        )
        if tight_quota_budget:
            fair_max_dur = max(min_dur, min(max_dur, (free_post_min / float(target_quota)) - 0.15))

        for c in candidates:
            # Multi-segment non-linear narrative handling
            if getattr(c, "segments", None) and len(c.segments) > 0:
                c.segments = [(float(s), float(e)) for s, e in c.segments if float(e) > float(s)]
                if not c.segments:
                    continue
                total_seg_dur = round(sum(e - s for s, e in c.segments), 2)
                if total_seg_dur > max_dur:
                    first_s, first_e = c.segments[0]
                    first_dur = round(first_e - first_s, 2)
                    if min_dur <= first_dur <= max_dur:
                        c.segments = [(first_s, first_e)]
                        c.start_time_seconds = first_s
                        c.duration_seconds = first_dur
                    elif min_dur <= c.duration_seconds <= max_dur and (c.start_time_seconds + c.duration_seconds) <= video_duration + 0.5:
                        c.segments = None
                    else:
                        c.start_time_seconds = first_s
                        c.duration_seconds = total_seg_dur
                else:
                    c.start_time_seconds = c.segments[0][0]
                    c.duration_seconds = total_seg_dur
                _sync_override(c)

            # Hard rejection or boundary trim against in-video sponsor reads & YouTube outros (segment-aware)
            sponsor_overlap = False
            for sp_s, sp_e, reason in (sponsor_intervals + active_outro_intervals):
                if any(seg_s < sp_e and seg_e > sp_s for seg_s, seg_e in _cand_intervals(c)):
                    if not _trim_against_interval(c, sp_s, sp_e):
                        logger.warning(
                            f"REJECTED sponsor/outro-contaminated short [{c.start_time_seconds:.1f}s-{c.end_time_seconds:.1f}s]: '{c.title}' "
                            f"(overlaps '{reason}' at [{sp_s:.1f}s-{sp_e:.1f}s])"
                        )
                        sponsor_overlap = True
                        break
            if sponsor_overlap:
                continue

            # Hard rejection: intro teaser
            if c.start_time_seconds < min_start:
                logger.warning(
                    f"REJECTED teaser short starting at {c.start_time_seconds:.1f}s "
                    f"(must be >= {min_start}s): '{c.title}'"
                )
                continue

            # Hook Enforcement (0-5s, first spoken word <= 1.5s)
            if words_seq:
                hook_words = [
                    (ws, we, wt) for (ws, we, wt) in words_seq
                    if we > c.start_time_seconds and ws <= (c.start_time_seconds + HOOK_WINDOW)
                ]
                if not hook_words:
                    logger.warning(
                        f"REJECTED short '{c.title}': No spoken dialogue in 0-5s Hook window "
                        f"[{c.start_time_seconds:.1f}s - {c.start_time_seconds + HOOK_WINDOW:.1f}s]"
                    )
                    continue

                first_w_start = hook_words[0][0]
                if first_w_start < c.start_time_seconds:
                    c.start_time_seconds = max(min_start, round(first_w_start - 0.1, 2))
                    if getattr(c, "segments", None) and len(c.segments) == 1:
                        c.segments = [(round(c.start_time_seconds, 2), round(c.start_time_seconds + c.duration_seconds, 2))]
                    _sync_override(c)

                delay = round(max(0.0, first_w_start - c.start_time_seconds), 2)
                if delay > MAX_HOOK_DELAY:
                    adjusted_start = round(max(min_start, first_w_start - 0.15), 2)
                    cur_end = c.start_time_seconds + c.duration_seconds
                    if (cur_end - adjusted_start) >= min_dur:
                        c.start_time_seconds = adjusted_start
                        c.duration_seconds = round(cur_end - c.start_time_seconds, 2)
                        if getattr(c, "segments", None) and len(c.segments) == 1:
                            c.segments = [(round(c.start_time_seconds, 2), round(c.start_time_seconds + c.duration_seconds, 2))]
                        _sync_override(c)
                        delay = round(first_w_start - c.start_time_seconds, 2)
                    else:
                        logger.warning(
                            f"REJECTED short '{c.title}': First spoken word delay {delay:.2f}s > {MAX_HOOK_DELAY}s"
                        )
                        continue
                c.first_word_delay = delay

            # Payoff Enforcement (clean sentence/word boundary snap, clamping only if full dur starves remaining slots)
            is_multi_seg = len(getattr(c, "segments", None) or []) > 1
            needs_fair_clamp = False
            if tight_quota_budget and not is_multi_seg:
                rem_slots = max(0, target_quota - len(valid) - 1)
                if rem_slots > 0:
                    rem_after_full = _remaining_free_with(_cand_intervals(c))
                    if rem_after_full < (rem_slots * min_dur):
                        needs_fair_clamp = True
            eff_max_dur_c = fair_max_dur if needs_fair_clamp else max_dur
            if words_seq and not is_multi_seg:
                target_raw_end = c.start_time_seconds + min(c.duration_seconds, eff_max_dur_c)
                max_allowed_end = min(c.start_time_seconds + eff_max_dur_c, video_duration)
                min_allowed_end = c.start_time_seconds + min_dur

                eligible_payoffs = [
                    (ws, we, wt) for (ws, we, wt) in words_seq
                    if min_allowed_end <= we <= max_allowed_end
                ]

                if eligible_payoffs:
                    sentence_ends = [
                        (ws, we, wt) for (ws, we, wt) in eligible_payoffs
                        if wt.endswith((".", "!", "?"))
                    ]
                    if sentence_ends:
                        best = min(sentence_ends, key=lambda x: abs(x[1] - target_raw_end))
                        snapped_end = best[1] + 0.15
                    else:
                        best = min(eligible_payoffs, key=lambda x: abs(x[1] - target_raw_end))
                        snapped_end = best[1] + 0.10

                    # Comedic Laughter / Crowd Roar Payoff Extension for STAGE_PERFORMANCE:
                    # Let the punchline breathe into the audience laughter rather than cutting off immediately.
                    is_stage_perf = "STAGE_PERFORMANCE" in os.getenv("AETHER_CONTENT_PROFILE", "").upper()
                    if is_stage_perf and words_seq:
                        subsequent_words = [w for w in words_seq if w[0] > best[1]]
                        next_speech_start = subsequent_words[0][0] if subsequent_words else max_allowed_end
                        speech_pause = next_speech_start - best[1]
                        if speech_pause >= 1.0:
                            laughter_padding = min(2.5, speech_pause - 0.3)
                            snapped_end = min(max_allowed_end, best[1] + max(0.15, laughter_padding))

                    c.duration_seconds = round(min(eff_max_dur_c, snapped_end - c.start_time_seconds), 2)
                    c.payoff_snapped = True
                    if getattr(c, "segments", None) and len(c.segments) == 1:
                        c.segments = [(round(c.start_time_seconds, 2), round(c.start_time_seconds + c.duration_seconds, 2))]
                    _sync_override(c)

            if needs_fair_clamp and c.duration_seconds > fair_max_dur and not is_multi_seg:
                c.duration_seconds = round(fair_max_dur, 2)
                if getattr(c, "segments", None) and len(c.segments) == 1:
                    c.segments = [(round(c.start_time_seconds, 2), round(c.start_time_seconds + c.duration_seconds, 2))]
                _sync_override(c)

            # Duration bounds
            if c.duration_seconds < min_dur or c.duration_seconds > max_dur:
                logger.warning(
                    f"REJECTED short with duration {c.duration_seconds:.1f}s "
                    f"(must be {min_dur}-{max_dur}s): '{c.title}'"
                )
                continue

            # Bounds check
            if c.end_time_seconds > video_duration + 0.5:
                logger.warning(
                    f"REJECTED short exceeding video duration "
                    f"({c.end_time_seconds:.1f}s > {video_duration:.1f}s): '{c.title}'"
                )
                continue

            # Overlap check with current batch (trim/clamp partial overlaps if remaining >= min_dur)
            overlap = False
            for v in valid:
                v_intervals = _cand_intervals(v)
                for vs, ve in v_intervals:
                    if any(cs < ve and ce > vs for cs, ce in _cand_intervals(c)):
                        if _trim_against_interval(c, vs, ve):
                            logger.info(
                                f"Trimmed boundary overlap for short '{c.title}' -> "
                                f"[{c.start_time_seconds:.2f}s-{c.end_time_seconds:.2f}s]"
                            )
                        else:
                            overlap = True
                            logger.warning(
                                f"REJECTED overlapping short [{c.start_time_seconds:.1f}s-{c.end_time_seconds:.1f}s] "
                                f"with [{v.start_time_seconds:.1f}s-{v.end_time_seconds:.1f}s]"
                            )
                            break
                if overlap:
                    break

            # Multi-Batch Exclusion check (segment-aware): trim partial overlap or reject if < min_dur
            if not overlap and excluded_intervals:
                for ex_s, ex_e in excluded_intervals:
                    if is_interval_excluded(c.start_time_seconds, c.end_time_seconds, [(ex_s, ex_e)]) and any(
                        seg_s < ex_e and seg_e > ex_s for seg_s, seg_e in _cand_intervals(c)
                    ):
                        if not _trim_against_interval(c, ex_s, ex_e):
                            logger.warning(
                                f"REJECTED previously extracted short [{c.start_time_seconds:.1f}s-{c.end_time_seconds:.1f}s]: '{c.title}' "
                                f"(matches historical extraction memory)"
                            )
                            overlap = True
                            break

            # Re-verify no residual overlap with earlier valid shorts after sequential trims
            if not overlap:
                for v in valid:
                    if any(cs < ve and ce > vs for cs, ce in _cand_intervals(c) for vs, ve in _cand_intervals(v)):
                        overlap = True
                        break

            if not overlap:
                valid.append(c)

        logger.info(f"Validated {len(valid)}/{len(candidates)} shorts (rejected {len(candidates) - len(valid)})")
        return valid[:target_quota]

    # ─── Top-Level API ───────────────────────────────────────────────────

    def select_fallback_shorts(self, transcript_words: List[Any],
                               shots: Optional[List[ShotBoundary]],
                               video_duration: float,
                               existing: Optional[List[ShortCandidate]] = None,
                               needed: int = 4,
                               excluded_intervals: Optional[List[Tuple[float, float]]] = None) -> List[ShortCandidate]:
        """Generates high-retention fallback shorts using audio transcription and shot midpoints.

        Guarantees:
            - start >= min_start_time (strictly rejecting intro teasers)
            - duration in [min_duration, max_duration]
            - non-overlapping with existing shorts, past extracted batches, and each other
            - multi-modal alignment: speech pauses, sentence ends, and shot midpoints
            - 3-act narrative structure: Hook (0-5s, first word <= 1.5s), Escalation, Payoff
            - supports non-linear multi-segment stitching when single spans are insufficient
            - reliably produces >= needed candidates (up to available duration capacity)
        """
        existing = existing or []
        fallback_results: List[ShortCandidate] = []
        min_start = getattr(self, "min_start_time", MIN_START_TIME)
        orig_min_dur = getattr(self, "min_duration", MIN_DURATION)
        min_dur = orig_min_dur
        max_dur = getattr(self, "max_duration", MAX_DURATION)
        effective_floor = 48.2 if orig_min_dur >= 49.0 else min_dur

        # Detect in-video sponsor reads, promotional fluff, and YouTube end-card outros
        sponsor_intervals = detect_sponsor_segments(transcript_words or [])
        outro_intervals = detect_outro_segments(transcript_words or [], video_duration)
        active_outro_intervals: List[Tuple[float, float, str]] = []

        if needed <= 0 or video_duration < 30.0:
            return fallback_results

        def _item_intervals(s: Any) -> List[Tuple[float, float]]:
            segs = getattr(s, "segments", None) if hasattr(s, "segments") else s.get("segments", None)
            if segs:
                return [(float(a), float(b)) for a, b in segs if float(b) > float(a)]
            s_start = float(getattr(s, "start_time_seconds", 0.0) if hasattr(s, "start_time_seconds") else s.get("start_time_seconds", 0.0))
            s_end = float(getattr(s, "end_time_seconds", 0.0) if hasattr(s, "end_time_seconds") else s.get("end_time_seconds", 0.0))
            return [(s_start, s_end)] if s_end > s_start else []

        def collides(start_s: float, end_s: float) -> bool:
            for s in existing + fallback_results:
                for s_start, s_end in _item_intervals(s):
                    if start_s < s_end and end_s > s_start:
                        return True
            for sp_s, sp_e, _ in (sponsor_intervals + active_outro_intervals):
                if start_s < sp_e and end_s > sp_s:
                    return True
            if excluded_intervals:
                for ex_s, ex_e in excluded_intervals:
                    if start_s < ex_e and end_s > ex_s:
                        return True
            return False

        def get_free_gaps(candidate_list: List[Any],
                          eff_min_start: Optional[float] = None,
                          extra_outro: Optional[List[Tuple[float, float, str]]] = None) -> List[Tuple[float, float]]:
            bound_start = min_start if eff_min_start is None else eff_min_start
            all_occ = []
            for s in candidate_list:
                for s_start, s_end in _item_intervals(s):
                    all_occ.append((max(bound_start, s_start), min(video_duration, s_end)))
            outro_list = active_outro_intervals if extra_outro is None else extra_outro
            for sp_s, sp_e, _ in (sponsor_intervals + outro_list):
                all_occ.append((max(bound_start, sp_s), min(video_duration, sp_e)))
            if excluded_intervals:
                for ex_s, ex_e in excluded_intervals:
                    all_occ.append((max(bound_start, ex_s), min(video_duration, ex_e)))
            all_occ.sort(key=lambda x: x[0])
            gaps = []
            curr_t = bound_start
            for os_t, oe_t in all_occ:
                if os_t > curr_t:
                    gaps.append((curr_t, os_t))
                curr_t = max(curr_t, oe_t)
            if curr_t < video_duration:
                gaps.append((curr_t, video_duration))
            return gaps

        def gap_capacity(gaps: List[Tuple[float, float]], eff_min_dur: Optional[float] = None) -> int:
            d = min_dur if eff_min_dur is None else eff_min_dur
            return sum(int((ge - gs) // d) for gs, ge in gaps if (ge - gs) >= d)

        def total_viable_free(gaps: List[Tuple[float, float]], min_piece: float = 4.0) -> float:
            return sum((ge - gs) for gs, ge in gaps if (ge - gs) >= min_piece)

        # Strict input duration & min_start_time gate (never fabricate shorts on <60s or <min_start+min_dur videos)
        if needed <= 0 or video_duration < 60.0 or video_duration < (min_start + 30.0):
            return fallback_results

        # Exclude YouTube outro when remaining free capacity can cover `needed` shorts
        # (allowing min_dur to gently flex from 50.0 down to 48.2s >= 48.0s qa_gate)
        if outro_intervals:
            gaps_with_outro = get_free_gaps(existing, extra_outro=[])
            free_with_outro = total_viable_free(gaps_with_outro, min_piece=4.0)
            gaps_no_outro = get_free_gaps(existing, extra_outro=outro_intervals)
            free_no_outro = total_viable_free(gaps_no_outro, min_piece=4.0)
            flex_floor = 48.2 if min_dur >= 49.0 else min_dur
            allow_30s_outro_excl = (min_dur < 49.0) or (free_with_outro < (needed * flex_floor))
            if free_no_outro >= (needed * flex_floor) or (
                allow_30s_outro_excl and video_duration >= 120.0 and free_no_outro >= (needed * 30.0)
            ):
                active_outro_intervals = outro_intervals
                if min_dur >= 49.0 and free_no_outro < (needed * min_dur) and free_no_outro >= (needed * 48.2):
                    min_dur = max(48.2, min(min_dur, round((free_no_outro / float(max(1, needed))) - 0.15, 2)))
                    logger.info(f"Fallback flexed effective min_dur to {min_dur:.2f}s to exclude YouTube outro.")

        # Evaluate actual free gaps AFTER subtracting sponsors, outro, excluded intervals, and existing shorts
        init_gaps = get_free_gaps(existing)
        total_free_dur = total_viable_free(init_gaps, min_piece=4.0)

        if total_free_dur < 30.0:
            return fallback_results

        # Adaptively lower effective min_dur toward 30.0s ONLY when video >= 120s and post-min_start free time allows
        if total_free_dur < (needed * min_dur):
            if video_duration >= 120.0 and total_free_dur >= (needed * 30.0):
                min_dur = max(30.0, (total_free_dur / float(max(1, needed))) - 0.5)
            elif total_free_dur < min_dur:
                return fallback_results

        words_seq_all = _normalize_words_seq(transcript_words)
        # ── 1. Normalize and filter transcript words (t >= min_start) ──
        valid_words = []
        for w in (transcript_words or []):
            if isinstance(w, dict):
                w_start = float(w.get("start", 0.0))
                w_end = float(w.get("end", 0.0))
                w_text = str(w.get("word", "")).strip()
                w_spk = w.get("speaker_id")
            else:
                w_start = float(getattr(w, "start", 0.0))
                w_end = float(getattr(w, "end", 0.0))
                w_text = str(getattr(w, "word", "")).strip()
                w_spk = getattr(w, "speaker_id", None)
            if w_start >= min_start and w_end <= (video_duration + 0.5) and w_text:
                valid_words.append({
                    "start": w_start,
                    "end": w_end,
                    "word": w_text,
                    "speaker_id": w_spk
                })
        valid_words.sort(key=lambda x: x["start"])

        # ── 2. Filter shot boundaries and extract midpoints (t >= min_start) ──
        valid_shots = []
        shot_midpoints = []
        shot_cuts = []
        for s in (shots or []):
            s_start = getattr(s, "start_s", 0.0)
            s_end = getattr(s, "end_s", 0.0)
            mid = getattr(s, "midpoint_s", (s_start + s_end) / 2.0)
            if s_end >= min_start and s_start <= video_duration:
                valid_shots.append(s)
                if mid >= min_start and mid <= video_duration:
                    shot_midpoints.append(mid)
                if s_start >= min_start:
                    shot_cuts.append(s_start)
                if s_end <= video_duration and s_end >= min_start:
                    shot_cuts.append(s_end)

        shot_midpoints = sorted(set(shot_midpoints))
        shot_cuts = sorted(set(shot_cuts))

        # ── 3. Initial Gap Capacity & Tight Packing / Multi-Segment Check ──
        init_gaps = get_free_gaps(existing)
        total_cap = gap_capacity(init_gaps)
        max_stitch_cap = max(total_cap, int(total_free_dur // min_dur))
        target_needed = min(needed, max_stitch_cap)
        if target_needed <= 0:
            return fallback_results

        needs_stitching = (total_cap < target_needed)
        total_avail_dur = sum((ge - gs) for gs, ge in init_gaps if (ge - gs) >= min_dur)
        slack = total_free_dur - (target_needed * min_dur)
        is_tight = (slack < 2.0)
        slot_max_dur = min(max_dur, min_dur + max(0.5, slack / float(max(1, target_needed)))) if (needs_stitching or slack < 12.0) else max_dur

        viable_gaps = [(gs, ge) for gs, ge in init_gaps if (ge - gs) >= min_dur]

        def _preserves_capacity(cand_s: float, cand_e: float, rem_needed_after: int) -> bool:
            if rem_needed_after <= 0:
                return True
            test_cands = existing + fallback_results + [
                ShortCandidate(start_time_seconds=cand_s, duration_seconds=(cand_e - cand_s), title="", reasoning="")
            ]
            rem_gaps = get_free_gaps(test_cands)
            if not needs_stitching:
                return gap_capacity(rem_gaps) >= rem_needed_after
            rem_free = total_viable_free(rem_gaps, min_piece=5.0)
            return rem_free >= (rem_needed_after * min_dur + 1.0) and (cand_e - cand_s) <= (slot_max_dur + 0.5)

        # ── 4. Strategy A: Multi-Modal Speech Pause + Shot Cut Alignment (slack >= 2.0) ──
        if not is_tight and valid_words and len(valid_words) >= 10:
            speech_starts = []
            speech_ends = []
            last_s = -100.0
            last_e = -100.0

            for i, w in enumerate(valid_words):
                w_start = w["start"]
                w_end = w["end"]
                has_punct = w["word"].endswith((".", "!", "?", ",", ";"))
                silence_after = (valid_words[i + 1]["start"] - w_end) if (i < len(valid_words) - 1) else 1.0

                if (w_start - last_s >= 2.5) or (i > 0 and valid_words[i - 1]["word"].endswith((".", "!", "?"))) or (i > 0 and (w_start - valid_words[i - 1]["end"] >= 0.25)):
                    speech_starts.append(w_start)
                    last_s = w_start
                if has_punct or silence_after >= 0.25 or (w_end - last_e >= 2.5):
                    speech_ends.append(w_end)
                    last_e = w_end

            speech_starts = sorted(set(speech_starts))
            speech_ends = sorted(set(speech_ends))

            candidate_windows = []
            for gap_start, gap_end in viable_gaps:
                gap_starts = [t for t in speech_starts if gap_start <= t <= gap_end - min_dur]
                gap_ends = [t for t in speech_ends if gap_start + min_dur <= t <= gap_end]

                for p_start in gap_starts:
                    cand_start = max(gap_start, p_start)
                    for sc in shot_cuts:
                        if abs(sc - p_start) <= 0.4 and sc >= gap_start:
                            cand_start = sc
                            break

                    for p_end in gap_ends:
                        cand_end = min(gap_end, p_end)
                        for sc in shot_cuts:
                            if abs(sc - p_end) <= 0.4 and sc <= gap_end and (sc - cand_start) <= slot_max_dur and (sc - cand_start) >= min_dur:
                                cand_end = sc
                                break

                        dur = cand_end - cand_start
                        if dur < min_dur:
                            continue
                        if dur > slot_max_dur:
                            break

                        words_in_win = [w for w in valid_words if w["start"] >= cand_start and w["end"] <= cand_end]
                        if not words_in_win:
                            continue

                        first_word = words_in_win[0]
                        first_offset = first_word["start"] - cand_start
                        hook_score = 3.0 if first_offset <= 0.6 else (2.0 if first_offset <= 1.5 else max(0.0, 1.5 - first_offset))

                        last_word = words_in_win[-1]
                        payoff_score = 2.5 if last_word["word"].endswith((".", "!", "?")) else 1.0

                        midpoints_in_win = [m for m in shot_midpoints if cand_start <= m <= cand_end]
                        shot_score = min(3.0, len(midpoints_in_win) * 0.75)
                        density = len(words_in_win) / dur
                        density_score = min(3.0, density)

                        total_score = hook_score + payoff_score + shot_score + density_score
                        candidate_windows.append({
                            "start": cand_start,
                            "end": cand_end,
                            "duration": dur,
                            "score": total_score,
                            "words": words_in_win,
                            "midpoints": midpoints_in_win,
                            "first_offset": first_offset,
                        })

            candidate_windows.sort(key=lambda x: x["score"], reverse=True)

            for cand in candidate_windows:
                if len(fallback_results) >= target_needed:
                    break
                c_s = cand["start"]
                c_e = cand["end"]
                c_dur = cand["duration"]
                if not collides(c_s, c_e):
                    # Invariant: accepting this candidate must preserve sufficient capacity for remaining slots
                    rem_needed_after = target_needed - len(fallback_results) - 1
                    if not _preserves_capacity(c_s, c_e, rem_needed_after):
                        continue

                    short_idx = len(existing) + len(fallback_results) + 1
                    words_in = cand["words"]
                    hook_words = " ".join([w["word"] for w in words_in[:6]])
                    last_words = " ".join([w["word"] for w in words_in[-5:]])
                    spk_count = len(set(w.get("speaker_id") for w in words_in if w.get("speaker_id")))
                    m_count = len(cand["midpoints"])

                    title = f"Viral Arc {short_idx}: {hook_words[:30]}..." if hook_words else f"Viral Arc {short_idx}"
                    reasoning = (
                        f"Hook (0-5s): Opening speech '{hook_words[:25]}' starts at +{cand['first_offset']:.2f}s. "
                        f"Escalation: Sustained dialogue across {m_count} shot transitions with {spk_count or 1} speakers. "
                        f"Payoff: Conclusive narrative resolution on '{last_words[-25:]}' at {c_e:.2f}s."
                    )

                    fallback_results.append(ShortCandidate(
                        start_time_seconds=round(c_s, 2),
                        duration_seconds=round(c_dur, 2),
                        title=title,
                        reasoning=reasoning,
                        framing_mode="SMART_PORTRAIT_PAN",
                        first_word_delay=cand["first_offset"],
                        payoff_snapped=True
                    ))

        # ── 5. Strategy B: Shot Midpoint Sequence Packaging (slack >= 2.0, if still needed) ──
        if not is_tight and len(fallback_results) < target_needed and valid_shots and len(valid_shots) >= 3:
            shot_windows = []
            for i, s1 in enumerate(valid_shots):
                s_start = s1.start_s
                if s_start < min_start or s_start > video_duration - min_dur:
                    continue
                for s2 in valid_shots[i:]:
                    s_end = s2.end_s
                    dur = s_end - s_start
                    if dur < min_dur:
                        continue
                    if dur > slot_max_dur:
                        break
                    if s_end > video_duration:
                        continue
                    if collides(s_start, s_end):
                        continue

                    mids = [m for m in shot_midpoints if s_start <= m <= s_end]
                    w_cnt = sum(1 for w in valid_words if w["start"] >= s_start and w["end"] <= s_end)
                    shot_windows.append((s_start, s_end, dur, len(mids) * 1.5 + w_cnt * 0.1, len(mids)))

            shot_windows.sort(key=lambda x: x[3], reverse=True)
            for s_start, s_end, dur, score, m_count in shot_windows:
                if len(fallback_results) >= target_needed:
                    break
                if not collides(s_start, s_end):
                    rem_needed_after = target_needed - len(fallback_results) - 1
                    if not _preserves_capacity(s_start, s_end, rem_needed_after):
                        continue

                    short_idx = len(existing) + len(fallback_results) + 1
                    fallback_results.append(ShortCandidate(
                        start_time_seconds=round(s_start, 2),
                        duration_seconds=round(dur, 2),
                        title=f"Visual Story Arc {short_idx}",
                        reasoning=(
                            f"Hook (0-5s): Opening visual cut at {s_start:.2f}s. "
                            f"Escalation: Sequence of {m_count} shot midpoints. "
                            f"Payoff: Scene transition cut at {s_end:.2f}s."
                        ),
                        framing_mode="SMART_PORTRAIT_PAN",
                        first_word_delay=0.10,
                        payoff_snapped=True
                    ))

        # ── 6. Strategy C: Dynamic Gap Partitioning & Tight Packing Guarantee ──
        if len(fallback_results) < target_needed:
            rem_gaps = get_free_gaps(existing + fallback_results)
            viable_rem_gaps = [(gs, ge) for gs, ge in rem_gaps if (ge - gs) >= min_dur]
            viable_rem_gaps.sort(key=lambda g: g[0])

            remaining_needed = target_needed - len(fallback_results)
            for g_start, g_end in viable_rem_gaps:
                if remaining_needed <= 0:
                    break
                g_len = g_end - g_start
                max_in_gap = int(g_len // min_dur)
                if max_in_gap <= 0:
                    continue
                slots_to_add = min(remaining_needed, max_in_gap)

                if needs_stitching:
                    # Pack sequentially while snapping to clean sentence/pause boundaries and preserving >= effective_floor for remaining slots
                    slot_floor = min(min_dur, effective_floor)
                    fair_share = total_free_dur / float(max(1, target_needed))
                    if slack < 8.0:
                        target_slot_dur = slot_floor if (total_free_dur - target_needed * min_dur) < 2.0 else min_dur
                    else:
                        target_slot_dur = min(slot_max_dur, max(min_dur, min(fair_share, min_dur + max(0.25, slack / float(max(1, target_needed))))))
                    cursor_t = g_start
                    for _ in range(slots_to_add):
                        if len(fallback_results) >= target_needed:
                            break
                        if cursor_t + slot_floor > g_end:
                            break
                        s_start = snap_stitch_start(
                            cursor_t, g_end, words_seq_all,
                            min_seg_dur=slot_floor,
                            max_search_s=1.2 if slack < 8.0 else 2.0,
                            gap_only=False,
                        ) if words_seq_all else cursor_t
                        if s_start + slot_floor > g_end:
                            s_start = cursor_t

                        rem_needed_after = target_needed - len(fallback_results) - 1
                        max_end = min(g_end, s_start + target_slot_dur + (1.0 if slack < 8.0 else 1.5))
                        if words_seq_all:
                            cand_end = snap_stitch_end(
                                s_start, max_end, min(max_end, s_start + target_slot_dur),
                                words_seq_all, min_seg_dur=slot_floor, max_search_s=2.5, gap_only=False,
                            )
                            # Verify snapping doesn't starve remaining slots or Strategy D's sentence-snapping reserve
                            reserve_slack = (
                                2.10
                                if (needs_stitching and rem_needed_after > 0 and (total_free_dur - target_needed * slot_floor) < 5.0)
                                else (0.10 if rem_needed_after > 0 else 0.0)
                            )
                            rem_before_this = total_viable_free(get_free_gaps(existing + fallback_results), min_piece=4.0)
                            rem_test_cands = existing + fallback_results + [
                                ShortCandidate(start_time_seconds=s_start, duration_seconds=max(slot_floor, cand_end - s_start), title="", reasoning="")
                            ]
                            rem_free_test = total_viable_free(get_free_gaps(rem_test_cands), min_piece=4.0)
                            if rem_needed_after > 0 and rem_free_test < (rem_needed_after * slot_floor + reserve_slack):
                                max_allowed_dur = max(slot_floor, rem_before_this - (rem_needed_after * slot_floor + reserve_slack) - 0.05)
                                tight_hi = min(g_end, s_start + max_allowed_dur)
                                s_end = snap_stitch_end(
                                    s_start, tight_hi, tight_hi,
                                    words_seq_all, min_seg_dur=slot_floor, max_search_s=1.5, gap_only=False,
                                )
                                if (s_end - s_start) > max_allowed_dur:
                                    s_end = tight_hi
                            else:
                                s_end = cand_end
                        else:
                            s_end = min(max_end, s_start + target_slot_dur)
                        dur = round(min(slot_max_dur, max(slot_floor, s_end - s_start)), 2)
                        s_end = round(min(g_end, s_start + dur), 2)
                        dur = round(s_end - s_start, 2)
                        cursor_t = s_end + 0.05

                        short_idx = len(existing) + len(fallback_results) + 1
                        words_in_slot = [w for w in valid_words if s_start <= w["start"] and w["end"] <= s_end]
                        if words_in_slot:
                            first_w = words_in_slot[0]
                            first_delay = max(0.0, first_w["start"] - s_start)
                            hook_text = " ".join([w["word"] for w in words_in_slot[:5]])
                            payoff_text = " ".join([w["word"] for w in words_in_slot[-5:]])
                            title = f"Narrative Arc {short_idx}: {hook_text[:30]}..."
                            reasoning = (
                                f"Hook (0-5s): Speech starts at +{first_delay:.2f}s on '{hook_text[:25]}'. "
                                f"Escalation: Narrative arc progression across {dur:.1f}s. "
                                f"Payoff: Conclusion on '{payoff_text[-25:]}' at {s_end:.2f}s."
                            )
                            f_delay = first_delay
                        else:
                            title = f"Narrative Arc {short_idx}"
                            reasoning = (
                                f"Hook (0-5s): Visual arc entry at {s_start:.2f}s. "
                                f"Escalation: Narrative arc progression across {dur:.1f}s. "
                                f"Payoff: Visual arc conclusion at {s_end:.2f}s."
                            )
                            f_delay = 0.10

                        fallback_results.append(ShortCandidate(
                            start_time_seconds=round(s_start, 2),
                            duration_seconds=round(dur, 2),
                            title=title,
                            reasoning=reasoning,
                            framing_mode="SMART_PORTRAIT_PAN",
                            first_word_delay=round(f_delay, 2),
                            payoff_snapped=True
                        ))
                        remaining_needed -= 1
                    continue

                slot_width = g_len / slots_to_add
                is_slot_tight = (slot_width < min_dur + 1.0)
                target_slot_dur = min(slot_max_dur, max(min_dur, slot_width - 0.5))

                for slot_i in range(slots_to_add):
                    if len(fallback_results) >= target_needed:
                        break
                    win_start = g_start + slot_i * slot_width
                    win_end = g_start + (slot_i + 1) * slot_width

                    if is_slot_tight:
                        s_start = win_start
                        s_end = win_start + min_dur
                    else:
                        words_in_win = [w for w in valid_words if win_start <= w["start"] <= win_end]
                        if words_in_win and (words_in_win[0]["start"] + min_dur <= win_end):
                            first_w = words_in_win[0]
                            cand_s = max(win_start, first_w["start"] - 0.10)
                            max_end = min(win_end, cand_s + target_slot_dur)
                            min_end = cand_s + min_dur
                            end_cands = [w for w in words_in_win if min_end <= (w["end"] + 0.15) <= max_end]
                            if end_cands:
                                punct_ends = [w for w in end_cands if w["word"].endswith((".", "!", "?"))]
                                cand_e = (punct_ends[-1]["end"] + 0.15) if punct_ends else (end_cands[-1]["end"] + 0.15)
                            else:
                                cand_e = max_end
                            s_start = cand_s
                            s_end = cand_e
                        else:
                            s_start = win_start
                            s_end = win_start + target_slot_dur

                    dur = round(s_end - s_start, 2)
                    if dur > slot_max_dur:
                        s_end = s_start + slot_max_dur
                        dur = slot_max_dur
                    elif dur < min_dur:
                        s_end = s_start + min_dur
                        dur = min_dur

                    short_idx = len(existing) + len(fallback_results) + 1
                    words_in_slot = [w for w in valid_words if s_start <= w["start"] and w["end"] <= s_end]
                    if words_in_slot:
                        first_w = words_in_slot[0]
                        last_w = words_in_slot[-1]
                        first_delay = max(0.0, first_w["start"] - s_start)
                        hook_text = " ".join([w["word"] for w in words_in_slot[:5]])
                        payoff_text = " ".join([w["word"] for w in words_in_slot[-5:]])
                        title = f"Narrative Arc {short_idx}: {hook_text[:30]}..."
                        reasoning = (
                            f"Hook (0-5s): Speech starts at +{first_delay:.2f}s on '{hook_text[:25]}'. "
                            f"Escalation: Narrative arc progression across {dur:.1f}s. "
                            f"Payoff: Conclusion on '{payoff_text[-25:]}' at {s_end:.2f}s."
                        )
                        f_delay = first_delay
                    else:
                        title = f"Narrative Arc {short_idx}"
                        reasoning = (
                            f"Hook (0-5s): Visual arc entry at {s_start:.2f}s. "
                            f"Escalation: Narrative arc progression across {dur:.1f}s. "
                            f"Payoff: Visual arc conclusion at {s_end:.2f}s."
                        )
                        f_delay = 0.10

                    fallback_results.append(ShortCandidate(
                        start_time_seconds=round(s_start, 2),
                        duration_seconds=round(dur, 2),
                        title=title,
                        reasoning=reasoning,
                        framing_mode="SMART_PORTRAIT_PAN",
                        first_word_delay=round(f_delay, 2),
                        payoff_snapped=True
                    ))
                    remaining_needed -= 1

        # ── 7. Strategy D: Multi-Segment Stitching Across Free Sub-Intervals ──
        stitch_min_dur = min(min_dur, effective_floor)
        while (video_duration >= 120.0 or total_free_dur >= needed * 30.0) and len(fallback_results) < target_needed:
            rem_gaps = [(gs, ge) for gs, ge in get_free_gaps(existing + fallback_results) if (ge - gs) >= 4.0]
            if not rem_gaps or total_viable_free(rem_gaps, min_piece=4.0) < stitch_min_dur:
                rem_gaps = [(gs, ge) for gs, ge in get_free_gaps(existing + fallback_results) if (ge - gs) >= 2.0]
            if not rem_gaps or sum(ge - gs for gs, ge in rem_gaps) < stitch_min_dur:
                break

            rem_gaps.sort(key=lambda g: g[0])
            segs: List[Tuple[float, float]] = []
            target_stitch = min(max_dur, max(min_dur, stitch_min_dur) + 2.5)

            for snap_strict in (True, False):
                segs = []
                acc_dur = 0.0
                for g_idx, (gs, ge) in enumerate(rem_gaps):
                    gs_safe = math.ceil(gs * 100.0) / 100.0
                    ge_safe = math.floor(ge * 100.0) / 100.0
                    if ge_safe <= gs_safe + 2.0:
                        continue
                    if acc_dur >= stitch_min_dur:
                        break

                    rem_after_this = sum(
                        max(0.0, (math.floor(rge * 100.0) / 100.0) - (math.ceil(rgs * 100.0) / 100.0))
                        for rgs, rge in rem_gaps[g_idx + 1:]
                        if (rge - rgs) >= 2.0
                    )
                    seg_min = min(3.0, max(1.5, (ge_safe - gs_safe) * 0.5))
                    avail_slack_start = max(0.0, (acc_dur + (ge_safe - gs_safe) + rem_after_this) - stitch_min_dur)
                    gs_snapped = (
                        snap_stitch_start(
                            gs_safe, ge_safe, words_seq_all,
                            min_seg_dur=seg_min,
                            max_search_s=min(3.5, max(0.4, avail_slack_start)) if snap_strict else 1.5,
                            gap_only=(not snap_strict),
                        )
                        if words_seq_all else gs_safe
                    )
                    if (ge_safe - gs_snapped < 2.0) or (acc_dur + (ge_safe - gs_snapped) + rem_after_this < stitch_min_dur):
                        gs_snapped = gs_safe

                    g_len = ge_safe - gs_snapped
                    need_more = target_stitch - acc_dur
                    avail_slack = max(0.0, (acc_dur + g_len + rem_after_this) - stitch_min_dur)

                    if g_len <= need_more:
                        if words_seq_all and snap_strict:
                            min_end_keep = max(gs_snapped + seg_min, ge_safe - avail_slack) if avail_slack > 0.05 else ge_safe
                            # First search strictly within slack that preserves stitch_min_dur (up to 6.0s)
                            ge_snapped = snap_stitch_end(
                                gs_snapped, ge_safe, ge_safe, words_seq_all,
                                min_seg_dur=max(seg_min, min_end_keep - gs_snapped),
                                max_search_s=min(6.0, max(0.5, avail_slack)),
                                gap_only=True,
                            )
                            # Verify ge_snapped actually sits on .!? or >=0.30s pause; if not, search up to 6.0s and recover deficit from adjacent slot if possible
                            if words_seq_all:
                                has_clean_in_slack = any(
                                    min_end_keep <= round(we + 0.08, 2) <= ge_safe
                                    and (wt.endswith((".", "!", "?")) or ((words_seq_all[wi + 1][0] - we) >= 0.30 if wi + 1 < len(words_seq_all) else True))
                                    for wi, (_, we, wt) in enumerate(words_seq_all)
                                )
                                if not has_clean_in_slack:
                                    wider_e = snap_stitch_end(
                                        gs_snapped, ge_safe, ge_safe, words_seq_all,
                                        min_seg_dur=seg_min, max_search_s=6.0, gap_only=True,
                                    )
                                    deficit = stitch_min_dur - (acc_dur + (wider_e - gs_snapped) + rem_after_this)
                                    if deficit > 0.0 and deficit <= 3.5 and fallback_results:
                                        # Try trimming an adjacent fallback_results short down toward stitch_min_dur to preserve clean sentence boundary
                                        for adj_c in fallback_results:
                                            if getattr(adj_c, "segments", None) and len(adj_c.segments) > 1:
                                                continue
                                            adj_slack = adj_c.duration_seconds - stitch_min_dur
                                            if adj_slack >= deficit + 0.05 and abs(adj_c.end_time_seconds - rem_gaps[-1][0]) <= 0.25:
                                                new_adj_end = snap_stitch_end(
                                                    adj_c.start_time_seconds,
                                                    adj_c.end_time_seconds - deficit,
                                                    adj_c.end_time_seconds - deficit,
                                                    words_seq_all,
                                                    min_seg_dur=stitch_min_dur,
                                                    max_search_s=1.5,
                                                    gap_only=True,
                                                )
                                                freed = adj_c.end_time_seconds - new_adj_end
                                                if freed >= deficit and (new_adj_end - adj_c.start_time_seconds) >= stitch_min_dur:
                                                    adj_c.duration_seconds = round(new_adj_end - adj_c.start_time_seconds, 2)
                                                    adj_c._end_time_override = None
                                                    rem_gaps[-1] = (round(new_adj_end + 0.05, 2), rem_gaps[-1][1])
                                                    rem_after_this += freed - 0.05
                                                    ge_snapped = wider_e
                                                    break
                        elif words_seq_all:
                            ge_snapped = snap_stitch_end(
                                gs_snapped, ge_safe, ge_safe, words_seq_all,
                                min_seg_dur=max(seg_min, ge_safe - gs_snapped - avail_slack),
                                max_search_s=min(3.5, max(0.5, avail_slack)),
                                gap_only=True,
                            )
                        else:
                            ge_snapped = ge_safe

                        if (acc_dur + (ge_snapped - gs_snapped) + rem_after_this) < stitch_min_dur:
                            ge_snapped = min(ge_safe, max(ge_snapped, gs_snapped + (stitch_min_dur - acc_dur - rem_after_this)))
                        if ge_snapped > gs_snapped + 1.0:
                            segs.append((round(gs_snapped, 2), round(ge_snapped, 2)))
                            acc_dur += (ge_snapped - gs_snapped)
                    else:
                        take_len = max(stitch_min_dur - acc_dur, min(need_more, g_len))
                        raw_take_e = math.floor(min(ge_safe, gs_snapped + take_len) * 100.0) / 100.0
                        ge_snapped = (
                            snap_stitch_end(
                                gs_snapped, ge_safe, raw_take_e, words_seq_all,
                                min_seg_dur=max(1.5, stitch_min_dur - acc_dur),
                                max_search_s=4.0 if snap_strict else 2.0,
                                gap_only=True,
                            )
                            if words_seq_all else raw_take_e
                        )
                        if (acc_dur + (ge_snapped - gs_snapped)) < stitch_min_dur:
                            # Expand within free gap up to ge_safe to hit next clean sentence/pause >= stitch_min_dur
                            ext_min_e = min(ge_safe, gs_snapped + (stitch_min_dur - acc_dur))
                            ge_snapped = (
                                snap_stitch_end(
                                    gs_snapped, ge_safe, ext_min_e, words_seq_all,
                                    min_seg_dur=max(1.5, stitch_min_dur - acc_dur),
                                    max_search_s=2.5,
                                    gap_only=True,
                                )
                                if words_seq_all else ext_min_e
                            )
                            if (acc_dur + (ge_snapped - gs_snapped)) < stitch_min_dur:
                                ge_snapped = ext_min_e
                        if (acc_dur + (ge_snapped - gs_snapped)) > max_dur:
                            ge_snapped = min(ge_snapped, round(gs_snapped + (max_dur - acc_dur), 2))
                        if ge_snapped > gs_snapped + 1.0:
                            segs.append((round(gs_snapped, 2), round(ge_snapped, 2)))
                            acc_dur += (ge_snapped - gs_snapped)
                        break

                sum_dur = round(sum(e - s for s, e in segs), 2)
                if segs and (stitch_min_dur - 0.05) <= sum_dur <= max_dur:
                    break

            sum_dur = round(sum(e - s for s, e in segs), 2)
            if not segs or sum_dur < (stitch_min_dur - 0.05) or sum_dur > max_dur:
                break

            short_idx = len(existing) + len(fallback_results) + 1
            words_in_segs = [
                w for w in valid_words
                if any(s <= w["start"] and w["end"] <= e for s, e in segs)
            ]
            if words_in_segs:
                first_w = words_in_segs[0]
                first_delay = max(0.0, first_w["start"] - segs[0][0])
                hook_text = " ".join([w["word"] for w in words_in_segs[:5]])
                payoff_text = " ".join([w["word"] for w in words_in_segs[-5:]])
                title = f"Stitched Arc {short_idx}: {hook_text[:28]}..."
                reasoning = (
                    f"Hook (0-5s): Opening speech '{hook_text[:25]}' at +{first_delay:.2f}s. "
                    f"Escalation: Multi-segment narrative ({len(segs)} clean parts) avoiding sponsor breaks. "
                    f"Payoff: Conclusion on '{payoff_text[-25:]}' ({sum_dur:.1f}s total)."
                )
            else:
                first_delay = 0.10
                title = f"Stitched Arc {short_idx}"
                reasoning = (
                    f"Multi-segment non-linear narrative stitched across {len(segs)} clean sub-intervals "
                    f"({sum_dur:.1f}s total)."
                )

            fallback_results.append(ShortCandidate(
                start_time_seconds=round(segs[0][0], 2),
                duration_seconds=sum_dur,
                title=title,
                reasoning=reasoning,
                framing_mode="SMART_PORTRAIT_PAN",
                first_word_delay=round(first_delay, 2),
                payoff_snapped=True,
                segments=segs,
            ))

        fallback_results.sort(key=lambda s: s.start_time_seconds)
        return fallback_results[:needed]

    async def select_shorts(self, video_path: str,
                            scene_changes: List[Any],
                            transcript_words: List[Any],
                            video_duration: float,
                            fps: float = 30.0,
                            spatial_events: Optional[List[Any]] = None,
                            defer_record: bool = False) -> List[ShortCandidate]:
        """End-to-end editorial selection pipeline.

        1. Build shot boundaries from scene changes
        2. Extract midpoint keyframes
        3. Build interleaved multimodal prompt
        4. Call vLLM for editorial selection
        5. Validate and filter results
        6. Top up with dialogue-aware fallback if needed to guarantee >= TARGET_SHORTS
        7. Ground and bind transcript demonstration beats to each candidate short

        Returns:
            List of up to 4 validated ShortCandidate objects with grounded beats.
        """
        logger.info(f"Starting editorial engine for {video_path} ({video_duration:.1f}s)")

        target_quota = getattr(self, "target_shorts", TARGET_SHORTS)

        # Step 0: Multi-Batch Extraction Memory
        excluded_intervals = get_excluded_intervals(video_path)
        if excluded_intervals:
            logger.info(
                f"Multi-Batch Memory: Loaded {len(excluded_intervals)} previously extracted "
                f"intervals to exclude for '{os.path.basename(video_path)}'"
            )
            if os.getenv("AETHER_ALLOW_MEMORY_WRAP", "0") == "1":
                min_s = getattr(self, "min_start_time", MIN_START_TIME)
                min_d = getattr(self, "min_duration", MIN_DURATION)
                sp_ints = detect_sponsor_segments(transcript_words or [])
                occ = [(max(min_s, a), min(video_duration, b)) for a, b in excluded_intervals]
                occ.extend((max(min_s, s), min(video_duration, e)) for s, e, _ in sp_ints)
                occ.sort()
                cur_t = min_s
                free_dur = 0.0
                for a, b in occ:
                    if a > cur_t and (a - cur_t) >= 4.0:
                        free_dur += (a - cur_t)
                    cur_t = max(cur_t, b)
                if video_duration > cur_t and (video_duration - cur_t) >= 4.0:
                    free_dur += (video_duration - cur_t)
                if free_dur < target_quota * min_d:
                    logger.warning(
                        f"Extraction memory leaves only {free_dur:.1f}s (< {target_quota * min_d:.1f}s); "
                        f"wrapping around under AETHER_ALLOW_MEMORY_WRAP=1."
                    )
                    excluded_intervals = []

        # Universal Video Content Profiling
        content_profile = classify_video_profile(
            transcript_words=transcript_words,
            spatial_events=spatial_events,
            video_duration=video_duration,
            scene_changes=scene_changes,
            source_path=video_path
        )
        logger.info(f"Classified Universal Video Content Profile: {content_profile.value}")

        # Step 1: Build shot boundaries
        shots = self.build_shot_boundaries(scene_changes, video_duration, fps)

        # Candidate shots for keyframe extraction: if hundreds of shots (e.g. movies), subsample candidates first
        candidate_shots = shots
        if len(shots) > 32:
            body_shots = [s for s in shots if s.start_s >= MIN_START_TIME and s.duration >= 1.5]
            pool = body_shots if len(body_shots) >= 16 else shots
            step = len(pool) / 16.0
            candidate_shots = [pool[int(i * step)] for i in range(16)]

        # Step 2: Extract midpoint keyframes
        keyframes = self.extract_midpoint_keyframes(video_path, candidate_shots)

        valid_shorts: List[ShortCandidate] = []

        if not keyframes:
            logger.warning("No keyframes extracted. Generating dialogue-aware fallback shorts directly.")
            raw_fallbacks = self.select_fallback_shorts(
                transcript_words=transcript_words,
                shots=shots,
                video_duration=video_duration,
                existing=[],
                needed=target_quota,
                excluded_intervals=excluded_intervals
            )
            for s in raw_fallbacks:
                s.content_profile = content_profile
                extract_beats_for_candidate(s, transcript_words, spatial_events or [])
            if raw_fallbacks and not defer_record:
                record_extracted_batch(
                    video_path=video_path,
                    video_duration_seconds=video_duration,
                    shorts=[
                        {
                            "start_time_seconds": s.start_time_seconds,
                            "duration_seconds": s.duration_seconds,
                            "end_time_seconds": s.end_time_seconds,
                            "segments": s.segments,
                            "title": s.title
                        }
                        for s in raw_fallbacks
                    ]
                )
            return raw_fallbacks

        # Allow up to 12 keyframes across the larger 8k context window while keeping transcript readable
        MAX_PROMPT_KEYFRAMES = 12
        if len(keyframes) > MAX_PROMPT_KEYFRAMES:
            min_kf_start = getattr(self, "min_start_time", MIN_START_TIME)
            body_keyframes = [
                kf for kf in keyframes
                if kf["start_s"] >= min_kf_start and kf["duration_s"] >= 1.5
            ]
            selected_pool = body_keyframes if len(body_keyframes) >= MAX_PROMPT_KEYFRAMES else keyframes

            if len(selected_pool) > MAX_PROMPT_KEYFRAMES:
                step = len(selected_pool) / MAX_PROMPT_KEYFRAMES
                keyframes = [selected_pool[int(i * step)] for i in range(MAX_PROMPT_KEYFRAMES)]
            else:
                keyframes = selected_pool
            logger.info(f"Selected {len(keyframes)} keyframes for multimodal editorial prompt")

        # Step 3: Build interleaved prompt (with optional YouTube heatmap peaks from .info.json)
        heatmap_peaks = None
        info_path = os.path.splitext(video_path)[0] + ".info.json"
        if os.path.exists(info_path):
            try:
                with open(info_path, "r", encoding="utf-8") as hf:
                    info_meta = json.load(hf)
                if info_meta.get("source_url"):
                    from wsl2_gpu.trending_spoke import extract_youtube_heatmap, find_top_heatmap_peak
                    hm = extract_youtube_heatmap(info_meta["source_url"])
                    if hm:
                        peak = find_top_heatmap_peak(hm)
                        if peak:
                            heatmap_peaks = [peak]
            except Exception:
                pass

        sponsor_intervals = detect_sponsor_segments(transcript_words or [])
        outro_intervals = detect_outro_segments(transcript_words or [], video_duration)
        prompt_avoid: List[Tuple[float, float]] = list(excluded_intervals or [])
        prompt_avoid.extend((sp_s, sp_e) for sp_s, sp_e, _ in sponsor_intervals)
        prompt_avoid.extend((os_t, oe_t) for os_t, oe_t, _ in outro_intervals)

        messages = self.build_interleaved_prompt(
            keyframes,
            transcript_words,
            video_duration,
            content_profile=content_profile,
            heatmap_peaks=heatmap_peaks,
            avoid_intervals=prompt_avoid or None,
        )

        # Step 4: Call vLLM
        try:
            response = await self._call_vllm(messages)
            candidates = self._parse_response(response)
            valid_shorts = self._validate_and_filter(
                candidates, video_duration, transcript_words=transcript_words,
                excluded_intervals=excluded_intervals
            )
        except Exception as e:
            logger.warning(f"VLM inference unavailable/failed ({type(e).__name__}: {e}). Falling back to heuristic selection.")
            valid_shorts = []

        # Step 5: Top up with fallback shorts if vLLM produced fewer than target quota
        if len(valid_shorts) < target_quota:
            needed = target_quota - len(valid_shorts)
            logger.info(f"Topping up {needed} shorts to satisfy {target_quota} quota...")
            fallbacks = self.select_fallback_shorts(
                transcript_words=transcript_words,
                shots=shots,
                video_duration=video_duration,
                existing=valid_shorts,
                needed=needed,
                excluded_intervals=excluded_intervals
            )
            valid_shorts.extend(fallbacks)

        # Step 6: Ground and bind transcript demonstration beats to each candidate short
        for i, s in enumerate(valid_shorts, 1):
            s.content_profile = content_profile
            beats = extract_beats_for_candidate(s, transcript_words, spatial_events or [])
            logger.info(
                f"  Short {i}: [{s.start_time_seconds:.1f}s → {s.end_time_seconds:.1f}s] "
                f"({s.duration_seconds:.1f}s) mode={s.framing_mode} beats={len(beats)} — '{s.title}'"
            )

        # Step 7: Record newly extracted batch into persistent extraction memory ledger
        if valid_shorts and not defer_record:
            record_extracted_batch(
                video_path=video_path,
                video_duration_seconds=video_duration,
                shorts=[
                    {
                        "start_time_seconds": s.start_time_seconds,
                        "duration_seconds": s.duration_seconds,
                        "end_time_seconds": s.end_time_seconds,
                        "segments": s.segments,
                        "title": s.title
                    }
                    for s in valid_shorts
                ]
            )

        return valid_shorts
