"""
Engagement Evaluator & Pre-Export Visual Engagement Self-Correction Loop (R3, R4)

Evaluates visual retention dynamics before final export:
1. Pacing Violation Detection:
   - Flags MONOTONOUS_FACE_LOCK when any continuous single crop exceeds 7.0s during demonstration beats.
2. Topic Alignment Calculation:
   - Verifies topic_in_viewport_ratio >= 0.85 during beats marked with PRODUCT_SHOWCASE,
     SCREEN_DEMONSTRATION, or HANDS_ON_ACTION.
   - Flags MISSING_TOPIC_CLOSEUP or OFF_TARGET_CROP if below threshold.
3. Composite Engagement Score Calculation:
   - overall_engagement_score = 0.40 * pacing_score + 0.35 * topic_alignment_score + 0.25 * cut_diversity_score.
4. Autonomous Self-Correction Engine:
   - Splits monotonous segments (> 7.0s) into alternating cuts:
     * Inserts 3.0s FULL_FRAME_TOPIC_CLOSEUP (or DUAL_PANE_SPLIT_SCREEN if both speaker and topic are present).
     * Restores FULL_FRAME_SPEAKER_TIGHT.
     * Generates updated VideoSegment list, relative editorial_cuts timestamps, and focal_targets.
     * Sets self_correction_applied = True and populates remedial_actions.
"""

import os
import math
import logging
from typing import List, Tuple, Optional, Dict, Any

from shared.schemas import (
    CutLayoutMode,
    SplitScreenConfig,
    TranscriptBeat,
    SemanticTopicCategory,
    VisualGroundingTarget,
    EngagementEvaluationReport,
    PacingViolationType,
    RemedialAction,
    VideoSegment,
    ClipManifest,
    ShortCandidate,
)

logger = logging.getLogger("EngagementEvaluator")

# ─── Constants ───────────────────────────────────────────────────────────────

MAX_CONTINUOUS_CROP_THRESHOLD: float = 7.0
TOPIC_ALIGNMENT_THRESHOLD: float = 0.85
OVERALL_ENGAGEMENT_THRESHOLD: float = 0.75
DEFAULT_TOPIC_CROP_DURATION: float = 3.0

DEMO_CATEGORIES = frozenset({
    SemanticTopicCategory.PRODUCT_SHOWCASE,
    SemanticTopicCategory.SCREEN_DEMONSTRATION,
    SemanticTopicCategory.HANDS_ON_ACTION,
    "PRODUCT_SHOWCASE",
    "SCREEN_DEMONSTRATION",
    "HANDS_ON_ACTION",
    "PRODUCT",
    "SCREEN",
    "ACTION",
    "DEMONSTRATION",
})

SPEAKER_LABELS = frozenset({
    "person", "face", "head", "upper_body", "speaker", "human", "torso", "upper_torso", "body"
})

ITEM_LABELS = frozenset({
    "laptop", "cell phone", "bottle", "cup", "book", "remote", "scissors", "knife",
    "spoon", "fork", "mouse", "keyboard", "monitor", "tv", "screen", "display",
    "tablet", "toothbrush", "product", "hardware_component"
})

CLUTTER_LABELS = frozenset({
    "cup", "bottle", "wine glass", "fork", "knife", "spoon",
    "toothbrush", "bowl", "vase", "chair", "couch", "potted plant",
    "dining table", "book", "clock", "backpack", "handbag", "suitcase", "tie"
})

SCREEN_UI_KEYWORDS = (
    "screen", "monitor", "desktop", "browser", "windows", "app", "ui",
    "display", "notepad", "dialog", "webpage", "website", "article",
    "press release", "spec", "specs", "chart", "slide", "map", "menu", "tooltip"
)


def _bbox_iou(b1: Optional[Tuple[float, ...]], b2: Optional[Tuple[float, ...]]) -> float:
    if not b1 or not b2 or len(b1) < 4 or len(b2) < 4:
        return 0.0
    x1_a, y1_a = float(b1[0]) - float(b1[2]) / 2.0, float(b1[1]) - float(b1[3]) / 2.0
    x2_a, y2_a = float(b1[0]) + float(b1[2]) / 2.0, float(b1[1]) + float(b1[3]) / 2.0
    x1_b, y1_b = float(b2[0]) - float(b2[2]) / 2.0, float(b2[1]) - float(b2[3]) / 2.0
    x2_b, y2_b = float(b2[0]) + float(b2[2]) / 2.0, float(b2[1]) + float(b2[3]) / 2.0
    ix1, iy1 = max(x1_a, x1_b), max(y1_a, y1_b)
    ix2, iy2 = min(x2_a, x2_b), min(y2_a, y2_b)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, float(b1[2]) * float(b1[3]))
    area_b = max(1e-6, float(b2[2]) * float(b2[3]))
    return inter / (area_a + area_b - inter)


# ═════════════════════════════════════════════════════════════════════════════
# ENGAGEMENT EVALUATOR CLASS
# ═════════════════════════════════════════════════════════════════════════════

class EngagementEvaluator:
    """Evaluates visual pacing, topic alignment, and retention dynamics, and applies
    autonomous self-correction prior to final video rendering.
    """

    def __init__(
        self,
        pacing_threshold: float = MAX_CONTINUOUS_CROP_THRESHOLD,
        alignment_threshold: float = TOPIC_ALIGNMENT_THRESHOLD,
        score_threshold: float = OVERALL_ENGAGEMENT_THRESHOLD,
        target_crop_duration: float = DEFAULT_TOPIC_CROP_DURATION,
        content_profile: Optional[Any] = None,
        src_width: float = 1920.0,
        src_height: float = 1080.0,
    ):
        self.pacing_threshold = pacing_threshold
        self.alignment_threshold = alignment_threshold
        self.score_threshold = score_threshold
        self.target_crop_duration = target_crop_duration
        self.content_profile = content_profile
        self.src_width = float(src_width) if src_width and src_width > 0 else 1920.0
        self.src_height = float(src_height) if src_height and src_height > 0 else 1080.0

    # ─── Pacing Violation Detection ──────────────────────────────────────────

    def detect_pacing_violations(
        self,
        segments: List[VideoSegment],
        beats: List[Any],
        clip_start_s: float = 0.0,
    ) -> Tuple[bool, float, List[PacingViolationType]]:
        """Detects whether any continuous single crop exceeds 7.0s during demonstration beats.

        Returns:
            Tuple[pacing_passed, max_continuous_single_crop_duration, detected_violations]
        """
        demo_beats = [b for b in beats if self._is_demo_beat(b)]
        violations: List[PacingViolationType] = []

        if not demo_beats:
            max_crop = max((s.segment_end - s.segment_start for s in segments), default=0.0)
            return True, max_crop, violations

        max_demo_crop = 0.0
        has_monotonous_lock = False

        for b in demo_beats:
            b_s = float(self._get_beat_attr(b, "start_time", 0.0))
            b_e = float(self._get_beat_attr(b, "end_time", 0.0))
            for s in segments:
                ov_start = max(s.segment_start, b_s)
                ov_end = min(s.segment_end, b_e)
                ov_dur = ov_end - ov_start
                if ov_dur > 0.0:
                    canon_mode = self._canonical_mode(s.layout_mode)
                    seg_dur = s.segment_end - s.segment_start

                    if canon_mode == CutLayoutMode.FULL_FRAME_SPEAKER_TIGHT:
                        crop_len = max(seg_dur, ov_dur)
                        if crop_len > max_demo_crop:
                            max_demo_crop = crop_len
                        if seg_dur > self.pacing_threshold or ov_dur > self.pacing_threshold:
                            has_monotonous_lock = True
                    else:
                        if ov_dur > max_demo_crop:
                            max_demo_crop = ov_dur

        if max_demo_crop == 0.0:
            max_demo_crop = max((s.segment_end - s.segment_start for s in segments), default=0.0)

        if has_monotonous_lock:
            violations.append(PacingViolationType.MONOTONOUS_FACE_LOCK)
            return False, max_demo_crop, violations

        effective_crop = min(max_demo_crop, self.pacing_threshold) if not has_monotonous_lock else max_demo_crop
        return True, effective_crop, violations

    # ─── Topic Alignment Calculation ────────────────────────────────────────

    def calculate_topic_alignment(
        self,
        segments: List[VideoSegment],
        beats: List[Any],
        spatial_events: List[Any],
        clip_start_s: float = 0.0,
    ) -> Tuple[float, bool, List[PacingViolationType]]:
        """Calculates topic_in_viewport_ratio across demonstration beats.

        Verifies topic_in_viewport_ratio >= 0.85 during beats marked with
        PRODUCT_SHOWCASE, SCREEN_DEMONSTRATION, or HANDS_ON_ACTION.
        Flags MISSING_TOPIC_CLOSEUP or OFF_TARGET_CROP if below threshold.

        Returns:
            Tuple[topic_in_viewport_ratio, topic_grounding_passed, violations]
        """
        demo_beats = [b for b in beats if self._is_demo_beat(b)]
        if not demo_beats:
            return 1.0, True, []

        total_demo_duration = sum(
            max(0.0, float(self._get_beat_attr(b, "end_time", 0.0)) - float(self._get_beat_attr(b, "start_time", 0.0)))
            for b in demo_beats
        )
        if total_demo_duration <= 0.0:
            return 1.0, True, []

        aligned_duration = 0.0
        off_target_detected = False

        for b in demo_beats:
            b_s = float(self._get_beat_attr(b, "start_time", 0.0))
            b_e = float(self._get_beat_attr(b, "end_time", 0.0))
            vg = self._get_beat_attr(b, "visual_grounding", None)

            for s in segments:
                ov_s = max(s.segment_start, b_s)
                ov_e = min(s.segment_end, b_e)
                if ov_e > ov_s:
                    dur = ov_e - ov_s
                    canon_mode = self._canonical_mode(s.layout_mode)
                    if canon_mode in (CutLayoutMode.CINEMATIC_3ZONE_916, CutLayoutMode.SQUARE_REACTION_11):
                        aligned_duration += dur
                        continue
                    is_topic_mode = (
                        canon_mode in (
                            CutLayoutMode.FULL_FRAME_TOPIC_CLOSEUP,
                            CutLayoutMode.DUAL_PANE_SPLIT_SCREEN
                        ) or
                        str(getattr(s, "focal_target", "")).upper() in (
                            "FOCAL_DISPLAY", "HELD_OBJECT", "ACTION_SCENE",
                            "FULL_FRAME_TOPIC_CLOSEUP", "TOPIC_FOCAL"
                        )
                    )

                    if is_topic_mode:
                        # Check coordinate distance to verify crop is on target
                        on_target = True
                        if s.grounded_target is not None and vg is not None:
                            s_bbox = getattr(s.grounded_target, "primary_bbox", None)
                            b_bbox = getattr(vg, "primary_bbox", None) if not isinstance(vg, dict) else vg.get("primary_bbox")
                            if s_bbox and b_bbox:
                                dist = math.hypot(s_bbox[0] - b_bbox[0], s_bbox[1] - b_bbox[1])
                                if dist > 0.45:
                                    off_target_detected = True
                                    on_target = False
                        if on_target:
                            aligned_duration += dur

        ratio = min(1.0, max(0.0, aligned_duration / total_demo_duration))
        violations: List[PacingViolationType] = []

        if off_target_detected:
            violations.append(PacingViolationType.OFF_TARGET_CROP)

        if ratio >= self.alignment_threshold:
            passed = True
        else:
            passed = False
            if not off_target_detected:
                violations.append(PacingViolationType.MISSING_TOPIC_CLOSEUP)

        return round(ratio, 4), passed, violations

    # ─── Composite Engagement Score Calculation ─────────────────────────────

    def compute_cut_diversity_score(self, segments: List[VideoSegment], total_duration: float) -> float:
        """Calculates cut diversity score based on number of cuts and layout mode variety."""
        if total_duration < 7.0:
            return 1.0

        num_segments = len(segments)
        unique_modes = set(self._canonical_mode(s.layout_mode) for s in segments)

        if num_segments <= 1:
            cut_score = 0.20
        else:
            cut_score = min(1.0, 0.20 + 0.25 * (num_segments - 1))

        mode_score = 1.0 if len(unique_modes) >= 2 else 0.40
        return min(1.0, max(0.0, 0.60 * cut_score + 0.40 * mode_score))

    def compute_composite_score(
        self,
        pacing_score: float,
        topic_alignment_score: float,
        cut_diversity_score: float,
    ) -> float:
        """Composite engagement score:
        overall_engagement_score = 0.40 * pacing_score + 0.35 * topic_alignment_score + 0.25 * cut_diversity_score
        """
        p_c = min(1.0, max(0.0, pacing_score))
        t_c = min(1.0, max(0.0, topic_alignment_score))
        d_c = min(1.0, max(0.0, cut_diversity_score))

        score = 0.40 * p_c + 0.35 * t_c + 0.25 * d_c
        return round(min(1.0, max(0.0, score)), 4)

    # ─── Autonomous Self-Correction Loop ────────────────────────────────────

    def evaluate_and_correct(
        self,
        short_dict_or_candidate: Any,
        words: List[Any],
        spatial_events: List[Any],
        transcript_beats: Optional[List[Any]] = None,
        total_duration: Optional[float] = None,
        content_profile: Optional[Any] = None,
        src_width: Optional[float] = None,
        src_height: Optional[float] = None,
    ) -> Tuple[
        EngagementEvaluationReport,
        List[VideoSegment],
        List[float],
        List[Tuple[float, float, str, Optional[Tuple[float, float, float, float]]]]
    ]:
        """Evaluates manifest engagement, detects pacing and topic violations,
        and autonomously self-corrects segments when score < 0.75 or violations exist.

        Returns:
            Tuple[report, corrected_segments, editorial_cuts, focal_targets]
        """
        eff_w = float(
            src_width
            or (short_dict_or_candidate.get("video_width") if isinstance(short_dict_or_candidate, dict) else getattr(short_dict_or_candidate, "video_width", None))
            or getattr(self, "src_width", 1920.0)
        )
        eff_h = float(
            src_height
            or (short_dict_or_candidate.get("video_height") if isinstance(short_dict_or_candidate, dict) else getattr(short_dict_or_candidate, "video_height", None))
            or getattr(self, "src_height", 1080.0)
        )
        self._active_crop_w_norm = (eff_h * (9.0 / 16.0)) / max(1.0, eff_w)
        active_prof = (
            content_profile or
            getattr(self, "content_profile", None) or
            (short_dict_or_candidate.get("content_profile") if isinstance(short_dict_or_candidate, dict) else getattr(short_dict_or_candidate, "content_profile", None)) or
            os.getenv("AETHER_CONTENT_PROFILE", "")
        )
        is_stage_performance = False
        is_podcast = False
        if active_prof:
            prof_str = str(getattr(active_prof, "value", active_prof)).upper()
            if "STAGE_PERFORMANCE" in prof_str:
                is_stage_performance = True
            elif "PODCAST" in prof_str or "CONVERSATIONAL" in prof_str:
                is_podcast = True
        start_t, end_t, dur, short_id, raw_segs, raw_beats = self._parse_short_input(
            short_dict_or_candidate, total_duration
        )

        beats = transcript_beats if transcript_beats is not None else (raw_beats or [])
        relevant_beats = [b for b in beats if self._beat_overlaps(b, start_t, end_t)]

        framing = short_dict_or_candidate.get("framing_mode", "FULL_FRAME_SPEAKER_TIGHT") if isinstance(short_dict_or_candidate, dict) else getattr(short_dict_or_candidate, "framing_mode", "FULL_FRAME_SPEAKER_TIGHT")
        canonical_framing = self._canonical_mode(framing)

        if raw_segs:
            segments = []
            for s in raw_segs:
                if isinstance(s, dict):
                    segments.append(VideoSegment(
                        segment_start=float(s.get("segment_start", start_t)),
                        segment_end=float(s.get("segment_end", end_t)),
                        target_track_id=int(s.get("target_track_id", 0)),
                        layout_mode=self._canonical_mode(s.get("layout_mode", canonical_framing)),
                        focal_target=s.get("focal_target", "SPEAKER_PRIMARY"),
                        grounded_target=s.get("grounded_target", None),
                        split_screen_config=s.get("split_screen_config", None),
                        beat_id=s.get("beat_id", None)
                    ))
                elif isinstance(s, (tuple, list)) and len(s) >= 2:
                    s_start = float(s[0])
                    s_end = float(s[1])
                    if s_end > s_start:
                        segments.append(VideoSegment(
                            segment_start=s_start,
                            segment_end=s_end,
                            target_track_id=0,
                            layout_mode=canonical_framing,
                            focal_target="SPEAKER_PRIMARY",
                        ))
                else:
                    segments.append(VideoSegment(
                        segment_start=s.segment_start,
                        segment_end=s.segment_end,
                        target_track_id=s.target_track_id,
                        layout_mode=self._canonical_mode(s.layout_mode),
                        focal_target=getattr(s, "focal_target", "SPEAKER_PRIMARY"),
                        grounded_target=getattr(s, "grounded_target", None),
                        split_screen_config=getattr(s, "split_screen_config", None),
                        beat_id=getattr(s, "beat_id", None)
                    ))
            if not segments:
                segments = [
                    VideoSegment(
                        segment_start=start_t,
                        segment_end=end_t,
                        layout_mode=canonical_framing,
                        focal_target="SPEAKER_PRIMARY"
                    )
                ]
        else:
            segments = [
                VideoSegment(
                    segment_start=start_t,
                    segment_end=end_t,
                    layout_mode=canonical_framing,
                    focal_target="SPEAKER_PRIMARY"
                )
            ]

        # Initial assessment
        pacing_passed, max_crop, pacing_violations = self.detect_pacing_violations(
            segments, relevant_beats, start_t
        )
        topic_ratio, topic_passed, topic_violations = self.calculate_topic_alignment(
            segments, relevant_beats, spatial_events, start_t
        )
        diversity_score = self.compute_cut_diversity_score(segments, dur)
        pacing_score = 1.0 if pacing_passed else max(0.0, min(1.0, self.pacing_threshold / max(0.1, max_crop)))
        initial_score = self.compute_composite_score(pacing_score, topic_ratio, diversity_score)

        initial_violations = list(dict.fromkeys(pacing_violations + topic_violations))

        # Check if already compliant
        if initial_score >= self.score_threshold and len(initial_violations) == 0:
            report = EngagementEvaluationReport(
                short_id=short_id,
                overall_engagement_score=initial_score,
                multi_cut_pacing_passed=pacing_passed,
                topic_grounding_passed=topic_passed,
                max_continuous_single_crop_duration=round(max_crop, 2),
                topic_in_viewport_ratio=round(topic_ratio, 4),
                detected_violations=[],
                remedial_actions=[],
                self_correction_applied=False,
            )
            editorial_cuts = self._compute_editorial_cuts(segments, start_t, is_podcast=is_podcast)
            focal_targets = self._compute_focal_targets(segments, start_t, relevant_beats, spatial_events)
            return report, segments, editorial_cuts, focal_targets

        # Preserve explicit 3-Zone / 1:1 Square modes: full widescreen / balanced framing is already active
        if segments and all(
            self._canonical_mode(s.layout_mode) in (CutLayoutMode.CINEMATIC_3ZONE_916, CutLayoutMode.SQUARE_REACTION_11)
            for s in segments
        ):
            report = EngagementEvaluationReport(
                short_id=short_id,
                overall_engagement_score=initial_score,
                multi_cut_pacing_passed=pacing_passed,
                topic_grounding_passed=topic_passed,
                max_continuous_single_crop_duration=round(max_crop, 2),
                topic_in_viewport_ratio=round(topic_ratio, 4),
                detected_violations=[],
                remedial_actions=[],
                self_correction_applied=False,
            )
            editorial_cuts = self._compute_editorial_cuts(segments, start_t, is_podcast=is_podcast)
            focal_targets = self._compute_focal_targets(segments, start_t, relevant_beats, spatial_events)
            return report, segments, editorial_cuts, focal_targets

        # Apply Self-Correction
        demo_beats = [b for b in relevant_beats if self._is_demo_beat(b)]
        remedial_actions: List[RemedialAction] = []

        if not demo_beats:
            # Smart Visual Grounding: Check if any relevant beat has visual topic/item detections or screen/UI keywords
            synth_demo_beats = []
            for b in relevant_beats:
                b_s = float(self._get_beat_attr(b, "start_time", 0.0))
                b_e = float(self._get_beat_attr(b, "end_time", 0.0))
                b_sum = str(self._get_beat_attr(b, "summary", "")).lower()
                has_spk, has_top, s_bbox, t_bbox = self._detect_elements_in_window(
                    b_s, b_e, b, spatial_events, start_t, end_t
                )
                if has_top or (not has_spk and any(kw in b_sum for kw in SCREEN_UI_KEYWORDS)):
                    synth_demo_beats.append(b)
            if synth_demo_beats:
                demo_beats = synth_demo_beats

        if not demo_beats:
            corrected_segments = segments
        else:
            corrected_segments = self._split_monotonous_segments(
                segments=segments,
                demo_beats=demo_beats,
                spatial_events=spatial_events,
                remedial_actions=remedial_actions,
                clip_start=start_t,
                clip_end=end_t,
                is_stage_performance=is_stage_performance,
            )

        # Post-correction evaluation
        post_pacing_passed, post_max_crop, post_pacing_viols = self.detect_pacing_violations(
            corrected_segments, relevant_beats, start_t
        )
        post_topic_ratio, post_topic_passed, post_topic_viols = self.calculate_topic_alignment(
            corrected_segments, relevant_beats, spatial_events, start_t
        )
        post_diversity = self.compute_cut_diversity_score(corrected_segments, dur)
        post_pacing_score = 1.0 if post_pacing_passed else max(0.0, min(1.0, self.pacing_threshold / max(0.1, post_max_crop)))
        post_overall = self.compute_composite_score(post_pacing_score, post_topic_ratio, post_diversity)

        did_mutate = len(remedial_actions) > 0 or (len(corrected_segments) != len(segments))
        report = EngagementEvaluationReport(
            short_id=short_id,
            overall_engagement_score=post_overall,
            multi_cut_pacing_passed=post_pacing_passed,
            topic_grounding_passed=post_topic_passed,
            max_continuous_single_crop_duration=round(post_max_crop, 2),
            topic_in_viewport_ratio=round(post_topic_ratio, 4),
            detected_violations=initial_violations,
            remedial_actions=remedial_actions,
            self_correction_applied=did_mutate,
        )

        editorial_cuts = self._compute_editorial_cuts(corrected_segments, start_t, is_podcast=is_podcast)
        focal_targets = self._compute_focal_targets(corrected_segments, start_t, relevant_beats, spatial_events)

        logger.info(
            f"Autonomous Self-Correction applied for {short_id}: "
            f"score={post_overall:.2f}, actions={len(remedial_actions)}, "
            f"segments={len(corrected_segments)}, cuts={len(editorial_cuts)}"
        )

        return report, corrected_segments, editorial_cuts, focal_targets

    # ─── Internal Helpers ────────────────────────────────────────────────────

    def _split_monotonous_segments(
        self,
        segments: List[VideoSegment],
        demo_beats: List[Any],
        spatial_events: List[Any],
        remedial_actions: List[RemedialAction],
        clip_start: float,
        clip_end: float,
        is_stage_performance: bool = False,
    ) -> List[VideoSegment]:
        """Splits monotonous segments (> 7.0s) into alternating cuts, inserting
        a 3.0s FULL_FRAME_TOPIC_CLOSEUP or DUAL_PANE_SPLIT_SCREEN and restoring
        FULL_FRAME_SPEAKER_TIGHT.
        Strictly prohibits split-screen for STAGE_PERFORMANCE (stand-up comedy, monologues).
        """
        out_segments: List[VideoSegment] = []
        sorted_beats = sorted(demo_beats, key=lambda b: float(self._get_beat_attr(b, "start_time", 0.0)))

        for seg_idx, seg in enumerate(segments):
            seg_s = max(clip_start, seg.segment_start)
            seg_e = min(clip_end, seg.segment_end)
            seg_dur = seg_e - seg_s

            if seg_dur <= 0.0:
                continue

            overlapping_beats = [
                b for b in sorted_beats
                if max(seg_s, float(self._get_beat_attr(b, "start_time", 0.0))) <
                   min(seg_e, float(self._get_beat_attr(b, "end_time", 0.0)))
            ]

            if not overlapping_beats or seg_dur < self.pacing_threshold:
                out_segments.append(seg)
                continue

            cur_time = seg_s
            for b in overlapping_beats:
                b_start = max(seg_s, cur_time, float(self._get_beat_attr(b, "start_time", 0.0)))
                b_end = min(seg_e, float(self._get_beat_attr(b, "end_time", 0.0)))
                b_dur = b_end - b_start
                b_id = str(self._get_beat_attr(b, "beat_id", "beat"))
                b_cat = self._get_beat_attr(b, "topic_category", "DEMONSTRATION")
                b_summary = str(self._get_beat_attr(b, "summary", ""))
                vg = self._get_beat_attr(b, "visual_grounding", None)

                if b_dur <= 0.0:
                    continue

                has_speaker, has_topic, spk_bbox, topic_bbox = self._detect_elements_in_window(
                    b_start, b_end, b, spatial_events, clip_start, clip_end
                )
                win_meta = getattr(self, "_last_window_meta", {})
                topic_conf = float(win_meta.get("topic_conf", 0.95))
                has_frontal_face = bool(win_meta.get("has_frontal_face", has_speaker))
                force_canvas_fit = bool(win_meta.get("force_canvas_fit", False))
                top_lbl = str(win_meta.get("topic_lbl", "")).lower().strip()
                top_action = win_meta.get("topic_action", None)
                vg_invalid_for_split = bool(win_meta.get("vg_invalid_for_split", False))
                topic_w_norm = float(topic_bbox[2]) if len(topic_bbox) >= 3 else 0.0
                topic_h_norm = float(topic_bbox[3]) if len(topic_bbox) >= 4 else 0.0
                topic_cx_norm = float(topic_bbox[0]) if len(topic_bbox) >= 1 else 0.5
                topic_x_min = topic_cx_norm - topic_w_norm / 2.0
                topic_x_max = topic_cx_norm + topic_w_norm / 2.0
                spk_cx_norm = float(spk_bbox[0]) if len(spk_bbox) >= 1 else 0.5
                crop_w_norm = getattr(
                    self,
                    "_active_crop_w_norm",
                    (self.src_height * (9.0 / 16.0)) / max(1.0, self.src_width),
                )

                # Verify genuine horizontal/2D separation matching compositor's 0.35 threshold
                # and require localized (<0.70 x 0.70) high-confidence non-clutter topic
                min_split_conf = 0.65 if (top_lbl in ("tv", "monitor", "display", "screen") and top_action != "held_product") else 0.58
                bbox_distance = math.hypot(spk_bbox[0] - topic_bbox[0], spk_bbox[1] - topic_bbox[1])
                dx_sep = abs(spk_bbox[0] - topic_bbox[0])
                iou_spk_topic = _bbox_iou(spk_bbox, topic_bbox)

                vg_target_type = getattr(vg, "target_type", "") if not isinstance(vg, dict) else vg.get("target_type", "")
                is_screen = (
                    vg_target_type == "SCREEN"
                    or b_cat in ("SCREEN_DEMONSTRATION", "DEMONSTRATION")
                    or any(kw in b_summary.lower() for kw in SCREEN_UI_KEYWORDS)
                )
                is_edge_clipped_screen = (
                    (is_screen or top_lbl in ("tv", "monitor", "display", "screen", "laptop"))
                    and topic_w_norm < 0.60
                    and (topic_x_min <= 0.015 or topic_x_max >= 0.985)
                )
                is_low_conf_ungrounded = (topic_conf < 0.55)
                is_wide_for_crop = (topic_w_norm > crop_w_norm * 1.05)
                is_opening_edge_split = (
                    (b_start - clip_start) < 1.5
                    and has_speaker
                    and (spk_cx_norm > 0.85 or spk_cx_norm < 0.15)
                    and (has_topic or is_screen)
                )

                is_distinct_topic = (
                    has_topic
                    and not force_canvas_fit
                    and not is_stage_performance
                    and (not has_speaker or (bbox_distance >= 0.30 and iou_spk_topic < 0.20))
                )
                can_split_screen = (
                    has_speaker
                    and has_frontal_face
                    and is_distinct_topic
                    and not vg_invalid_for_split
                    and not is_edge_clipped_screen
                    and not is_low_conf_ungrounded
                    and not is_opening_edge_split
                    and topic_w_norm < 0.70
                    and topic_h_norm < 0.70
                    and topic_conf >= min_split_conf
                    and dx_sep >= 0.35
                    and iou_spk_topic < 0.20
                    and not is_stage_performance
                )

                # Selective split-screen accent: prevent continuous overuse across whole clip
                recent_split_count = sum(1 for seg in out_segments[-3:] if getattr(seg, 'layout_mode', '') == CutLayoutMode.DUAL_PANE_SPLIT_SCREEN)

                if is_stage_performance:
                    # STRICT PROHIBITION: Stand-up comedy / solo stage performance must NEVER split screen.
                    # Comedians pacing on stage remain in FULL_FRAME_SPEAKER_TIGHT or CINEMATIC_3ZONE_916.
                    mode = CutLayoutMode.FULL_FRAME_SPEAKER_TIGHT
                    cfg = None
                    action_type = "SPLIT_SEGMENT"
                    seg_focal_target = "SPEAKER_PRIMARY"
                elif (
                    force_canvas_fit
                    or is_opening_edge_split
                    or is_edge_clipped_screen
                    or (is_low_conf_ungrounded and (is_screen or is_wide_for_crop or not has_speaker or not has_frontal_face or b_cat in ("SCREEN_DEMONSTRATION", "HANDS_ON_ACTION")))
                ):
                    mode = CutLayoutMode.CANVAS_GRAPHIC_FIT
                    cfg = None
                    action_type = "INSERT_GRAPHIC_FIT"
                    seg_focal_target = "FOCAL_DISPLAY"
                elif not has_speaker and (has_topic or is_screen):
                    if is_screen or is_wide_for_crop or is_low_conf_ungrounded:
                        mode = CutLayoutMode.CANVAS_GRAPHIC_FIT
                        cfg = None
                        action_type = "INSERT_GRAPHIC_FIT"
                        seg_focal_target = "FOCAL_DISPLAY"
                    else:
                        mode = CutLayoutMode.FULL_FRAME_TOPIC_CLOSEUP
                        cfg = None
                        action_type = "INSERT_TOPIC_CLOSEUP"
                        seg_focal_target = "HELD_OBJECT"
                elif can_split_screen and recent_split_count < 1:
                    mode = CutLayoutMode.DUAL_PANE_SPLIT_SCREEN
                    cfg = SplitScreenConfig(
                        top_pane_target="SPEAKER",
                        bottom_pane_target="TOPIC",
                        split_ratio=0.50,
                        divider_width_px=4,
                        divider_accent_hex="#CCFF00",
                        divider_glow_radius=6,
                        corner_radius_px=16,
                        shadow_blur_px=10,
                    )
                    action_type = "SWITCH_TO_SPLIT_SCREEN"
                    seg_focal_target = "ACTION_SCENE"
                elif is_distinct_topic:
                    # Check whether target object/screen is too wide for 9:16 crop (> crop_w * 1.05) or low-confidence
                    is_wide_topic = is_screen or is_wide_for_crop or is_low_conf_ungrounded or is_edge_clipped_screen
                    if is_wide_topic:
                        mode = CutLayoutMode.CANVAS_GRAPHIC_FIT
                        cfg = None
                        action_type = "INSERT_GRAPHIC_FIT"
                        seg_focal_target = "FOCAL_DISPLAY"
                    else:
                        # Focus directly on product/screen full-frame in complete 9:16 vertical ratio (zero letterbox)
                        mode = CutLayoutMode.FULL_FRAME_TOPIC_CLOSEUP
                        cfg = None
                        action_type = "INSERT_TOPIC_CLOSEUP"
                        seg_focal_target = "HELD_OBJECT"
                else:
                    mode = CutLayoutMode.FULL_FRAME_SPEAKER_TIGHT
                    cfg = None
                    action_type = "SPLIT_SEGMENT"
                    seg_focal_target = "SPEAKER_PRIMARY"

                # 1. Restore SPEAKER_TIGHT before demonstration cut if gap exists
                if b_start > cur_time:
                    pre_dur = b_start - cur_time
                    if pre_dur >= 1.2:
                        out_segments.append(VideoSegment(
                            segment_start=cur_time,
                            segment_end=b_start,
                            layout_mode=CutLayoutMode.FULL_FRAME_SPEAKER_TIGHT,
                            focal_target="SPEAKER_PRIMARY"
                        ))
                    else:
                        b_start = cur_time

                # 2. Insert topic/split-screen cut(s)
                if b_dur <= 7.0:
                    cut_dur = b_dur
                    cut_start = b_start
                    cut_end = cut_start + cut_dur

                    grounded_tgt = VisualGroundingTarget(
                        target_type="SCREEN" if (is_screen or mode == CutLayoutMode.CANVAS_GRAPHIC_FIT) else ("PRODUCT" if mode == CutLayoutMode.FULL_FRAME_TOPIC_CLOSEUP else ("ACTION_SCENE" if mode == CutLayoutMode.DUAL_PANE_SPLIT_SCREEN else "SPEAKER")),
                        primary_bbox=topic_bbox if is_distinct_topic else spk_bbox,
                        secondary_bbox=spk_bbox if mode == CutLayoutMode.DUAL_PANE_SPLIT_SCREEN else None,
                        confidence=round(min(1.0, max(0.0, topic_conf if is_distinct_topic else 0.95)), 3)
                    )
                    topic_seg = VideoSegment(
                        segment_start=cut_start,
                        segment_end=cut_end,
                        layout_mode=mode,
                        focal_target=seg_focal_target,
                        grounded_target=grounded_tgt,
                        split_screen_config=cfg,
                        beat_id=b_id
                    )
                    out_segments.append(topic_seg)

                    remedial_actions.append(RemedialAction(
                        segment_index=len(out_segments) - 1,
                        action_type=action_type,
                        target_coordinates=topic_bbox,
                        reason=f"Split monotonous face-lock to showcase {b_cat}: {b_summary}"
                    ))
                    cur_time = cut_end
                else:
                    # For extended demonstrations (>7.0s), split into alternating cuts (<=3.5s each)
                    # to maintain dynamic viral pacing without exceeding the 7.0s continuous single crop threshold
                    cur_demo_t = b_start
                    toggle_topic = True
                    step_dur = 3.5
                    while cur_demo_t < b_end:
                        nxt_t = min(cur_demo_t + step_dur, b_end)
                        if (b_end - nxt_t) < 1.5:
                            nxt_t = b_end

                        if toggle_topic:
                            grounded_tgt = VisualGroundingTarget(
                                target_type="SCREEN" if (is_screen or mode == CutLayoutMode.CANVAS_GRAPHIC_FIT) else ("PRODUCT" if mode == CutLayoutMode.FULL_FRAME_TOPIC_CLOSEUP else ("ACTION_SCENE" if mode == CutLayoutMode.DUAL_PANE_SPLIT_SCREEN else "SPEAKER")),
                                primary_bbox=topic_bbox if is_distinct_topic else spk_bbox,
                                secondary_bbox=spk_bbox if mode == CutLayoutMode.DUAL_PANE_SPLIT_SCREEN else None,
                                confidence=round(min(1.0, max(0.0, topic_conf if is_distinct_topic else 0.95)), 3)
                            )
                            topic_seg = VideoSegment(
                                segment_start=cur_demo_t,
                                segment_end=nxt_t,
                                layout_mode=mode,
                                focal_target=seg_focal_target,
                                grounded_target=grounded_tgt,
                                split_screen_config=cfg,
                                beat_id=b_id
                            )
                            out_segments.append(topic_seg)
                            remedial_actions.append(RemedialAction(
                                segment_index=len(out_segments) - 1,
                                action_type=action_type,
                                target_coordinates=topic_bbox,
                                reason=f"Showcase {b_cat}: {b_summary}"
                            ))
                        else:
                            if can_split_screen:
                                # When both speaker and topic exist with verified distance, alternate with split-screen
                                split_cfg = cfg or SplitScreenConfig(
                                    top_pane_target="SPEAKER",
                                    bottom_pane_target="TOPIC",
                                    split_ratio=0.50,
                                    divider_width_px=4,
                                    divider_accent_hex="#CCFF00",
                                    divider_glow_radius=6,
                                    corner_radius_px=16,
                                    shadow_blur_px=10,
                                )
                                alt_seg = VideoSegment(
                                    segment_start=cur_demo_t,
                                    segment_end=nxt_t,
                                    layout_mode=CutLayoutMode.DUAL_PANE_SPLIT_SCREEN,
                                    focal_target="ACTION_SCENE",
                                    grounded_target=VisualGroundingTarget(
                                        target_type="ACTION_SCENE",
                                        primary_bbox=topic_bbox,
                                        secondary_bbox=spk_bbox,
                                        confidence=round(min(1.0, max(0.0, topic_conf)), 3)
                                    ),
                                    split_screen_config=split_cfg,
                                    beat_id=b_id
                                )
                                out_segments.append(alt_seg)
                                remedial_actions.append(RemedialAction(
                                    segment_index=len(out_segments) - 1,
                                    action_type="SWITCH_TO_SPLIT_SCREEN",
                                    target_coordinates=topic_bbox,
                                    reason=f"Split screen pacing to sustain {b_cat}"
                                ))
                            elif not has_speaker:
                                # When no speaker is present in shot, use dynamic topic angle
                                alt_seg = VideoSegment(
                                    segment_start=cur_demo_t,
                                    segment_end=nxt_t,
                                    layout_mode=mode,
                                    focal_target="ACTION_SCENE",
                                    grounded_target=grounded_tgt,
                                    beat_id=b_id
                                )
                                out_segments.append(alt_seg)
                            else:
                                spk_seg = VideoSegment(
                                    segment_start=cur_demo_t,
                                    segment_end=nxt_t,
                                    layout_mode=CutLayoutMode.FULL_FRAME_SPEAKER_TIGHT,
                                    focal_target="SPEAKER_PRIMARY",
                                    beat_id=b_id
                                )
                                out_segments.append(spk_seg)
                                remedial_actions.append(RemedialAction(
                                    segment_index=len(out_segments) - 1,
                                    action_type="SPLIT_SEGMENT",
                                    target_coordinates=spk_bbox,
                                    reason=f"Pacing cut back to speaker during {b_cat}"
                                ))

                        toggle_topic = not toggle_topic
                        cur_demo_t = nxt_t
                    cur_time = b_end

            # 3. Restore SPEAKER_TIGHT after all demonstration cuts
            if cur_time < seg_e:
                post_dur = seg_e - cur_time
                if post_dur >= 1.2:
                    out_segments.append(VideoSegment(
                        segment_start=cur_time,
                        segment_end=seg_e,
                        layout_mode=CutLayoutMode.FULL_FRAME_SPEAKER_TIGHT,
                        focal_target="SPEAKER_PRIMARY"
                    ))
                elif out_segments:
                    out_segments[-1].segment_end = seg_e

        merged_segments = self._merge_micro_segments(out_segments if out_segments else segments, min_duration=1.5)
        return merged_segments

    def _merge_micro_segments(self, segments: List[VideoSegment], min_duration: float = 1.5) -> List[VideoSegment]:
        """Merges any micro-segments (< min_duration) and collapses consecutive
        segments sharing the same layout mode to prevent jarring split-second visual flashes.
        """
        if not segments:
            return []

        # Pass 1: Collapse consecutive identical layout modes
        collapsed: List[VideoSegment] = []
        for s in segments:
            if not collapsed:
                collapsed.append(s)
            else:
                prev = collapsed[-1]
                if prev.layout_mode == s.layout_mode and prev.focal_target == s.focal_target:
                    prev.segment_end = s.segment_end
                else:
                    collapsed.append(s)

        if len(collapsed) <= 1:
            return collapsed

        # Pass 2: Merge micro-segments shorter than min_duration
        merged: List[VideoSegment] = []
        for s in collapsed:
            seg_dur = s.segment_end - s.segment_start
            if not merged:
                merged.append(s)
            elif seg_dur < min_duration:
                # Absorb into previous segment
                merged[-1].segment_end = s.segment_end
            else:
                merged.append(s)

        # Pass 3: Final pass to collapse consecutive identical modes after absorption
        final_segs: List[VideoSegment] = []
        for s in merged:
            if not final_segs:
                final_segs.append(s)
            else:
                prev = final_segs[-1]
                if prev.layout_mode == s.layout_mode and prev.focal_target == s.focal_target:
                    prev.segment_end = s.segment_end
                else:
                    final_segs.append(s)

        return final_segs

    def _detect_elements_in_window(
        self,
        t_start: float,
        t_end: float,
        beat: Any,
        spatial_events: List[Any],
        clip_start: float = 0.0,
        clip_end: float = 0.0,
    ) -> Tuple[bool, bool, Tuple[float, float, float, float], Tuple[float, float, float, float]]:
        """Determines whether active speaker and topic/object are co-present in the window."""
        has_speaker = False
        has_topic = False
        speaker_bbox = (0.30, 0.35, 0.25, 0.30)
        topic_bbox = (0.75, 0.65, 0.30, 0.25)

        beat_summary = str(self._get_beat_attr(beat, "summary", "")).lower()
        beat_entities = self._get_beat_attr(beat, "entities", []) or []
        vg_is_clutter = False
        for ent in beat_entities:
            ename = str(ent.get("entity_name", "") if isinstance(ent, dict) else getattr(ent, "entity_name", "")).lower().strip()
            if ename in CLUTTER_LABELS and ename not in beat_summary and not (ename == "cup" and "mug" in beat_summary):
                vg_is_clutter = True
                break

        vg = self._get_beat_attr(beat, "visual_grounding", None)
        vg_target_type = getattr(vg, "target_type", "") if not isinstance(vg, dict) else vg.get("target_type", "")
        vg_conf = 0.95
        vg_is_low_fullframe = False
        if vg is not None:
            vg_conf = float(getattr(vg, "confidence", 0.95) if not isinstance(vg, dict) else vg.get("confidence", 0.95))
            vg_bbox = getattr(vg, "primary_bbox", (0.75, 0.65, 0.30, 0.25)) if not isinstance(vg, dict) else tuple(vg.get("primary_bbox", (0.75, 0.65, 0.30, 0.25)))
            vg_bw = float(vg_bbox[2]) if len(vg_bbox) >= 3 else 0.0
            vg_bh = float(vg_bbox[3]) if len(vg_bbox) >= 4 else 0.0
            vg_is_low_fullframe = (vg_conf < 0.50) or (vg_bw >= 0.75 and vg_bh >= 0.75 and vg_conf < 0.60)
            if vg_target_type != "SPEAKER" and not vg_is_clutter and not vg_is_low_fullframe:
                has_topic = True
                topic_bbox = vg_bbox
            sec = getattr(vg, "secondary_bbox", None) if not isinstance(vg, dict) else vg.get("secondary_bbox", None)
            if sec is not None:
                speaker_bbox = tuple(sec)
                if not spatial_events and vg_target_type == "SPEAKER":
                    has_speaker = True

        clip_dur = (clip_end - clip_start) if clip_end > clip_start else 1000.0

        human_verified = False
        has_frontal_face = False
        has_strict_face = False
        topic_verified = False
        force_canvas_fit = False
        best_spk_conf = -1.0
        best_top_conf = -1.0
        best_top_lbl = ""
        best_top_action = None

        win_events: List[Tuple[str, Tuple[float, ...], float, Any, Any]] = []
        wide_events: List[Tuple[str, Tuple[float, ...], float, Any, Any]] = []
        for pe in spatial_events:
            if isinstance(pe, dict):
                ts = float(pe.get("timestamp", 0.0))
                lbl = str(pe.get("label", "")).lower().strip()
                bbox = tuple(pe.get("bbox", (0.5, 0.5, 0.3, 0.3)))
                conf = float(pe.get("confidence", 0.0))
                action_lbl = pe.get("action_label", None)
                kpts = pe.get("keypoints", [])
            else:
                ts = float(getattr(pe, "timestamp", 0.0))
                lbl = str(getattr(pe, "label", "")).lower().strip()
                bbox = tuple(getattr(pe, "bbox", (0.5, 0.5, 0.3, 0.3)))
                conf = float(getattr(pe, "confidence", 0.0))
                action_lbl = getattr(pe, "action_label", None)
                kpts = getattr(pe, "keypoints", [])

            abs_ts = (ts + clip_start) if (clip_start > 0.0 and ts <= clip_dur and ts < clip_start) else ts
            cx_n = float(bbox[0]) if len(bbox) >= 1 else 0.5
            has_face_kp_ev = bool(
                kpts and len(kpts) >= 5
                and any(len(kp) >= 2 and (len(kp) < 3 or kp[2] >= 0.20) and (abs(kp[0]) > 1e-4 or abs(kp[1]) > 1e-4) for kp in kpts[:5])
            )
            is_edge_sliver = (cx_n < 0.05 or cx_n > 0.95) and conf < 0.60 and not (lbl in SPEAKER_LABELS and has_face_kp_ev)
            min_ev_conf = 0.35 if (lbl in SPEAKER_LABELS and has_face_kp_ev) else 0.45
            if conf >= min_ev_conf and not is_edge_sliver:
                if t_start - 0.15 <= abs_ts <= t_end + 0.15:
                    win_events.append((lbl, bbox, conf, action_lbl, kpts))
                elif t_start - 0.5 <= abs_ts <= t_end + 0.5:
                    wide_events.append((lbl, bbox, conf, action_lbl, kpts))
        if not win_events:
            win_events = wide_events

        # Pass 1: Verify active speaker with frontal face / pose keypoint guard
        for lbl, bbox, conf, _action_lbl, kpts in win_events:
            if lbl in ("face", "head", "face_detection"):
                has_frontal_face = True
                has_strict_face = True
                if conf > best_spk_conf:
                    human_verified = True
                    has_speaker = True
                    speaker_bbox = bbox
                    best_spk_conf = conf
            elif lbl in SPEAKER_LABELS:
                is_back_turned = False
                person_has_face_kp = False
                if kpts and len(kpts) >= 5:
                    valid_face_kp = [kp for kp in kpts[:5] if len(kp) >= 2 and (len(kp) < 3 or kp[2] >= 0.20)]
                    if valid_face_kp:
                        person_has_face_kp = True
                    else:
                        is_back_turned = True
                if is_back_turned and conf < 0.60:
                    continue
                if person_has_face_kp:
                    has_frontal_face = True
                    has_strict_face = True
                elif not kpts and conf >= 0.50:
                    has_frontal_face = True
                if conf > best_spk_conf and not is_back_turned:
                    human_verified = True
                    has_speaker = True
                    speaker_bbox = bbox
                    best_spk_conf = conf

        # Pass 2: Verify non-clutter, localized topic objects
        for lbl, bbox, conf, action_lbl, _kpts in win_events:
            is_explicit_clutter = (
                lbl in CLUTTER_LABELS
                and action_lbl == "held_product"
                and (lbl in beat_summary or (lbl == "cup" and "mug" in beat_summary))
            )
            if lbl in CLUTTER_LABELS and not is_explicit_clutter:
                continue
            if lbl in ITEM_LABELS and lbl not in ("synthetic_wrist_roi", "demonstration_action"):
                cy_n = float(bbox[1]) if len(bbox) >= 2 else 0.5
                bw_n = float(bbox[2]) if len(bbox) >= 3 else 0.3
                bh_n = float(bbox[3]) if len(bbox) >= 4 else 0.3
                # Reject small bottom-edge keyboard/mouse false positives when no strict face is verified
                if not has_strict_face and lbl in ("keyboard", "mouse") and cy_n > 0.80 and bw_n < 0.25:
                    force_canvas_fit = True
                    continue
                # Reject near-full-frame low-confidence noise
                if bw_n >= 0.75 and bh_n >= 0.75 and conf < 0.50:
                    continue
                if conf > best_top_conf:
                    topic_verified = True
                    has_topic = True
                    topic_bbox = bbox
                    best_top_conf = conf
                    best_top_lbl = lbl
                    best_top_action = action_lbl

        if spatial_events:
            if not human_verified:
                has_speaker = False
            if not topic_verified:
                has_topic = False

        # Ensure topic and speaker are physically distinct and not part of the same human body/cheek
        if has_speaker and has_topic:
            dist = math.hypot(speaker_bbox[0] - topic_bbox[0], speaker_bbox[1] - topic_bbox[1])
            dx = abs(speaker_bbox[0] - topic_bbox[0])
            dy = abs(speaker_bbox[1] - topic_bbox[1])
            if dist < 0.35 or (dx < 0.18 and dy < 0.40) or _bbox_iou(speaker_bbox, topic_bbox) >= 0.20:
                has_topic = False

        eff_top_conf = best_top_conf if best_top_conf >= 0.0 else (vg_conf if has_topic else 0.0)
        self._last_window_meta = {
            "topic_conf": eff_top_conf,
            "has_frontal_face": has_frontal_face,
            "force_canvas_fit": force_canvas_fit,
            "topic_lbl": best_top_lbl,
            "topic_action": best_top_action,
            "vg_invalid_for_split": vg_is_low_fullframe,
        }
        return has_speaker, has_topic, speaker_bbox, topic_bbox

    def _compute_editorial_cuts(self, segments: List[VideoSegment], clip_start: float, is_podcast: bool = False) -> List[float]:
        """Calculates relative editorial cut timestamps in seconds from short start.

        For CONVERSATIONAL_PODCAST, applies an anticipatory 0.6s lead-in (J-Cut) so the
        camera cuts to the listener/next speaker slightly before their dialogue starts.
        """
        if len(segments) <= 1:
            return []
        cuts = []
        lead_in = 0.60 if is_podcast else 0.0
        for s in segments[1:]:
            rel_t = max(0.0, (s.segment_start - clip_start) - lead_in)
            cuts.append(round(rel_t, 3))
        return cuts

    def _compute_focal_targets(
        self,
        segments: List[VideoSegment],
        clip_start: float,
        beats: List[Any],
        spatial_events: List[Any],
    ) -> List[Tuple[float, float, str, Optional[Tuple[float, float, float, float]]]]:
        """Generates focal target intervals matching the solve_trajectory contract:
        (rel_start_s, rel_end_s, target_type, bbox)
        """
        targets = []
        for s in segments:
            rel_s = max(0.0, s.segment_start - clip_start)
            rel_e = max(rel_s, s.segment_end - clip_start)
            mode = self._canonical_mode(s.layout_mode)

            raw_mode_val = str(getattr(s.layout_mode, "value", s.layout_mode)).upper()
            if raw_mode_val == "CANVAS_GRAPHIC_FIT" or str(getattr(s, "focal_target", "")).upper() == "FOCAL_DISPLAY":
                ft_type = "FOCAL_DISPLAY"
                bbox = s.grounded_target.primary_bbox if s.grounded_target else (0.5, 0.5, 0.6, 0.6)
            elif mode == CutLayoutMode.DUAL_PANE_SPLIT_SCREEN:
                ft_type = "DUAL_PANE_SPLIT_SCREEN"
                bbox = s.grounded_target.primary_bbox if s.grounded_target else (0.5, 0.5, 0.3, 0.3)
            elif mode == CutLayoutMode.FULL_FRAME_TOPIC_CLOSEUP:
                ft_type = "FULL_FRAME_TOPIC_CLOSEUP"
                bbox = s.grounded_target.primary_bbox if s.grounded_target else (0.5, 0.5, 0.3, 0.3)
            else:
                ft_type = "SPEAKER_PRIMARY"
                bbox = None

            targets.append((round(rel_s, 3), round(rel_e, 3), ft_type, bbox))
        return targets

    def _parse_short_input(
        self,
        input_val: Any,
        total_duration: Optional[float],
    ) -> Tuple[float, float, float, str, Optional[List[Any]], Optional[List[Any]]]:
        if isinstance(input_val, dict):
            start_t = float(input_val.get("start_time_seconds", 0.0))
            if "end_time_seconds" in input_val:
                end_t = float(input_val["end_time_seconds"])
                dur = end_t - start_t
            else:
                dur = float(input_val.get("duration_seconds", 35.0))
                end_t = start_t + dur
            short_id = str(input_val.get("short_id", "short_candidate"))
            raw_segs = input_val.get("segments", None)
            raw_beats = input_val.get("beats", None)
        elif isinstance(input_val, ClipManifest):
            start_t = float(input_val.segments[0].segment_start) if input_val.segments else 0.0
            end_t = float(input_val.segments[-1].segment_end) if input_val.segments else (start_t + 35.0)
            dur = end_t - start_t
            short_id = input_val.short_id
            raw_segs = input_val.segments
            raw_beats = None
        else:  # ShortCandidate or similar
            start_t = float(getattr(input_val, "start_time_seconds", 0.0))
            dur = float(getattr(input_val, "duration_seconds", 35.0))
            end_t = start_t + dur
            short_id = str(getattr(input_val, "short_id", getattr(input_val, "title", "short_candidate")))
            raw_segs = getattr(input_val, "segments", None)
            raw_beats = getattr(input_val, "beats", None)

        if total_duration is not None and total_duration > 0.0:
            dur = total_duration
            end_t = start_t + dur

        return start_t, end_t, dur, short_id, raw_segs, raw_beats

    def _get_beat_attr(self, beat: Any, attr_name: str, default: Any = None) -> Any:
        if isinstance(beat, dict):
            return beat.get(attr_name, default)
        return getattr(beat, attr_name, default)

    def _is_demo_beat(self, beat: Any) -> bool:
        cat = self._get_beat_attr(beat, "topic_category", None)
        if cat in DEMO_CATEGORIES:
            return True
        if cat and str(cat).upper() in DEMO_CATEGORIES:
            return True
        if hasattr(cat, "value") and cat.value in DEMO_CATEGORIES:
            return True
        if self._get_beat_attr(beat, "demonstration_action", None) is not None:
            return True
        vg = self._get_beat_attr(beat, "visual_grounding", None)
        if vg:
            tgt_type = getattr(vg, "target_type", "") if not isinstance(vg, dict) else vg.get("target_type", "")
            if tgt_type in ("PRODUCT", "SCREEN", "HELD_OBJECT", "ACTION_SCENE"):
                return True
        return False

    def _beat_overlaps(self, beat: Any, clip_start: float, clip_end: float) -> bool:
        s = float(self._get_beat_attr(beat, "start_time", 0.0))
        e = float(self._get_beat_attr(beat, "end_time", 0.0))
        return max(s, clip_start) < min(e, clip_end)

    def _canonical_mode(self, mode: Any) -> CutLayoutMode:
        """Resolves aliases to canonical CutLayoutMode enum."""
        raw_str = str(getattr(mode, "value", mode)).upper().strip()
        alias_map = {
            "SMART_PORTRAIT_PAN": CutLayoutMode.FULL_FRAME_SPEAKER_TIGHT,
            "CANVAS_GRAPHIC_FIT": CutLayoutMode.FULL_FRAME_TOPIC_CLOSEUP,
            "TOPIC_FOCAL": CutLayoutMode.FULL_FRAME_TOPIC_CLOSEUP,
            "SPLIT_SCREEN": CutLayoutMode.DUAL_PANE_SPLIT_SCREEN,
            "FULL_FRAME_SPEAKER_TIGHT": CutLayoutMode.FULL_FRAME_SPEAKER_TIGHT,
            "FULL_FRAME_TOPIC_CLOSEUP": CutLayoutMode.FULL_FRAME_TOPIC_CLOSEUP,
            "DUAL_PANE_SPLIT_SCREEN": CutLayoutMode.DUAL_PANE_SPLIT_SCREEN,
            "CINEMATIC_3ZONE_916": CutLayoutMode.CINEMATIC_3ZONE_916,
            "SQUARE_REACTION_11": CutLayoutMode.SQUARE_REACTION_11,
        }
        return alias_map.get(raw_str, CutLayoutMode.FULL_FRAME_SPEAKER_TIGHT)
