import os
import sys
import json
import math
import gc
import asyncio
import logging
import subprocess
import time
import tempfile
import threading
import queue
import numpy as np
import nats
from nats.js.api import ConsumerConfig
from typing import List, Optional, Tuple, Any, Dict

import torch
try:
    import kornia
except ImportError:
    kornia = None

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from shared.schemas import RenderJob
from shared.nats_subjects import VIDEO_RENDER, PIPELINE_STATUS
from wsl2_gpu.trajectory_solver import solve_trajectory, ITEM_LABELS
from wsl2_gpu.trajectory_smoother import compute_crop_path, smooth_trajectory
from wsl2_gpu.subtitle_compositor import SubtitleCompositor
from wsl2_gpu.gpu_compositor import (
    render_dual_pane_split_screen,
    render_full_frame_topic_closeup,
    calculate_dynamic_topic_crop_2d
)

logger = logging.getLogger("AetherRenderSpoke")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

# ─── Constants ───────────────────────────────────────────────────────────────
RING_BUFFER_SIZE = 8  # Pre-allocated frame slots in the ring buffer


# ─── GPU-Resident 2-Mode Universal Framing Helpers ──────────────────────────────────────

def render_smart_portrait_pan(frame: torch.Tensor, cx_norm: float,
                              target_w: int = 1080, target_h: int = 1920,
                              face_bbox: Optional[Tuple[float, float, float, float]] = None,
                              target_bbox: Optional[Tuple[float, float, float, float]] = None,
                              w_crop_norm: Optional[float] = None,
                              h_crop_norm: Optional[float] = None,
                              cy_norm: Optional[float] = None) -> torch.Tensor:
    """MODE 1 — SMART_PORTRAIT_PAN (Full-Bleed 9:16 Vertical Crop):
    - Completely full-bleed vertical 9:16 composition (1080x1920 canvas).
    - Zero letterbox bars, zero pillarbox bars, zero artificial background blur.
    - Centers horizontally on cx_norm (guided by global 2D OSQP trajectory).
    - Supports hook zoom punch-in via w_crop_norm / h_crop_norm when < 1.0.
    """
    B, C, src_h, src_w = frame.shape

    base_crop_h = float(src_h)
    base_crop_w = float(src_h) * (float(target_w) / float(target_h))

    if w_crop_norm is not None and h_crop_norm is not None and 0.1 <= w_crop_norm <= 1.0 and 0.1 <= h_crop_norm <= 1.0:
        crop_w = min(float(src_w), max(16.0, w_crop_norm * float(src_w)))
        crop_h = min(float(src_h), max(16.0, crop_w * (float(target_h) / float(target_w))))
    else:
        crop_w = min(float(src_w), base_crop_w)
        crop_h = base_crop_h

    # Horizontal & vertical crop placement based on smooth POI trajectory
    x_center = cx_norm * float(src_w)
    x0 = max(0, min(int(round(float(src_w) - crop_w)), int(round(x_center - crop_w / 2.0))))
    x1 = min(src_w, max(x0 + 1, int(round(x0 + crop_w))))

    if crop_h < float(src_h) - 1.0:
        y_center = (cy_norm if cy_norm is not None else 0.5) * float(src_h)
        y0 = max(0, min(int(round(float(src_h) - crop_h)), int(round(y_center - crop_h / 2.0))))
        y1 = min(src_h, max(y0 + 1, int(round(y0 + crop_h))))
    else:
        y0 = 0
        y1 = src_h

    cropped = frame[:, :, y0:y1, x0:x1]
    resized = torch.nn.functional.interpolate(
        cropped, size=(target_h, target_w), mode='bilinear', align_corners=False
    )
    return resized

# Legacy alias for backward compatibility
render_speaker_solo = render_smart_portrait_pan
render_full_frame_speaker_tight = render_smart_portrait_pan


def render_canvas_graphic_fit(frame: torch.Tensor,
                              target_w: int = 1080, target_h: int = 1920,
                              dynamic_remap: bool = False,
                              focal_target: Optional[str] = None,
                              speaker_cx: float = 0.5,
                              topic_cx: float = 0.5,
                              topic_cy: float = 0.5,
                              layout_mode: Optional[str] = None) -> torch.Tensor:
    """MODE 2 — CANVAS_GRAPHIC_FIT / ZERO-LETTERBOX DYNAMIC COMPOSITING:
    - Background: Scale the 16:9 source to cover 1080 x 1920, downsample 4x,
      apply Gaussian blur (sigma=10.0, k=31), and darken by 45% (bg * 0.55).
    - Foreground: Scale the uncropped 16:9 frame to 1080px width (1080 x 607.5)
      and paste centered vertically at Y = 656px.
    - Zero-Letterbox Dynamic Remap: When dynamic_remap is True, eliminates unstyled
      16:9 blurred letterboxing, dynamically rendering as either:
      * FULL_FRAME_TOPIC_CLOSEUP (Mode 2) centered directly on the topic / screen
      * DUAL_PANE_SPLIT_SCREEN (Mode 3) with styled 3-4px #CCFF00 neon glowing divider.
    Returns: [1, 3, target_h, target_w] float32 tensor in [0, 1].
    """
    if dynamic_remap:
        target_str = str(focal_target or layout_mode or "").upper().strip()
        if "SPLIT" in target_str or target_str == "DUAL_PANE_SPLIT_SCREEN":
            return render_dual_pane_split_screen(
                frame=frame,
                speaker_cx=speaker_cx,
                topic_cx=topic_cx,
                topic_cy=topic_cy,
                target_w=target_w,
                target_h=target_h
            )
        elif "TOPIC_CLOSEUP" in target_str or "CLOSEUP" in target_str:
            return render_full_frame_topic_closeup(
                frame=frame,
                cx_norm=topic_cx,
                cy_norm=topic_cy,
                target_w=target_w,
                target_h=target_h
            )

    B, C, src_h, src_w = frame.shape

    # Layer 1: Blurred, darkened cover background with cover scale safeguard
    scale_cover = max(float(target_w) / float(src_w), float(target_h) / float(src_h))
    bg_w = int(round(src_w * scale_cover))
    bg_h = int(round(src_h * scale_cover))
    bg_scaled = torch.nn.functional.interpolate(frame, size=(bg_h, bg_w), mode='bilinear', align_corners=False)

    start_x = (bg_w - target_w) // 2
    start_y_bg = (bg_h - target_h) // 2
    bg_cropped = bg_scaled[:, :, start_y_bg:start_y_bg + target_h, start_x:start_x + target_w]

    bg_down = torch.nn.functional.interpolate(bg_cropped, size=(target_h // 4, target_w // 4), mode='bilinear', align_corners=False)
    if kornia is not None:
        bg_blurred_down = kornia.filters.gaussian_blur2d(bg_down, kernel_size=(31, 31), sigma=(10.0, 10.0), border_type='replicate')
    else:
        bg_blurred_down = torch.nn.functional.avg_pool2d(bg_down, kernel_size=7, stride=1, padding=3, count_include_pad=False)
    bg_blurred = torch.nn.functional.interpolate(bg_blurred_down, size=(target_h, target_w), mode='bilinear', align_corners=False)
    layer1 = bg_blurred * 0.55


    # Layer 2: Full-fidelity uncropped 16:9 foreground
    fg_w = target_w
    fg_h = int(round(float(src_h) * (float(target_w) / float(src_w))))  # 608px
    layer2 = torch.nn.functional.interpolate(frame, size=(fg_h, fg_w), mode='bilinear', align_corners=False)

    start_y = (target_h - fg_h) // 2  # (1920 - 608) // 2 = 656px
    processed = layer1.clone()
    processed[:, :, start_y:start_y + fg_h, :] = layer2

    return processed

# Legacy aliases for backward compatibility
render_content_fit = render_canvas_graphic_fit


def render_canvas_uncertainty_fit(frame: torch.Tensor,
                                  target_w: int = 1080, target_h: int = 1920,
                                  zoom_factor: float = 1.0) -> torch.Tensor:
    """UNCERTAINTY FALLBACK FRAMING:
    Triggered ONLY when the system cannot identify what is being talked about with high confidence
    (e.g., ambiguous scene, dark/off monitor cutaway, low-entropy visual content).

    - Background (Layer 1): Full 16:9 frame scaled to cover 1080x1920, downsampled 4x,
      Gaussian blurred (sigma=15.0, k=31), and darkened by 50% (bg * 0.50).
    - Foreground (Layer 2): Full uncropped 16:9 frame scaled to 100% width (1080 x 608 px),
      centered vertically (Y = 656px). Zero side margins or floating mini-screen!
    """
    B, C, src_h, src_w = frame.shape

    # Layer 1: Blurred, darkened cover background
    scale_cover = max(float(target_w) / float(src_w), float(target_h) / float(src_h))
    bg_w = int(round(src_w * scale_cover))
    bg_h = int(round(src_h * scale_cover))
    bg_scaled = torch.nn.functional.interpolate(frame, size=(bg_h, bg_w), mode='bilinear', align_corners=False)

    start_x_bg = (bg_w - target_w) // 2
    start_y_bg = (bg_h - target_h) // 2
    bg_cropped = bg_scaled[:, :, start_y_bg:start_y_bg + target_h, start_x_bg:start_x_bg + target_w]

    bg_down = torch.nn.functional.interpolate(bg_cropped, size=(target_h // 4, target_w // 4), mode='bilinear', align_corners=False)
    if kornia is not None:
        bg_blurred_down = kornia.filters.gaussian_blur2d(bg_down, kernel_size=(31, 31), sigma=(15.0, 15.0), border_type='replicate')
    else:
        bg_blurred_down = torch.nn.functional.avg_pool2d(bg_down, kernel_size=9, stride=1, padding=4, count_include_pad=False)
    bg_blurred = torch.nn.functional.interpolate(bg_blurred_down, size=(target_h, target_w), mode='bilinear', align_corners=False)
    layer1 = bg_blurred * 0.85

    # Layer 2: 100% width uncropped 16:9 foreground (zero side margins)
    fg_w = target_w
    fg_h = int(round(float(src_h) * (float(fg_w) / float(src_w))))  # 608px
    layer2 = torch.nn.functional.interpolate(frame, size=(fg_h, fg_w), mode='bilinear', align_corners=False)

    start_y_fg = (target_h - fg_h) // 2  # 656px

    processed = layer1.clone()
    processed[:, :, start_y_fg:start_y_fg + fg_h, :] = layer2

    return processed


def render_cinematic_3zone_916(frame: torch.Tensor,
                               target_w: int = 1080, target_h: int = 1920) -> torch.Tensor:
    """MODE: CINEMATIC_3ZONE_916 (3-Zone Cinema-Vertical Layout Engine):
    Matches the gold-standard sample shorts (Catch-22, Better Call Saul, Koenigsegg):
    - Zone 1 (Top): Ambient blurred background fill ready for Top Hook banner overlay.
    - Zone 2 (Center): Native widescreen 16:9 / 2.39:1 scene centered with 100% width,
      preserving props, documents, and character framing with ZERO camera jitter or cropping.
    - Zone 3 (Bottom): Ambient blurred background fill ready for Bottom Punchline overlay.
    - Background: Cover scale, Gaussian blurred (sigma=18.0, k=31), dimmed to 40% (bg * 0.40).
    - Hairline subtle boundary borders at scene edges for tactile contrast.
    """
    B, C, src_h, src_w = frame.shape

    # Layer 1: Blurred, darkened cover background
    scale_cover = max(float(target_w) / float(src_w), float(target_h) / float(src_h))
    bg_w = int(round(src_w * scale_cover))
    bg_h = int(round(src_h * scale_cover))
    bg_scaled = torch.nn.functional.interpolate(frame, size=(bg_h, bg_w), mode='bilinear', align_corners=False)

    start_x_bg = (bg_w - target_w) // 2
    start_y_bg = (bg_h - target_h) // 2
    bg_cropped = bg_scaled[:, :, start_y_bg:start_y_bg + target_h, start_x_bg:start_x_bg + target_w]

    bg_down = torch.nn.functional.interpolate(bg_cropped, size=(target_h // 4, target_w // 4), mode='bilinear', align_corners=False)
    if kornia is not None:
        bg_blurred_down = kornia.filters.gaussian_blur2d(bg_down, kernel_size=(31, 31), sigma=(18.0, 18.0), border_type='replicate')
    else:
        bg_blurred_down = torch.nn.functional.avg_pool2d(bg_down, kernel_size=9, stride=1, padding=4, count_include_pad=False)
    bg_blurred = torch.nn.functional.interpolate(bg_blurred_down, size=(target_h, target_w), mode='bilinear', align_corners=False)
    layer1 = bg_blurred * 0.40

    # Layer 2: 100% width uncropped widescreen scene
    fg_w = target_w
    fg_h = int(round(float(src_h) * (float(fg_w) / float(src_w))))
    layer2 = torch.nn.functional.interpolate(frame, size=(fg_h, fg_w), mode='bilinear', align_corners=False)

    start_y_fg = (target_h - fg_h) // 2
    end_y_fg = start_y_fg + fg_h

    processed = layer1.clone()
    processed[:, :, start_y_fg:end_y_fg, :] = layer2

    # Hairline tactile boundary shadows at the widescreen border
    if start_y_fg >= 2:
        processed[:, :, start_y_fg-2:start_y_fg, :] = processed[:, :, start_y_fg-2:start_y_fg, :] * 0.25
    if end_y_fg + 2 <= target_h:
        processed[:, :, end_y_fg:end_y_fg+2, :] = processed[:, :, end_y_fg:end_y_fg+2, :] * 0.25

    return processed


def render_square_reaction_11(frame: torch.Tensor, cx_norm: float = 0.5, cy_norm: float = 0.5,
                              target_w: int = 1080, target_h: int = 1920) -> torch.Tensor:
    """MODE: SQUARE_REACTION_11 (1:1 Square Reaction Mode):
    Matches the Transformers & Sniper reference shorts:
    - Focuses on 1:1 square crop centered on character reaction / dialogue.
    - If target canvas is 9:16 (1080x1920): Centers 1080x1080 square in the middle third
      with blurred cover background on top and bottom.
    - If target canvas is 1:1 (e.g. 1080x1080): Full square fill.
    """
    B, C, src_h, src_w = frame.shape
    sq_size = min(src_h, src_w)

    x_center = cx_norm * float(src_w)
    x0 = max(0, min(src_w - sq_size, int(round(x_center - sq_size / 2.0))))
    x1 = x0 + sq_size

    y_center = cy_norm * float(src_h)
    y0 = max(0, min(src_h - sq_size, int(round(y_center - sq_size / 2.0))))
    y1 = y0 + sq_size

    cropped_sq = frame[:, :, y0:y1, x0:x1]

    if target_w == target_h:
        return torch.nn.functional.interpolate(cropped_sq, size=(target_h, target_w), mode='bilinear', align_corners=False)

    # If canvas is vertical (e.g. 1080x1920), center 1080x1080 square
    scale_cover = max(float(target_w) / float(src_w), float(target_h) / float(src_h))
    bg_w = int(round(src_w * scale_cover))
    bg_h = int(round(src_h * scale_cover))
    bg_scaled = torch.nn.functional.interpolate(frame, size=(bg_h, bg_w), mode='bilinear', align_corners=False)

    start_x_bg = (bg_w - target_w) // 2
    start_y_bg = (bg_h - target_h) // 2
    bg_cropped = bg_scaled[:, :, start_y_bg:start_y_bg + target_h, start_x_bg:start_x_bg + target_w]

    bg_down = torch.nn.functional.interpolate(bg_cropped, size=(target_h // 4, target_w // 4), mode='bilinear', align_corners=False)
    if kornia is not None:
        bg_blurred_down = kornia.filters.gaussian_blur2d(bg_down, kernel_size=(31, 31), sigma=(15.0, 15.0), border_type='replicate')
    else:
        bg_blurred_down = torch.nn.functional.avg_pool2d(bg_down, kernel_size=9, stride=1, padding=4, count_include_pad=False)
    bg_blurred = torch.nn.functional.interpolate(bg_blurred_down, size=(target_h, target_w), mode='bilinear', align_corners=False)
    layer1 = bg_blurred * 0.45

    sq_target = min(target_w, target_h)  # 1080
    fg_sq = torch.nn.functional.interpolate(cropped_sq, size=(sq_target, sq_target), mode='bilinear', align_corners=False)

    start_y = (target_h - sq_target) // 2  # (1920 - 1080) // 2 = 420px
    processed = layer1.clone()
    processed[:, :, start_y:start_y + sq_target, :] = fg_sq
    return processed


def render_broll_pillarbox(source_tensor: torch.Tensor, target_canvas_shape: tuple) -> torch.Tensor:
    """Backward-compatible wrapper for CANVAS_GRAPHIC_FIT layout helper."""
    tgt_h, tgt_w = target_canvas_shape
    canvas = render_canvas_graphic_fit(source_tensor, target_w=tgt_w, target_h=tgt_h)
    return (canvas.squeeze(0).permute(1, 2, 0) * 255.0).byte()


# ─── Shot-Level Adaptive Framing Helpers ────────────────────────────────────

HUMAN_DETECTION_LABELS = frozenset({
    "face", "head", "face_detection", "person", "torso",
    "upper_body", "shoulders", "pose", "human", "body", "upper_torso"
})

SCREEN_DETECTION_LABELS = frozenset({
    "monitor", "screen", "laptop", "tv", "display", "tablet", "screencast"
})


def classify_shot_framing(shot_start: float, shot_end: float,
                          spatial_events: List[Any],
                          sampling_interval: float = 0.5) -> str:
    """Classifies an individual shot into SHOT_PORTRAIT_PAN, SHOT_GRAPHIC_FIT, or CANVAS_UNCERTAINTY_FIT.

    Directive Rules:
    - High-Confidence Display / Object: If an active screen, monitor, software display, or product is prominent:
      Classify shot as 'SHOT_GRAPHIC_FIT' to display full widescreen UI.
    - High-Confidence Speaker: If human face or torso is detected:
      Classify shot as 'SHOT_PORTRAIT_PAN' (centered speaker portrait).
    - Uncertainty Fallback: GATED STRICTLY to true unresolvable edge cases (e.g. black/dark scene, unparseable noise).
      NEVER used freely for standard video footage.
    """
    shot_dur = shot_end - shot_start
    if shot_dur <= 0.0:
        return "SHOT_PORTRAIT_PAN"

    step = min(sampling_interval, max(0.1, shot_dur / 5.0))
    sample_times = np.arange(shot_start, shot_end, step)
    if len(sample_times) == 0:
        sample_times = np.array([shot_start])

    tolerance = step * 0.75
    human_present_count = 0
    screen_present_count = 0
    low_confidence_count = 0
    wide_dialogue_count = 0

    for st in sample_times:
        has_human = False
        has_screen = False
        max_conf = 0.0
        humans_in_window = []
        for pe in spatial_events:
            ts = pe.get("timestamp", 0.0) if isinstance(pe, dict) else getattr(pe, "timestamp", 0.0)
            if abs(ts - st) <= tolerance:
                conf = float(pe.get("confidence", 0.0) if isinstance(pe, dict) else getattr(pe, "confidence", 0.0))
                lbl = str(pe.get("label", "") if isinstance(pe, dict) else getattr(pe, "label", "")).lower().strip()
                max_conf = max(max_conf, conf)
                if conf >= 0.40:
                    if lbl in HUMAN_DETECTION_LABELS:
                        has_human = True
                        bbox = pe.get("bbox", None) if isinstance(pe, dict) else getattr(pe, "bbox", None)
                        if bbox and len(bbox) >= 2:
                            humans_in_window.append(float(bbox[0]))
                    if lbl in SCREEN_DETECTION_LABELS:
                        has_screen = True
        if has_human:
            human_present_count += 1
        if has_screen:
            screen_present_count += 1
        if max_conf < 0.25:
            low_confidence_count += 1
        if len(humans_in_window) >= 2 and (max(humans_in_window) - min(humans_in_window)) >= 0.30:
            wide_dialogue_count += 1

    total_samples = float(len(sample_times))
    human_ratio = human_present_count / total_samples
    screen_ratio = screen_present_count / total_samples
    uncertain_ratio = low_confidence_count / total_samples
    wide_dialogue_ratio = wide_dialogue_count / total_samples

    # 1. High-confidence screen/monitor display without dominant human
    if screen_ratio >= 0.15 and human_ratio < 0.15:
        return "SHOT_GRAPHIC_FIT"

    # Default: 100% full-bleed vertical 9:16 portrait pan for all dialogue and narrative footage
    return "SHOT_PORTRAIT_PAN"


MIN_SHOT_DURATION = 2.0  # Minimum shot duration in seconds to eliminate jitter and split-second flashes


def build_shot_framing_schedule(total_duration: float,
                                mapped_cuts: List[Dict[str, Any]],
                                spatial_events: List[Any],
                                min_shot_duration: float = MIN_SHOT_DURATION) -> List[Tuple[float, float, str]]:
    """Builds a smooth, jitter-free per-shot framing schedule across the clip timeline.

    Enforces:
    1. Minimum Shot Dwell Time (min_shot_duration = 2.0s):
       Adjacent raw scene cuts separated by < min_shot_duration are pruned to prevent rapid micro-shots.
    2. Temporal Hysteresis Debouncing:
       If shot i is Mode A, shot i+1 is Mode B with duration < 2.5s, and shot i+2 returns to Mode A,
       absorbs shot i+1 into Mode A to eliminate 1-frame or split-second visual flashes.
    3. Consecutive Shot Collapsing:
       Adjacent shots sharing the same framing mode are merged into single continuous intervals.
    """
    raw_cuts = sorted(set([0.0] + [
        float(c.get("timestamp", 0.0) if isinstance(c, dict) else getattr(c, "timestamp", 0.0))
        for c in mapped_cuts
        if 0.0 < float(c.get("timestamp", 0.0) if isinstance(c, dict) else getattr(c, "timestamp", 0.0)) < total_duration
    ] + [total_duration]))

    # Step 1: Prune micro-cuts separated by < min_shot_duration
    filtered_cuts = [0.0]
    for cut in raw_cuts[1:-1]:
        if (cut - filtered_cuts[-1]) >= min_shot_duration and (total_duration - cut) >= 1.0:
            filtered_cuts.append(cut)
    filtered_cuts.append(total_duration)

    # Step 2: Classify initial shot intervals
    initial_schedule = []
    for i in range(len(filtered_cuts) - 1):
        s_start = filtered_cuts[i]
        s_end = filtered_cuts[i + 1]
        mode = classify_shot_framing(s_start, s_end, spatial_events)
        initial_schedule.append([s_start, s_end, mode])

    if not initial_schedule:
        return [(0.0, total_duration, "SHOT_PORTRAIT_PAN")]

    # Step 3: Temporal Hysteresis Debouncing (sandwich elimination)
    # If A -> B -> A and B duration < 2.5s, absorb B into A
    if len(initial_schedule) >= 3:
        for i in range(1, len(initial_schedule) - 1):
            prev_mode = initial_schedule[i - 1][2]
            curr_mode = initial_schedule[i][2]
            next_mode = initial_schedule[i + 1][2]
            curr_dur = initial_schedule[i][1] - initial_schedule[i][0]
            if prev_mode == next_mode and curr_mode != prev_mode and curr_dur < 2.5:
                initial_schedule[i][2] = prev_mode

    # Step 4: Collapse consecutive shots with identical mode
    collapsed: List[Tuple[float, float, str]] = []
    for s_start, s_end, mode in initial_schedule:
        if not collapsed:
            collapsed.append((s_start, s_end, mode))
        else:
            prev_start, prev_end, prev_mode = collapsed[-1]
            if prev_mode == mode:
                collapsed[-1] = (prev_start, s_end, mode)
            else:
                collapsed.append((s_start, s_end, mode))

    return collapsed


# ─── Event Stub for CPU execution ───────────────────────────────────────────

class CUDAEventStub:
    def record(self):
        pass
    def synchronize(self):
        pass


# ─── Three-Thread Render Pipeline (V2 Global Trajectory) ─────────────────────

class ThreeThreadRenderPipeline:
    """Multi-threaded V2 render architecture:

    Thread 1 (Decode):    Extracts clip segment + decodes frames via ffmpeg pipe
    Thread 2 (Inference): Offline global trajectory crop + premultiplied subtitle overlay
    Thread 3 (Encode):    Encodes final frames via ffmpeg pipe (AV1 NVENC or libx264 fallback)

    Threads communicate over pre-allocated GPU-resident ring buffers using explicit
    CUDA streams and Event synchronization.
    """
    def __init__(self, job: RenderJob, crop_path: Optional[np.ndarray] = None):
        self.job = job
        self.clip = job.clip_manifest
        self.idx = job.clip_index
        self.crop_path = crop_path

        device_str = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device_str)

        # Communication queues between threads
        self.decode_to_inference: queue.Queue = queue.Queue(maxsize=RING_BUFFER_SIZE)
        self.inference_to_encode: queue.Queue = queue.Queue(maxsize=RING_BUFFER_SIZE)

        # Thread completion flags
        self.decode_done = threading.Event()
        self.inference_done = threading.Event()
        self.encode_done = threading.Event()
        self.stop_event = threading.Event()
        self.empty_slots = None

        # Pre-allocated ring buffer slots
        self.decode_slots = []
        self.render_slots = []
        self.decode_events = []
        self.inference_events = []

        self.errors: List[str] = []
        self.frame_count = 0
        self.subtitle_compositor: Optional[SubtitleCompositor] = None
        self.shot_framing_schedule: List[Tuple[float, float, str]] = []

    def _allocate_buffers(self, src_w: int, src_h: int, target_w: int, target_h: int):
        """Pre-allocates tensor memory pools using RMM and DLPack zero-copy."""
        logger.info(f"[Clip {self.idx}] Allocating ring buffer on device: {self.device}")
        
        self.decode_slots = []
        self.render_slots = []

        try:
            import cupy as cp
            import rmm
            use_rmm = (self.device.type == "cuda")
        except ImportError:
            use_rmm = False

        for _ in range(RING_BUFFER_SIZE):
            if use_rmm:
                with cp.cuda.Device(self.device.index or 0):
                    arr_dec = cp.zeros((src_h, src_w, 3), dtype=cp.uint8)
                    self.decode_slots.append(torch.from_dlpack(arr_dec))
                    
                    arr_ren = cp.zeros((target_h, target_w, 3), dtype=cp.uint8)
                    self.render_slots.append(torch.from_dlpack(arr_ren))
            else:
                self.decode_slots.append(torch.zeros((src_h, src_w, 3), dtype=torch.uint8, device=self.device))
                self.render_slots.append(torch.zeros((target_h, target_w, 3), dtype=torch.uint8, device=self.device))

        if self.device.type == "cuda":
            self.decode_events = [torch.cuda.Event(enable_timing=False) for _ in range(RING_BUFFER_SIZE)]
            self.inference_events = [torch.cuda.Event(enable_timing=False) for _ in range(RING_BUFFER_SIZE)]
        else:
            self.decode_events = [CUDAEventStub() for _ in range(RING_BUFFER_SIZE)]
            self.inference_events = [CUDAEventStub() for _ in range(RING_BUFFER_SIZE)]

    def _map_original_to_stitched(self, original_ts: float, segments: List[Any]) -> Optional[float]:
        stitched_offset = 0.0
        total_dur = sum(
            (seg.segment_end - seg.segment_start) if hasattr(seg, "segment_end")
            else (seg.get("segment_end", 0.0) - seg.get("segment_start", 0.0))
            for seg in segments
        )
        # If timestamp is already relative / normalized to the clip [0, total_dur]
        if 0.0 <= original_ts <= total_dur + 0.1 and segments:
            first_s = getattr(segments[0], "segment_start", 0.0) if hasattr(segments[0], "segment_start") else segments[0].get("segment_start", 0.0)
            if original_ts < first_s:
                return original_ts  # Already normalized!

        for seg in segments:
            s_start = seg.segment_start if hasattr(seg, "segment_start") else seg.get("segment_start", 0.0)
            s_end = seg.segment_end if hasattr(seg, "segment_end") else seg.get("segment_end", 0.0)
            dur = s_end - s_start
            if s_start <= original_ts <= s_end:
                return stitched_offset + (original_ts - s_start)
            stitched_offset += dur
        return None

    def execute(self) -> Tuple[bool, str]:
        """Runs the three-thread pipeline. Returns (success, output_path)."""
        output_path = os.path.join(self.job.output_dir, f"short_{self.idx}.mp4")
        
        segs = self.clip.segments
        segs_str = ", ".join([f"{s.segment_start:.1f}s-{s.segment_end:.1f}s" for s in segs])
        logger.info(f"[Clip {self.idx}] Starting V2 render pipeline with segments: {segs_str} → {output_path}")

        with tempfile.TemporaryDirectory(dir=self.job.output_dir) as tmpdir:
            # Step 1: Get source video dimensions directly
            src_w, src_h = self._probe_dimensions(self.job.source_path)
            if src_w == 0 or src_h == 0:
                self.errors.append("Failed to probe video dimensions")
                return False, output_path

            # Step 2: Detect best hardware NVENC or software encoder
            codec_to_use = self._detect_best_hardware_encoder()

            # Step 3: Extract and stitch raw clip audio segments to WAV
            stitched_audio_path = os.path.join(tmpdir, f"audio_{self.idx}.wav")
            if not self._extract_stitched_audio(stitched_audio_path):
                return False, output_path

            # Step 3b: Autonomous Subtitle Fallback (ensures word-level subtitles are NEVER missing)
            if not getattr(self.job, "transcript_words", None):
                try:
                    logger.info(f"[Clip {self.idx}] Autonomous subtitle fallback: transcribing {stitched_audio_path}...")
                    from faster_whisper import WhisperModel
                    dev = "cuda" if torch.cuda.is_available() else "cpu"
                    compute_t = "float16" if dev == "cuda" else "int8"
                    model_id = os.getenv("WHISPER_MODEL", "large-v3-turbo")
                    try:
                        wm = WhisperModel(model_id, device=dev, compute_type=compute_t, download_root="/data/models")
                    except Exception:
                        try:
                            wm = WhisperModel("medium", device=dev, compute_type=compute_t, download_root="/data/models")
                        except Exception:
                            wm = WhisperModel("base", device=dev, compute_type=compute_t, download_root="/data/models")

                    # Bilingual Hinglish prompt anchoring for authentic mixed speech
                    init_prompt = (
                        "नमस्ते! The following audio is Hindi, English, and Hinglish dialogue or stand-up comedy. "
                        "Transcribe verbatim in natural Devanagari script for Hindi words and Latin script for English loanwords without translating."
                    )
                    clean_lang = os.getenv("AETHER_WHISPER_LANGUAGE")
                    if clean_lang in (None, "", "auto"):
                        clean_lang = None
                    w_segs, _ = wm.transcribe(
                        stitched_audio_path,
                        word_timestamps=True,
                        language=clean_lang,
                        initial_prompt=init_prompt
                    )
                    auto_words = []
                    for s in w_segs:
                        for w in s.words:
                            auto_words.append({
                                "word": w.word,
                                "start": float(w.start),
                                "end": float(w.end),
                                "confidence": float(w.probability)
                            })
                    if auto_words:
                        self.job.transcript_words = auto_words
                        logger.info(f"[Clip {self.idx}] Autonomous subtitle fallback generated {len(auto_words)} words.")
                    del wm
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception as e:
                    logger.warning(f"[Clip {self.idx}] Autonomous subtitle fallback error: {e}")

            # Step 4: Calculate total frames and compute global crop trajectory if not provided
            total_duration = sum([
                (s.get("segment_end", 0.0) - s.get("segment_start", 0.0)) if isinstance(s, dict)
                else (s.segment_end - s.segment_start)
                for s in segs
            ])
            total_frames = int(round(total_duration * float(self.job.target_fps)))

            # Map spatial events and cuts to the stitched timeline
            mapped_events = []
            spatial_events = getattr(self.job, "spatial_events", [])
            logger.info(f"[Clip {self.idx}] Received {len(spatial_events)} spatial events for clip {self.idx}")

            for pe in spatial_events:
                ts = pe.get("timestamp", 0.0) if isinstance(pe, dict) else getattr(pe, "timestamp", 0.0)
                stitched_ts = self._map_original_to_stitched(ts, segs)
                if stitched_ts is not None:
                    if isinstance(pe, dict):
                        new_pe = pe.copy()
                        new_pe["timestamp"] = stitched_ts
                        mapped_events.append(new_pe)
                    else:
                        import copy
                        new_pe = copy.copy(pe)
                        new_pe.timestamp = stitched_ts
                        mapped_events.append(new_pe)

            # Step 4a: Autonomous Vision Tracking Fallback (ensures human/face tracking is NEVER empty)
            if not mapped_events and os.path.exists(self.job.source_path):
                try:
                    logger.info(f"[Clip {self.idx}] Autonomous vision tracking fallback: extracting pose events...")
                    from ultralytics import YOLO
                    pose_m = YOLO("yolo11s-pose.pt")
                    for seg in segs:
                        s_start = seg.segment_start if hasattr(seg, "segment_start") else seg.get("segment_start", 0.0)
                        s_end = seg.segment_end if hasattr(seg, "segment_end") else seg.get("segment_end", 0.0)
                        sample_rate = 6
                        cmd_p = [
                            "ffmpeg", "-y", "-hwaccel", "nvdec",
                            "-ss", f"{s_start:.3f}", "-t", f"{s_end - s_start:.3f}",
                            "-i", self.job.source_path,
                            "-r", str(sample_rate), "-s", "960x540",
                            "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"
                        ]
                        proc_p = subprocess.Popen(cmd_p, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                        f_bytes = 960 * 540 * 3
                        f_i = 0
                        while True:
                            raw_f = proc_p.stdout.read(f_bytes)
                            if not raw_f or len(raw_f) < f_bytes:
                                break
                            arr_f = np.frombuffer(raw_f, dtype=np.uint8).reshape(540, 960, 3)
                            t_f = s_start + float(f_i) / float(sample_rate)
                            p_res = pose_m(arr_f, verbose=False, conf=0.25)[0]
                            for box_p, conf_p, kpt_p in zip(p_res.boxes.xywhn, p_res.boxes.conf, p_res.keypoints.xyn):
                                s_ts = self._map_original_to_stitched(t_f, segs) or (t_f - s_start)
                                b_list = [float(x) for x in box_p.tolist()]
                                kpts_list = kpt_p.tolist() if kpt_p is not None else []
                                mapped_events.append({
                                    "timestamp": s_ts,
                                    "label": "person",
                                    "confidence": float(conf_p),
                                    "bbox": b_list,
                                    "cx_norm": float(box_p[0]),
                                    "cy_norm": float(box_p[1]),
                                    "keypoints": kpts_list,
                                    "track_id": -1,
                                })

                                # Masked / Occluded Head Centroid Extraction:
                                # If facial landmarks (0,1,2) are occluded by mask or angle,
                                # derive head from ears (3,4) or shoulders (5,6)
                                head_cx = float(box_p[0])
                                head_cy = max(0.0, float(box_p[1]) - 0.30 * float(box_p[3]))
                                head_w = float(box_p[2]) * 0.50
                                head_h = float(box_p[3]) * 0.30

                                if kpts_list and len(kpts_list) >= 7:
                                    valid_face = [kp for kp in kpts_list[:3] if len(kp) >= 2 and (len(kp) < 3 or kp[2] >= 0.20)]
                                    if valid_face:
                                        head_cx = sum(kp[0] for kp in valid_face) / len(valid_face)
                                        head_cy = sum(kp[1] for kp in valid_face) / len(valid_face)
                                    else:
                                        valid_ears = [kp for kp in kpts_list[3:5] if len(kp) >= 2 and (len(kp) < 3 or kp[2] >= 0.20)]
                                        if valid_ears:
                                            head_cx = sum(kp[0] for kp in valid_ears) / len(valid_ears)
                                            head_cy = sum(kp[1] for kp in valid_ears) / len(valid_ears)
                                        else:
                                            valid_shoulders = [kp for kp in kpts_list[5:7] if len(kp) >= 2 and (len(kp) < 3 or kp[2] >= 0.20)]
                                            if valid_shoulders:
                                                head_cx = sum(kp[0] for kp in valid_shoulders) / len(valid_shoulders)
                                                head_cy = max(0.0, min(kp[1] for kp in valid_shoulders) - 0.12 * float(box_p[3]))

                                mapped_events.append({
                                    "timestamp": s_ts,
                                    "label": "face",
                                    "confidence": float(conf_p),
                                    "bbox": [head_cx, head_cy, head_w, head_h],
                                    "cx_norm": head_cx,
                                    "cy_norm": head_cy,
                                    "keypoints": kpts_list,
                                    "track_id": -1,
                                })
                            f_i += 1
                        proc_p.stdout.close()
                        proc_p.wait()
                    del pose_m
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    logger.info(f"[Clip {self.idx}] Autonomous vision tracking fallback generated {len(mapped_events)} events.")
                except Exception as e:
                    logger.warning(f"[Clip {self.idx}] Autonomous vision tracking fallback error: {e}")

            self.mapped_spatial_events = mapped_events
            
            mapped_cuts = []
            stitched_offset = 0.0
            for seg in segs:
                s_start = seg.segment_start if hasattr(seg, "segment_start") else seg.get("segment_start", 0.0)
                s_end = seg.segment_end if hasattr(seg, "segment_end") else seg.get("segment_end", 0.0)
                dur = s_end - s_start
                if stitched_offset > 0:
                    mapped_cuts.append({"timestamp": stitched_offset, "frame_idx": int(stitched_offset * self.job.target_fps)})
                stitched_offset += dur
                
            for c in getattr(self.job, "scene_cut_frames", []):
                orig_ts = c / float(self.job.target_fps)
                stitched_ts = self._map_original_to_stitched(orig_ts, segs)
                if stitched_ts is not None:
                    mapped_cuts.append({"timestamp": stitched_ts, "frame_idx": int(stitched_ts * self.job.target_fps)})

            # Step 4b: Build Shot-Level Adaptive Framing Schedule
            self.shot_framing_schedule = build_shot_framing_schedule(
                total_duration=total_duration,
                mapped_cuts=mapped_cuts,
                spatial_events=mapped_events
            )
            logger.info(f"[Clip {self.idx}] Shot-Level Adaptive Framing: {len(self.shot_framing_schedule)} shots: {self.shot_framing_schedule}")

            # Build per-segment focal target intervals for trajectory optimization
            focal_target_intervals = []
            stitched_f_offset = 0
            for seg in segs:
                s_start = seg.segment_start if hasattr(seg, "segment_start") else seg.get("segment_start", 0.0)
                s_end = seg.segment_end if hasattr(seg, "segment_end") else seg.get("segment_end", 0.0)
                dur = s_end - s_start
                f_count = int(round(dur * float(self.job.target_fps)))
                f_end = min(total_frames, stitched_f_offset + f_count)
                ft = getattr(seg, "focal_target", "SPEAKER_PRIMARY") if hasattr(seg, "focal_target") else seg.get("focal_target", "SPEAKER_PRIMARY")
                focal_target_intervals.append((stitched_f_offset, f_end, str(ft)))
                stitched_f_offset = f_end

            if focal_target_intervals and focal_target_intervals[-1][1] < total_frames:
                last_s, _, last_ft = focal_target_intervals[-1]
                focal_target_intervals[-1] = (last_s, total_frames, last_ft)

            logger.info(f"[Clip {self.idx}] Script-Grounded Semantic Framing: {len(focal_target_intervals)} segments: {focal_target_intervals}")

            if self.crop_path is None:
                if getattr(self.job, "crop_path_data", None) and len(self.job.crop_path_data) > 0:
                    self.crop_path = np.array(self.job.crop_path_data, dtype=np.float64)
                    logger.info(f"[Clip {self.idx}] Ingested pre-computed crop path of shape {self.crop_path.shape}")
                else:
                    logger.info(f"[Clip {self.idx}] Computing global OSQP trajectory path for {total_frames} frames...")
                    self.crop_path = solve_trajectory(
                        spatial_events=mapped_events,
                        scene_changes=mapped_cuts,
                        fps=float(self.job.target_fps),
                        total_frames=total_frames,
                        clip_start_s=0.0,
                        focal_targets=focal_target_intervals
                    )


            target_w, target_h = self.job.target_resolution

            # Step 5: Initialize SubtitleCompositor with CPU word texture atlas
            self.subtitle_compositor = SubtitleCompositor()
            if self.job.transcript_words:
                self.subtitle_compositor.build_word_atlas(self.job.transcript_words, target_w=target_w)

            # Step 6: Pre-allocate buffers based on source/target resolutions
            self._allocate_buffers(src_w, src_h, target_w, target_h)

            # Step 7: Spawn and start threads
            self.stop_event.clear()
            self.empty_slots = threading.Semaphore(RING_BUFFER_SIZE)

            t_decode = threading.Thread(
                target=self._decode_thread,
                args=(self.job.source_path, src_w, src_h),
                name=f"Decode-Clip-{self.idx}"
            )
            t_inference = threading.Thread(
                target=self._inference_thread,
                args=(src_w, src_h, target_w, target_h),
                name=f"Inference-Clip-{self.idx}"
            )
            t_encode = threading.Thread(
                target=self._encode_thread,
                args=(stitched_audio_path, output_path, target_w, target_h, codec_to_use),
                name=f"Encode-Clip-{self.idx}"
            )

            logger.info(f"[Clip {self.idx}] Spawning OS threads for decode, inference, encode...")
            t_decode.start()
            t_inference.start()
            t_encode.start()

            # Wait for execution to finish
            while not self.stop_event.is_set():
                t_decode.join(timeout=0.1)
                t_inference.join(timeout=0.1)
                t_encode.join(timeout=0.1)
                if not (t_decode.is_alive() or t_inference.is_alive() or t_encode.is_alive()):
                    break

            # Cleanup / Join all threads safely
            self.stop_event.set()
            t_decode.join()
            t_inference.join()
            t_encode.join()

            success = len(self.errors) == 0 and os.path.exists(output_path) and os.path.getsize(output_path) > 1000
            if success:
                # Step 8: Generate thumbnail image at 25% duration
                self._generate_thumbnail(self.job.source_path)

            return success, output_path

    def _extract_stitched_audio(self, output_wav_path: str) -> bool:
        """Extracts and concatenates only the required clip audio segments with bounded zero-crossing alignment."""
        try:
            segments = self.clip.segments
            if not segments:
                raise ValueError("No segments found in clip manifest")

            import wave

            framerate = 48000
            target_fps = float(self.job.target_fps)
            pad_s = 0.05  # 50ms pad around each segment for local zero-crossing search
            max_zc_window = 480  # +/-10ms at 48kHz to guarantee <20ms cumulative A/V sync drift

            stitched_audio = []
            cumulative_drift_samples = 0

            def find_zero_crossing(buf: np.ndarray, sample_idx: int, window: int = max_zc_window) -> int:
                start_idx = max(0, sample_idx - window)
                end_idx = min(len(buf) - 1, sample_idx + window)
                if start_idx >= end_idx:
                    return max(0, min(len(buf), sample_idx))
                window_data = buf[start_idx:end_idx]
                zero_crossings = np.where(np.diff(np.signbit(window_data)))[0]
                if len(zero_crossings) == 0:
                    return sample_idx
                center_rel = sample_idx - start_idx
                closest = zero_crossings[np.argmin(np.abs(zero_crossings - center_rel))]
                return start_idx + int(closest)

            for seg_idx, seg in enumerate(segments):
                start_time = getattr(seg, "segment_start", 0.0) if hasattr(seg, "segment_start") else seg.get("segment_start", 0.0)
                end_time = getattr(seg, "segment_end", 0.0) if hasattr(seg, "segment_end") else seg.get("segment_end", 0.0)
                seg_dur = max(0.0, float(end_time) - float(start_time))
                if seg_dur <= 0.0:
                    continue

                seek_s = max(0.0, float(start_time) - pad_s)
                pre_pad_s = float(start_time) - seek_s
                extract_dur = seg_dur + pre_pad_s + pad_s
                seg_wav = output_wav_path.replace(".wav", f"_seg_{seg_idx}.wav")

                cmd_extract = [
                    "ffmpeg", "-y",
                    "-ss", f"{seek_s:.4f}",
                    "-t", f"{extract_dur:.4f}",
                    "-i", self.job.source_path,
                    "-vn", "-acodec", "pcm_s16le", "-ar", str(framerate), "-ac", "1",
                    seg_wav,
                ]
                subprocess.run(cmd_extract, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

                with wave.open(seg_wav, "rb") as wf:
                    framerate = wf.getframerate()
                    nframes = wf.getnframes()
                    seg_data = np.frombuffer(wf.readframes(nframes), dtype=np.int16)

                if os.path.exists(seg_wav):
                    os.remove(seg_wav)

                expected_samples = int(round(seg_dur * framerate))
                start_sample = int(round(pre_pad_s * framerate)) - cumulative_drift_samples
                start_sample = max(0, min(len(seg_data) - 1, start_sample))
                start_zc = find_zero_crossing(seg_data, start_sample)
                target_end = min(len(seg_data), start_zc + expected_samples)
                end_zc = find_zero_crossing(seg_data, target_end)
                if end_zc <= start_zc:
                    end_zc = min(len(seg_data), start_zc + expected_samples)

                chunk = seg_data[start_zc:end_zc]
                cumulative_drift_samples += (len(chunk) - expected_samples)
                stitched_audio.append(chunk)

            final_audio = np.concatenate(stitched_audio) if stitched_audio else np.array([], dtype=np.int16)

            with wave.open(output_wav_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(framerate)
                wf.writeframes(final_audio.tobytes())

            logger.info(f"[Clip {self.idx}] Audio segment extraction and stitching complete (drift={cumulative_drift_samples} samples).")
            return True
        except Exception as e:
            logger.error(f"[Clip {self.idx}] Audio extraction/stitching failed: {e}")
            self.errors.append(f"Audio extract/stitch failed: {e}")
            return False

    def _probe_dimensions(self, video_path: str) -> Tuple[int, int]:
        """Queries width and height of the video file."""
        try:
            probe_cmd = [
                "ffprobe", "-v", "quiet",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height",
                "-of", "csv=p=0",
                video_path
            ]
            result = subprocess.run(probe_cmd, capture_output=True, text=True)
            dims = result.stdout.strip().split(",")
            return int(dims[0]), int(dims[1])
        except Exception as e:
            logger.error(f"[Clip {self.idx}] ffprobe failed: {e}")
            return 0, 0

    def _detect_best_hardware_encoder(self) -> str:
        """Detects best hardware NVENC encoder supported on the host GPU (tested with 1080x1920)."""
        for enc in ["h264_nvenc", "hevc_nvenc", "av1_nvenc"]:
            try:
                cmd = [
                    "ffmpeg", "-y",
                    "-f", "lavfi", "-i", "color=c=blue:s=1080x1920:d=0.1",
                    "-c:v", enc,
                    "-f", "null", "-"
                ]
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
                if res.returncode == 0:
                    logger.info(f"[Clip {self.idx}] Hardware NVENC encoder selected: {enc}")
                    return enc
            except Exception:
                continue

        logger.warning(
            f"[Clip {self.idx}] Hardware NVENC not available. Using libx264 software fallback."
        )
        return "libx264"

    def _check_av1_nvenc_support(self) -> bool:
        """Backwards compatibility check for av1_nvenc."""
        return self._detect_best_hardware_encoder() == "av1_nvenc"

    # ─── Thread 1: Decode Thread ─────────────────────────────────────────────

    def _decode_thread(self, source_path: str, src_w: int, src_h: int):
        try:
            slot = 0
            # Identify continuous intervals across segments to eliminate FFmpeg restarts and 1-frame keyframe seek flashes
            continuous_intervals = []
            for seg in self.clip.segments:
                seg_start = seg.segment_start if hasattr(seg, "segment_start") else seg.get("segment_start", 0.0)
                seg_end = seg.segment_end if hasattr(seg, "segment_end") else seg.get("segment_end", 0.0)
                if not continuous_intervals:
                    continuous_intervals.append([seg_start, seg_end])
                else:
                    last = continuous_intervals[-1]
                    if abs(seg_start - last[1]) <= 0.05:
                        last[1] = max(last[1], seg_end)
                    else:
                        continuous_intervals.append([seg_start, seg_end])

            for int_start, int_end in continuous_intervals:
                cmd = [
                    "ffmpeg", "-y",
                    "-hwaccel", "nvdec",
                    "-extra_hw_frames", "2",
                    "-ss", f"{int_start:.3f}",
                    "-to", f"{int_end:.3f}",
                    "-i", source_path,
                    "-r", str(self.job.target_fps),
                    "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "pipe:1"
                ]
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                frame_bytes = src_w * src_h * 3
                
                while not self.stop_event.is_set():
                    data = proc.stdout.read(frame_bytes)
                    if not data or len(data) < frame_bytes:
                        break

                    # Block until a slot is free in the ring buffer
                    acquired = False
                    while not self.stop_event.is_set():
                        if self.empty_slots.acquire(timeout=0.1):
                            acquired = True
                            break
                    if not acquired or self.stop_event.is_set():
                        break

                    arr = np.frombuffer(data, dtype=np.uint8).copy().reshape(src_h, src_w, 3)
                    cpu_tensor = torch.from_numpy(arr)

                    # Copy to GPU slot
                    self.decode_slots[slot].copy_(cpu_tensor, non_blocking=True)

                    # Record completion event
                    self.decode_events[slot].record()

                    # Pass index to inference thread
                    self.decode_to_inference.put(slot)

                    slot = (slot + 1) % RING_BUFFER_SIZE
                    self.frame_count += 1

                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                if self.stop_event.is_set():
                    break

        except Exception as e:
            logger.critical(f"HARDWARE TRACE - Decode thread failed: {e}", exc_info=True)
            self.errors.append(f"HARDWARE TRACE - Decode thread error: {e}")
            self.stop_event.set()
        finally:
            self.decode_to_inference.put(None)  # Sentinel
            self.decode_done.set()

    # ─── Thread 2: Inference Thread (Global Trajectory + Premultiplied Alpha) ──

    def _inference_thread(self, src_w: int, src_h: int, target_w: int, target_h: int):
        try:
            render_stream = torch.cuda.Stream() if self.device.type == "cuda" else None
            if self.device.type == "cuda":
                torch.cuda.set_device(self.device.index if self.device.index is not None else 0)

            # Static base crop calculation
            base_crop_w = float(src_h) * (float(target_w) / float(target_h))
            base_crop_h = float(src_h)
            half_w = base_crop_w / 2.0
            half_h = base_crop_h / 2.0

            # Destination transform points (target 1080x1920 canvas)
            dst_pts = torch.tensor([
                [0.0, 0.0],
                [float(target_w), 0.0],
                [float(target_w), float(target_h)],
                [0.0, float(target_h)]
            ], dtype=torch.float32, device=self.device).unsqueeze(0)

            frame_idx = 0
            target_fps = float(self.job.target_fps)
            clip_total_duration = sum([
                (s.segment_end - s.segment_start) if hasattr(s, "segment_end")
                else (s.get("segment_end", 0.0) - s.get("segment_start", 0.0))
                for s in self.clip.segments
            ])

            # Pre-render 3-Zone viral banners if specified on RenderJob (gold standard viral shorts)
            top_banner_rgba = None
            bottom_banner_rgba = None
            if self.subtitle_compositor:
                hook_text = getattr(self.job, "hook_headline", None)
                hook_hl = getattr(self.job, "hook_highlight_phrase", None)
                punchline_text = getattr(self.job, "context_punchline", None)
                if hook_text:
                    top_banner_rgba = self.subtitle_compositor.build_top_hook_banner(
                        headline=hook_text, highlight_phrase=hook_hl, target_w=target_w
                    )
                if punchline_text:
                    bottom_banner_rgba = self.subtitle_compositor.build_bottom_punchline_banner(
                        punchline=punchline_text, target_w=target_w
                    )

            # Pre-allocate full-width neon retention scrubber gradient once per clip
            full_cols = torch.linspace(0.0, 1.0, target_w, device=self.device, dtype=torch.float32)
            full_grad_line = torch.stack([
                (56.0 + (204.0 - 56.0) * full_cols).byte(),
                (189.0 + (255.0 - 189.0) * full_cols).byte(),
                (248.0 + (0.0 - 248.0) * full_cols).byte(),
            ], dim=-1).unsqueeze(0).expand(3, -1, -1)

            while not self.stop_event.is_set():
                try:
                    slot = self.decode_to_inference.get(timeout=0.2)
                except queue.Empty:
                    if self.decode_done.is_set() and self.decode_to_inference.empty():
                        break
                    continue
                if slot is None:
                    break

                if render_stream:
                    render_stream.wait_event(self.decode_events[slot])
                    torch.cuda.set_stream(render_stream)

                stitched_time = frame_idx / target_fps
                
                # Map stitched time back to original video timeline for subtitle alignment
                original_time = self.clip.segments[0].segment_start if hasattr(self.clip.segments[0], "segment_start") else self.clip.segments[0].get("segment_start", 0.0)
                seg_offset = 0.0
                current_seg = self.clip.segments[0]
                for seg in self.clip.segments:
                    seg_s = seg.segment_start if hasattr(seg, "segment_start") else seg.get("segment_start", 0.0)
                    seg_e = seg.segment_end if hasattr(seg, "segment_end") else seg.get("segment_end", 0.0)
                    dur = seg_e - seg_s
                    if seg_offset <= stitched_time <= seg_offset + dur + 0.05:
                        original_time = seg_s + (stitched_time - seg_offset)
                        current_seg = seg
                        break
                    seg_offset += dur

                # Get pre-computed smoothed crop center from global trajectory optimizer
                if self.crop_path is not None and len(self.crop_path) > 0:
                    idx_clamped = min(frame_idx, len(self.crop_path) - 1)
                    cx_norm = float(self.crop_path[idx_clamped, 0])
                    cy_norm = float(self.crop_path[idx_clamped, 1])
                    w_crop_norm = float(self.crop_path[idx_clamped, 2]) if self.crop_path.shape[1] >= 4 else None
                    h_crop_norm = float(self.crop_path[idx_clamped, 3]) if self.crop_path.shape[1] >= 4 else None
                else:
                    cx_norm, cy_norm, w_crop_norm, h_crop_norm = 0.5, 0.5, None, None

                # Source frame as float [1, C, H, W] in [0, 1]
                frame = self.decode_slots[slot].permute(2, 0, 1).unsqueeze(0).float() / 255.0

                # Extract topic and speaker coordinates from grounded_target
                target_cx = cx_norm
                target_cy = cy_norm if cy_norm is not None else 0.5
                spk_cx = cx_norm

                p_bbox = None
                s_bbox = None
                gt = getattr(current_seg, "grounded_target", None) if hasattr(current_seg, "grounded_target") else current_seg.get("grounded_target", None)
                if gt is not None:
                    p_bbox = getattr(gt, "primary_bbox", None) if not isinstance(gt, dict) else gt.get("primary_bbox")
                    if p_bbox and len(p_bbox) >= 2:
                        target_cx = float(p_bbox[0])
                        target_cy = float(p_bbox[1])
                    s_bbox = getattr(gt, "secondary_bbox", None) if not isinstance(gt, dict) else gt.get("secondary_bbox")
                    if s_bbox and len(s_bbox) >= 2:
                        spk_cx = float(s_bbox[0])

                split_cfg = getattr(current_seg, "split_screen_config", None) if hasattr(current_seg, "split_screen_config") else current_seg.get("split_screen_config", None)

                # Prioritize Segment Layout Mode from Autonomous Self-Correction Loop
                raw_layout = getattr(current_seg, "layout_mode", None) if hasattr(current_seg, "layout_mode") else current_seg.get("layout_mode", None)
                if hasattr(raw_layout, "value"):
                    raw_val = raw_layout.value
                else:
                    raw_val = str(raw_layout) if raw_layout is not None else None
                norm_layout = str(raw_val).upper().strip() if raw_val else None

                # Determine Shot-Level Adaptive Framing Mode
                shot_mode = None
                if self.shot_framing_schedule:
                    for s_start, s_end, s_mode in self.shot_framing_schedule:
                        if s_start <= stitched_time < s_end:
                            shot_mode = s_mode
                            break

                # Query active face bounding box for comfortable headroom and held product target bbox
                current_face_bbox = None
                current_target_bbox = None
                if hasattr(self, "mapped_spatial_events") and self.mapped_spatial_events:
                    best_face_dist = 1.5
                    best_target_dist = 1.5
                    for pe in self.mapped_spatial_events:
                        ts = pe.get("timestamp", 0.0) if isinstance(pe, dict) else getattr(pe, "timestamp", 0.0)
                        dist = abs(ts - stitched_time)
                        lbl = str(pe.get("label", "") if isinstance(pe, dict) else getattr(pe, "label", "")).lower().strip()
                        bbox = pe.get("bbox", None) if isinstance(pe, dict) else getattr(pe, "bbox", None)
                        if bbox and len(bbox) >= 4:
                            if (lbl in HUMAN_DETECTION_LABELS or lbl in ("face", "head", "person", "upper_body")) and dist < best_face_dist:
                                current_face_bbox = bbox
                                best_face_dist = dist
                            elif (lbl in ITEM_LABELS or lbl in ("laptop", "screen", "cell phone", "book", "bottle", "keyboard", "mouse", "held_product")) and dist < best_target_dist:
                                current_target_bbox = bbox
                                best_target_dist = dist
                if current_target_bbox is None and p_bbox and len(p_bbox) >= 4:
                    current_target_bbox = p_bbox

                # Self-Aware Universal Framing Hierarchy:
                # Segment-level EngagementEvaluator modes (SPLIT_SCREEN, TOPIC_CLOSEUP, CANVAS_GRAPHIC_FIT)
                # take precedence over job-level CINEMATIC_3ZONE_916 / SQUARE_REACTION_11 defaults.
                job_framing = getattr(self.job, "framing_mode", None)
                job_framing_str = str(getattr(job_framing, "value", job_framing) or "").upper().strip()
                explicit_seg_override = bool(norm_layout and (
                    "SPLIT" in norm_layout
                    or "TOPIC" in norm_layout
                    or "CLOSEUP" in norm_layout
                    or "FOCAL_DISPLAY" in norm_layout
                    or "CANVAS_GRAPHIC_FIT" in norm_layout
                    or "CONTENT_FIT" in norm_layout
                    or "UNCERTAINTY" in norm_layout
                ))
                is_3zone = (
                    bool(norm_layout and ("3ZONE" in norm_layout or "CINEMATIC_3ZONE_916" in norm_layout))
                    or (not explicit_seg_override and ("3ZONE" in job_framing_str or "CINEMATIC" in job_framing_str))
                )
                is_square = (
                    (target_w == target_h)
                    or bool(norm_layout and ("SQUARE" in norm_layout or "REACTION_11" in norm_layout))
                    or (not explicit_seg_override and ("SQUARE" in job_framing_str or "REACTION_11" in job_framing_str))
                )

                # 0a. 3-Zone Cinema-Vertical Layout (Gold-Standard Viral Movie Mode)
                if is_3zone:
                    rendered_tensor = render_cinematic_3zone_916(
                        frame=frame,
                        target_w=target_w,
                        target_h=target_h
                    )
                # 0b. 1:1 Square Reaction Mode (Close-up Dialogue / Reaction)
                elif is_square:
                    rendered_tensor = render_square_reaction_11(
                        frame=frame,
                        cx_norm=target_cx if target_cx is not None else 0.5,
                        cy_norm=target_cy if target_cy is not None else 0.5,
                        target_w=target_w,
                        target_h=target_h
                    )
                # 1. Uncertainty Fallback: Emergency fallback strictly when explicitly specified by layout
                elif norm_layout and ("UNCERTAINTY" in norm_layout or "CANVAS_UNCERTAINTY_FIT" in norm_layout) and "PORTRAIT" not in norm_layout:
                    rendered_tensor = render_canvas_uncertainty_fit(
                        frame=frame,
                        target_w=target_w,
                        target_h=target_h
                    )
                # 2. Universal Monitor & Graphic Display: Complete 9:16 vertical crop centered on demonstrated UI/screen
                elif shot_mode in ("SHOT_GRAPHIC_FIT", "CANVAS_GRAPHIC_FIT") or (norm_layout and ("FOCAL_DISPLAY" in norm_layout or "CANVAS_GRAPHIC_FIT" in norm_layout or "CONTENT_FIT" in norm_layout or norm_layout in ("BROLL", "GRAPHIC", "FULL_SCREEN", "B_ROLL") or getattr(current_seg, "focal_target", None) == "FOCAL_DISPLAY")):
                    rendered_tensor = render_full_frame_topic_closeup(
                        frame=frame,
                        cx_norm=target_cx if target_cx is not None else 0.5,
                        cy_norm=target_cy if target_cy is not None else 0.5,
                        w_crop_norm=w_crop_norm,
                        h_crop_norm=h_crop_norm,
                        target_w=target_w,
                        target_h=target_h
                    )
                # 3. Dual-Pane Split Screen: Strictly requires verified distinct entities with >= 0.28 separation.
                #    If no verified separation, never duplicate the screen; route to 9:16 topic or speaker portrait.
                elif norm_layout and ("SPLIT" in norm_layout or norm_layout == "DUAL_PANE_SPLIT_SCREEN"):
                    is_screen_focal = getattr(current_seg, "focal_target", None) in ("FOCAL_DISPLAY", "SCREEN")
                    if abs(spk_cx - target_cx) >= 0.28 and not is_screen_focal:
                        rendered_tensor = render_dual_pane_split_screen(
                            frame=frame,
                            speaker_cx=spk_cx,
                            topic_cx=target_cx,
                            topic_cy=target_cy,
                            target_w=target_w,
                            target_h=target_h,
                            config=split_cfg
                        )
                    elif shot_mode == "SHOT_PORTRAIT_PAN":
                        rendered_tensor = render_smart_portrait_pan(
                            frame=frame,
                            cx_norm=cx_norm,
                            target_w=target_w,
                            target_h=target_h,
                            face_bbox=current_face_bbox,
                            target_bbox=current_target_bbox,
                            w_crop_norm=w_crop_norm,
                            h_crop_norm=h_crop_norm,
                            cy_norm=cy_norm,
                        )
                    else:
                        rendered_tensor = render_full_frame_topic_closeup(
                            frame=frame,
                            cx_norm=target_cx,
                            cy_norm=target_cy,
                            w_crop_norm=w_crop_norm,
                            h_crop_norm=h_crop_norm,
                            target_w=target_w,
                            target_h=target_h
                        )
                # 4. High-Confidence Human Speaker Portrait: Centered horizontally with OSQP trajectory & adaptive headroom
                elif shot_mode == "SHOT_PORTRAIT_PAN" or (norm_layout and ("SPEAKER" in norm_layout or norm_layout in ("FULL_FRAME_SPEAKER_TIGHT", "SMART_PORTRAIT_PAN", "SHOT_PORTRAIT_PAN"))):
                    rendered_tensor = render_smart_portrait_pan(
                        frame=frame,
                        cx_norm=cx_norm,
                        target_w=target_w,
                        target_h=target_h,
                        face_bbox=current_face_bbox,
                        target_bbox=current_target_bbox,
                        w_crop_norm=w_crop_norm,
                        h_crop_norm=h_crop_norm,
                        cy_norm=cy_norm,
                    )
                # 5. Non-Screen Physical Object Close-up
                elif norm_layout and ("TOPIC" in norm_layout or "CLOSEUP" in norm_layout or norm_layout in ("FULL_FRAME_TOPIC_CLOSEUP", "TOPIC_FOCAL")):
                    rendered_tensor = render_full_frame_topic_closeup(
                        frame=frame,
                        cx_norm=target_cx,
                        cy_norm=target_cy,
                        w_crop_norm=w_crop_norm,
                        h_crop_norm=h_crop_norm,
                        target_w=target_w,
                        target_h=target_h
                    )
                # 6. Default Fallback
                else:
                    rendered_tensor = render_smart_portrait_pan(
                        frame=frame,
                        cx_norm=cx_norm,
                        target_w=target_w,
                        target_h=target_h,
                        face_bbox=current_face_bbox,
                        target_bbox=current_target_bbox,
                        w_crop_norm=w_crop_norm,
                        h_crop_norm=h_crop_norm,
                        cy_norm=cy_norm,
                    )
                # Subtitle Anchor: In 3-Zone mode, anchor subtitles in lower third of widescreen scene
                if is_3zone:
                    fg_h_calc = int(round(float(src_h) * (float(target_w) / float(src_w))))
                    start_y_fg = (target_h - fg_h_calc) // 2
                    sub_baseline_y = float(start_y_fg + int(fg_h_calc * 0.84))
                else:
                    sub_baseline_y = float(target_h) * 0.65

                processed = (rendered_tensor.squeeze(0).permute(1, 2, 0) * 255.0).byte()

                # Subtitle Compositor (Premultiplied Alpha Porter-Duff Over)
                if self.subtitle_compositor and self.job.transcript_words:
                    frame_float = processed.unsqueeze(0).float() / 255.0
                    w_words = self.job.transcript_words
                    w_first = w_words[0]
                    w_min = float(w_first.get("start", 0.0) if isinstance(w_first, dict) else getattr(w_first, "start", 0.0))
                    first_seg_s = getattr(self.clip.segments[0], "segment_start", 0.0) if hasattr(self.clip.segments[0], "segment_start") else self.clip.segments[0].get("segment_start", 0.0)

                    # Accurately detect whether word timestamps are in absolute video time or 0-based
                    if w_min >= (first_seg_s - 5.0) and w_min > 5.0:
                        lookup_time = original_time
                    else:
                        lookup_time = stitched_time

                    processed_with_subs = self.subtitle_compositor.composite_frame(
                        frame=frame_float,
                        timestamp=lookup_time,
                        words=self.job.transcript_words,
                        target_w=target_w,
                        target_h=target_h,
                        baseline_y=sub_baseline_y
                    )
                    processed_final = (processed_with_subs.squeeze(0) * 255.0).byte().clone()
                else:
                    processed_final = processed

                # 3-Zone Top Hook Banner & Bottom Context Punchline Compositing
                if self.subtitle_compositor and (top_banner_rgba is not None or bottom_banner_rgba is not None):
                    frame_float_banner = processed_final.unsqueeze(0).float() / 255.0
                    fg_h_calc = int(round(float(src_h) * (float(target_w) / float(src_w))))
                    start_y_fg = (target_h - fg_h_calc) // 2
                    end_y_fg = start_y_fg + fg_h_calc

                    if top_banner_rgba is not None:
                        # Zone 1 (Top): Center vertically within the top letterbox space [0, start_y_fg]
                        y_top_center = max(110, start_y_fg // 2)
                        frame_float_banner = self.subtitle_compositor.composite_banner(
                            frame=frame_float_banner,
                            banner_rgba=top_banner_rgba,
                            y_center=y_top_center,
                            target_w=target_w,
                            target_h=target_h
                        )
                    if bottom_banner_rgba is not None:
                        # Zone 3 (Bottom): Center vertically within the bottom letterbox space [end_y_fg, target_h]
                        y_bottom_center = min(target_h - 100, end_y_fg + (target_h - end_y_fg) // 2 - 10)
                        frame_float_banner = self.subtitle_compositor.composite_banner(
                            frame=frame_float_banner,
                            banner_rgba=bottom_banner_rgba,
                            y_center=y_bottom_center,
                            target_w=target_w,
                            target_h=target_h
                        )
                    processed_final = (frame_float_banner.squeeze(0) * 255.0).byte().clone()

                # Bottom Neon Gradient Retention Scrubber (#38BDF8 cyan -> #CCFF00 electric lime)
                if clip_total_duration > 0.0:
                    prog = min(1.0, max(0.0, stitched_time / clip_total_duration))
                    bar_w = min(target_w, max(0, int(round(target_w * prog))))
                    if bar_w > 0:
                        processed_final[target_h-3:target_h, 0:bar_w, :] = full_grad_line[:, :bar_w, :]

                # Write to target render slot
                self.render_slots[slot].copy_(processed_final, non_blocking=True)
                
                # Record inference completion event
                self.inference_events[slot].record()
                self.inference_to_encode.put(slot)

                frame_idx += 1
                
        except Exception as e:
            logger.critical(f"HARDWARE TRACE - Inference thread failed: {e}", exc_info=True)
            self.errors.append(f"HARDWARE TRACE - Inference thread error: {e}")
            self.stop_event.set()
        finally:
            self.inference_to_encode.put(None)  # Sentinel
            for _ in range(RING_BUFFER_SIZE):
                try:
                    self.empty_slots.release()
                except ValueError:
                    pass
            self.inference_done.set()

    # ─── Thread 3: Encode Thread ─────────────────────────────────────────────

    def _encode_thread(self, wav_path: str, output_path: str, target_w: int, target_h: int, codec_to_use: str):
        try:
            total_duration = sum([
                (s.get("segment_end", 0.0) - s.get("segment_start", 0.0)) if isinstance(s, dict)
                else (s.segment_end - s.segment_start)
                for s in self.clip.segments
            ])
            bgm_file = getattr(self.job, "bgm_path", None) or os.getenv("AETHER_BGM_FILE", None)
            has_bgm = bool(bgm_file and os.path.exists(bgm_file))

            cmd = [
                "ffmpeg", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{target_w}x{target_h}", "-r", str(self.job.target_fps),
                "-i", "pipe:0",
                "-i", wav_path,
            ]

            if has_bgm:
                cmd += [
                    "-stream_loop", "-1", "-i", bgm_file,
                    "-filter_complex",
                    "[1:a]asplit=2[sc][speech];[2:a]volume=0.25[bgm];[bgm][sc]sidechaincompress=threshold=0.08:ratio=5:attack=150:release=450[ducked_bgm];[speech][ducked_bgm]amix=inputs=2:duration=first:dropout_transition=2[aout]",
                    "-map", "0:v", "-map", "[aout]",
                ]
                logger.info(f"[Clip {self.idx}] Mixing auto-ducked background music: {os.path.basename(bgm_file)}")
            else:
                cmd += [
                    "-map", "0:v", "-map", "1:a",
                ]

            cmd += ["-c:v", codec_to_use]

            if codec_to_use == "av1_nvenc":
                cmd += ["-preset", "p7", "-tune", "hq", "-b:v", "4M", "-maxrate", "6M", "-bufsize", "8M", "-pix_fmt", "yuv420p"]
            elif "nvenc" in codec_to_use:
                cmd += ["-preset", "p4", "-tune", "hq", "-b:v", "6M", "-maxrate", "9M", "-bufsize", "12M", "-pix_fmt", "yuv420p"]
            else:
                cmd += ["-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p"]

            if total_duration > 0:
                cmd += ["-t", f"{total_duration:.3f}"]

            cmd += [
                "-c:a", "aac", "-b:a", "128k",
                "-movflags", "+faststart",
                output_path
            ]

            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

            while not self.stop_event.is_set():
                try:
                    slot = self.inference_to_encode.get(timeout=0.2)
                except queue.Empty:
                    if self.inference_done.is_set() and self.inference_to_encode.empty():
                        break
                    continue
                if slot is None:
                    break

                # Wait for inference processing to finish on GPU
                self.inference_events[slot].synchronize()

                # Copy processed vertical frame to host CPU and write to pipe
                cpu_bytes = self.render_slots[slot].cpu().numpy().tobytes()
                try:
                    proc.stdin.write(cpu_bytes)
                except (BrokenPipeError, IOError):
                    self.stop_event.set()
                    self.empty_slots.release()
                    break

                # Free the slot back to decode thread
                self.empty_slots.release()

            try:
                proc.stdin.close()
            except (BrokenPipeError, IOError):
                pass
            stderr_output = proc.stderr.read().decode('utf-8', errors='ignore')
            proc.wait()

            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg encoding failed with returncode {proc.returncode}: {stderr_output}")

        except Exception as e:
            logger.critical(f"HARDWARE TRACE - Encode thread failed: {e}", exc_info=True)
            self.errors.append(f"HARDWARE TRACE - Encode thread error: {e}")
            self.stop_event.set()
        finally:
            self.stop_event.set()
            for _ in range(RING_BUFFER_SIZE):
                try:
                    self.empty_slots.release()
                except ValueError:
                    pass
            self.encode_done.set()

    def _find_peak_expression_timestamp(self) -> float:
        """Finds the optimal timestamp within the 0.5s - 4.5s Hook window with peak facial/gestural energy.

        Evaluates:
        1. Mouth openness / facial expression spread from facial keypoints (0, 1, 2)
        2. Gestural apex / hand elevation from wrist keypoints (9, 10)
        3. High human detection confidence (>= 0.40)
        Falls back to 1.5s (peak hook impact) if no spatial events exist.
        """
        spatial_events = getattr(self.job, "spatial_events", [])
        if not spatial_events:
            return 1.5

        hook_events = []
        for pe in spatial_events:
            ts = float(pe.get("timestamp", 0.0) if isinstance(pe, dict) else getattr(pe, "timestamp", 0.0))
            if 0.5 <= ts <= 4.5:
                hook_events.append(pe)

        if not hook_events:
            return 1.5

        best_score = -1.0
        best_ts = 1.5

        for pe in hook_events:
            conf = float(pe.get("confidence", 0.0) if isinstance(pe, dict) else getattr(pe, "confidence", 0.0))
            lbl = str(pe.get("label", "") if isinstance(pe, dict) else getattr(pe, "label", "")).lower()
            if lbl not in ("person", "face", "human") or conf < 0.35:
                continue

            kpts = pe.get("keypoints", []) if isinstance(pe, dict) else getattr(pe, "keypoints", [])
            ts = float(pe.get("timestamp", 1.5) if isinstance(pe, dict) else getattr(pe, "timestamp", 1.5))

            score = conf * 0.40
            if kpts and len(kpts) >= 11:
                # Gestural apex: wrist elevation above hips / shoulders
                for wrist_idx in (9, 10):
                    if wrist_idx < len(kpts) and len(kpts[wrist_idx]) >= 2:
                        wy = kpts[wrist_idx][1]
                        if wy < 0.65:
                            score += 0.30
                # Facial openness
                if len(kpts[0]) >= 2:
                    score += 0.30

            if score > best_score:
                best_score = score
                best_ts = ts

        return best_ts

    def _generate_thumbnail(self, source_path: str):
        """Extracts an optimal viral thumbnail frame with peak expression in the hook window."""
        try:
            thumb_time_stitched = self._find_peak_expression_timestamp()

            # Map stitched offset to original source video timeline
            thumb_time_original = self.clip.segments[0].segment_start if not isinstance(self.clip.segments[0], dict) else self.clip.segments[0].get("segment_start", 0.0)
            current_offset = 0.0
            for seg in self.clip.segments:
                seg_start = seg.segment_start if not isinstance(seg, dict) else seg.get("segment_start", 0.0)
                seg_end = seg.segment_end if not isinstance(seg, dict) else seg.get("segment_end", 0.0)
                dur = seg_end - seg_start
                if current_offset <= thumb_time_stitched <= current_offset + dur:
                    thumb_time_original = seg_start + (thumb_time_stitched - current_offset)
                    break
                current_offset += dur

            thumb_path = os.path.join(self.job.output_dir, f"thumbnail_{self.idx}.jpg")
            cover_path = os.path.join(self.job.output_dir, f"cover_thumbnail_{self.idx}.jpg")

            thumb_cmd = [
                "ffmpeg", "-y",
                "-ss", f"{thumb_time_original:.3f}",
                "-i", source_path,
                "-vframes", "1",
                "-q:v", "2",
                thumb_path
            ]
            subprocess.run(thumb_cmd, check=True,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            if os.path.exists(thumb_path):
                import shutil
                shutil.copy2(thumb_path, cover_path)
                logger.info(f"[Clip {self.idx}] Peak expression thumbnail generated: {thumb_path}")
            else:
                logger.warning(f"[Clip {self.idx}] Thumbnail generation failed silently.")
        except Exception as e:
            logger.warning(f"[Clip {self.idx}] Thumbnail generation error: {e}")


# ─── Render Spoke ────────────────────────────────────────────────────────────

class RenderSpoke:
    """NATS consumer that renders short-form clips using the three-thread GPU pipeline."""

    def __init__(self, nats_url: str):
        self.nats_url = nats_url
        self.nc = None
        self.js = None

    async def run(self):
        """Connects to NATS JetStream and listens for rendering jobs."""
        logger.info(f"Connecting to NATS at {self.nats_url}...")
        self.nc = await nats.connect(self.nats_url)
        self.js = self.nc.jetstream()

        # Durable pull subscription with hardened config
        sub = await self.js.subscribe(
            subject=VIDEO_RENDER,
            durable="render_spoke",
            config=ConsumerConfig(ack_wait=600.0, max_ack_pending=12)
        )

        logger.info(f"Subscribed to '{VIDEO_RENDER}' as durable subscription. Awaiting jobs...")

        try:
            async for msg in sub.messages:
                try:
                    payload = json.loads(msg.data.decode("utf-8"))
                    job = RenderJob(**payload)

                    # Execute the three-thread render pipeline
                    pipeline = ThreeThreadRenderPipeline(job)
                    success, output_path = await asyncio.to_thread(pipeline.execute)

                    # Publish status report
                    status_payload = {
                        "source_path": job.source_path,
                        "clip_index": job.clip_index,
                        "status": "success" if success else "failed",
                        "error": "" if success else "; ".join(pipeline.errors) or "Render failed."
                    }

                    await self.js.publish(PIPELINE_STATUS,
                                         json.dumps(status_payload).encode("utf-8"))
                    logger.info(f"Published render status for clip {job.clip_index}: "
                               f"{status_payload['status']}")

                    await msg.ack()
                except Exception as e:
                    logger.error(f"Error processing render job: {str(e)}", exc_info=True)
                    await msg.nak()
        except asyncio.CancelledError:
            logger.info("Render Spoke cancelled, closing...")
        finally:
            if self.nc:
                await self.nc.close()


if __name__ == "__main__":
    nats_url = os.getenv("NATS_URL", "nats://localhost:4222")
    spoke = RenderSpoke(nats_url)
    try:
        asyncio.run(spoke.run())
    except KeyboardInterrupt:
        logger.info("Shutdown requested.")
