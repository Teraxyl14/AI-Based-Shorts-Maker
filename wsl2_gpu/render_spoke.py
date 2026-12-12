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
from shared.paths import MODEL_CACHE_DIR, TMP_DIR, configure_m_drive_isolation
from shared.schemas import RenderJob
from shared.nats_subjects import VIDEO_RENDER, PIPELINE_STATUS
from wsl2_gpu.media_tools import (
    resolve_ffmpeg,
    probe_dimensions as mt_probe_dimensions,
    check_nvdec_available,
)
from wsl2_gpu.trajectory_solver import solve_trajectory, ITEM_LABELS, CLUTTER_LABELS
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
    target_aspect = float(target_w) / float(target_h)

    if w_crop_norm is not None and h_crop_norm is not None and 0.1 <= w_crop_norm <= 1.0 and 0.1 <= h_crop_norm <= 1.0:
        crop_h_f = min(float(src_h), max(16.0, h_crop_norm * float(src_h)))
        crop_w_f = crop_h_f * target_aspect
        if crop_w_f > float(src_w):
            crop_w_f = float(src_w)
            crop_h_f = crop_w_f / target_aspect
    else:
        crop_h_f = float(src_h)
        crop_w_f = min(float(src_w), crop_h_f * target_aspect)
        if crop_w_f < crop_h_f * target_aspect - 0.5:
            crop_h_f = crop_w_f / target_aspect

    # Maintain strict target aspect parity within 1px to prevent zoom breathing/shimmer
    cw_int = max(2, min(src_w, int(round(crop_w_f))))
    ch_int = max(2, min(src_h, int(round(float(cw_int) / target_aspect))))
    if ch_int > src_h:
        ch_int = src_h
        cw_int = max(2, min(src_w, int(round(float(ch_int) * target_aspect))))
    # Enforce exact parity within 1px
    expected_cw = int(round(float(ch_int) * target_aspect))
    if abs(cw_int - expected_cw) > 1 and expected_cw <= src_w:
        cw_int = max(2, expected_cw)

    # Horizontal & vertical crop placement based on smooth POI trajectory
    x_center = cx_norm * float(src_w)
    x0 = max(0, min(src_w - cw_int, int(round(x_center - cw_int / 2.0))))
    x1 = x0 + cw_int

    # Face-containment safety guard: never slice a verified speaker's face at the crop edge
    if face_bbox is not None and len(face_bbox) >= 4:
        face_cx_norm = float(face_bbox[0])
        face_w_norm = max(0.0, float(face_bbox[2]))
        face_conf_ok = True if len(face_bbox) < 5 else (float(face_bbox[4]) >= 0.35)
        if face_conf_ok and 0.0 <= face_cx_norm <= 1.0:
            face_cx_px = face_cx_norm * float(src_w)
            face_w_px = min(float(cw_int) * 0.55, max(float(cw_int) * 0.22, face_w_norm * float(src_w)))
            margin = min(float(cw_int) * 0.34, max(float(cw_int) * 0.22, face_w_px * 0.70))
            if face_cx_px < float(x0) + margin:
                x0 = max(0, min(src_w - cw_int, int(round(face_cx_px - margin))))
            elif face_cx_px > float(x0 + cw_int) - margin:
                x0 = max(0, min(src_w - cw_int, int(round(face_cx_px + margin - float(cw_int)))))
            x1 = x0 + cw_int

    if ch_int < src_h:
        y_center = (cy_norm if cy_norm is not None else 0.5) * float(src_h)
        y0 = max(0, min(src_h - ch_int, int(round(y_center - ch_int / 2.0))))
        y1 = y0 + ch_int
    else:
        y0 = 0
        y1 = src_h

    cropped = frame[:, :, y0:y1, x0:x1]
    try:
        resized = torch.nn.functional.interpolate(
            cropped, size=(target_h, target_w), mode='bicubic', align_corners=False, antialias=True
        ).clamp(0.0, 1.0)
    except TypeError:
        resized = torch.nn.functional.interpolate(
            cropped, size=(target_h, target_w), mode='bicubic', align_corners=False
        ).clamp(0.0, 1.0)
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
    try:
        layer2 = torch.nn.functional.interpolate(
            frame, size=(fg_h, fg_w), mode='bicubic', align_corners=False, antialias=True
        ).clamp(0.0, 1.0)
    except TypeError:
        layer2 = torch.nn.functional.interpolate(
            frame, size=(fg_h, fg_w), mode='bicubic', align_corners=False
        ).clamp(0.0, 1.0)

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
    try:
        layer2 = torch.nn.functional.interpolate(
            frame, size=(fg_h, fg_w), mode='bicubic', align_corners=False, antialias=True
        ).clamp(0.0, 1.0)
    except TypeError:
        layer2 = torch.nn.functional.interpolate(
            frame, size=(fg_h, fg_w), mode='bicubic', align_corners=False
        ).clamp(0.0, 1.0)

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
    try:
        fg_sq = torch.nn.functional.interpolate(
            cropped_sq, size=(sq_target, sq_target), mode='bicubic', align_corners=False, antialias=True
        ).clamp(0.0, 1.0)
    except TypeError:
        fg_sq = torch.nn.functional.interpolate(
            cropped_sq, size=(sq_target, sq_target), mode='bicubic', align_corners=False
        ).clamp(0.0, 1.0)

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

STRICT_FACE_LABELS = frozenset({"face", "head", "face_detection"})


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


def _is_dark_edge_monitor_or_uninformative(
    frame: torch.Tensor,
    bbox: Optional[Tuple[float, ...]],
    label: Optional[str] = None,
    target_type: Optional[str] = None,
) -> bool:
    """Detects dark rear monitor housings (especially edge-clipped) or unlit screens
    so FULL_FRAME_TOPIC_CLOSEUP / split-screen never zooms into a black monitor back.
    """
    if frame is None or frame.dim() != 4 or bbox is None or len(bbox) < 4:
        return False
    lbl_l = (label or "").lower().strip()
    t_type = (target_type or "").upper().strip()
    if lbl_l not in SCREEN_DETECTION_LABELS and t_type != "SCREEN":
        return False

    _, _, src_h, src_w = frame.shape
    cx = float(bbox[0])
    cy = float(bbox[1])
    bw = float(bbox[2])
    bh = float(bbox[3])
    x_min = cx - bw / 2.0
    x_max = cx + bw / 2.0
    is_edge_clipped = (bw < 0.60) and (x_min <= 0.015 or x_max >= 0.985)

    rx0 = max(0, min(src_w - 1, int(round((cx - bw / 2.0) * src_w))))
    rx1 = max(rx0 + 1, min(src_w, int(round((cx + bw / 2.0) * src_w))))
    ry0 = max(0, min(src_h - 1, int(round((cy - bh / 2.0) * src_h))))
    ry1 = max(ry0 + 1, min(src_h, int(round((cy + bh / 2.0) * src_h))))

    with torch.no_grad():
        roi = frame[:, :, ry0:ry1, rx0:rx1]
        roi_lum = 0.299 * roi[:, 0:1] + 0.587 * roi[:, 1:2] + 0.114 * roi[:, 2:3]
        mean_lum = float(roi_lum.mean().item())
        bright_px_frac = float((roi_lum > 0.55).float().mean().item())

    if is_edge_clipped and mean_lum < 0.35 and bright_px_frac < 0.10:
        return True
    if mean_lum < 0.22 and bright_px_frac < 0.04:
        return True
    return False


def _is_fullscreen_text_article(frame: torch.Tensor) -> bool:
    """Detects bright/light-neutral full-screen webpage, article, or document UIs
    with horizontal text density spanning across the frame.
    """
    if frame is None or frame.dim() != 4:
        return False
    _, _, src_h, src_w = frame.shape
    if src_w <= src_h:
        return False

    with torch.no_grad():
        small = torch.nn.functional.interpolate(
            frame, size=(135, 240), mode="bilinear", align_corners=False
        )
        y_lum = 0.299 * small[:, 0:1] + 0.587 * small[:, 1:2] + 0.114 * small[:, 2:3]
        gx = torch.abs(y_lum[:, :, :-1, 1:] - y_lum[:, :, :-1, :-1])
        gy = torch.abs(y_lum[:, :, 1:, :-1] - y_lum[:, :, :-1, :-1])
        strong_edges = float(((gx > 0.08) | (gy > 0.08)).float().mean().item())
        bright_frac = float((y_lum > 0.76).float().mean().item())
        sat = torch.max(small, dim=1, keepdim=True)[0] - torch.min(small, dim=1, keepdim=True)[0]
        light_neutral_frac = float(((y_lum > 0.64) & (sat < 0.16)).float().mean().item())
        edge_map = (gx > 0.07) | (gy > 0.07)
        mid_edges = edge_map[:, :, 15:119, :].float()
        col_active_frac = float((mid_edges.mean(dim=2) > 0.03).float().mean().item())
        row_active_frac = float((mid_edges.mean(dim=3) > 0.03).float().mean().item())

    if light_neutral_frac >= 0.48 and col_active_frac >= 0.48 and row_active_frac >= 0.25 and strong_edges >= 0.018:
        return True
    if bright_frac >= 0.55 and col_active_frac >= 0.40 and strong_edges >= 0.018:
        return True
    return False


def _is_widescreen_screencast_or_graphic(
    frame: torch.Tensor,
    current_face_bbox: Optional[Tuple[float, ...]],
    current_target_bbox: Optional[Tuple[float, ...]],
    current_target_label: Optional[str] = None,
) -> bool:
    """Fast GPU tensor check to detect widescreen webpages, UI dialogs, spec cards,
    articles, or YouTube end-cards when no verified human face is present.
    """
    if current_face_bbox is not None:
        return False

    if current_target_bbox is not None and len(current_target_bbox) >= 4:
        cy_t = float(current_target_bbox[1])
        bw = float(current_target_bbox[2])
        lbl_l = (current_target_label or "").lower().strip()
        if (bw >= 0.36 or lbl_l in SCREEN_DETECTION_LABELS) and lbl_l not in CLUTTER_LABELS:
            return True
        if lbl_l in ("keyboard", "mouse") and cy_t > 0.80 and bw < 0.25:
            return True

    if frame is None or frame.dim() != 4:
        return False
    _, _, src_h, src_w = frame.shape
    if src_w <= src_h:
        return False

    with torch.no_grad():
        small = torch.nn.functional.interpolate(
            frame, size=(135, 240), mode="bilinear", align_corners=False
        )
        y_lum = 0.299 * small[:, 0:1] + 0.587 * small[:, 1:2] + 0.114 * small[:, 2:3]
        gx = torch.abs(y_lum[:, :, :-1, 1:] - y_lum[:, :, :-1, :-1])
        gy = torch.abs(y_lum[:, :, 1:, :-1] - y_lum[:, :, :-1, :-1])

        strong_edges = float(((gx > 0.08) | (gy > 0.08)).float().mean().item())
        axis_aligned = float(
            (((gx > 0.08) & (gy < 0.02)) | ((gy > 0.08) & (gx < 0.02))).float().mean().item()
        )
        axis_ratio = axis_aligned / max(1e-5, strong_edges)
        bright_frac = float((y_lum > 0.78).float().mean().item())
        flat_frac = float(((gx < 0.02) & (gy < 0.02)).float().mean().item())

        sat = torch.max(small, dim=1, keepdim=True)[0] - torch.min(small, dim=1, keepdim=True)[0]
        light_neutral_frac = float(((y_lum > 0.62) & (sat < 0.18)).float().mean().item())
        edge_map = (gx > 0.07) | (gy > 0.07)
        mid_edges = edge_map[:, :, 15:119, :].float()
        col_active_frac = float((mid_edges.mean(dim=2) > 0.03).float().mean().item())
        row_active_frac = float((mid_edges.mean(dim=3) > 0.03).float().mean().item())

    if bright_frac >= 0.45 and strong_edges >= 0.020:
        return True
    if light_neutral_frac >= 0.38 and strong_edges >= 0.018 and col_active_frac >= 0.45:
        return True
    if flat_frac >= 0.40 and col_active_frac >= 0.55 and row_active_frac >= 0.25 and strong_edges >= 0.020:
        return True
    if flat_frac >= 0.52 and axis_ratio >= 0.46 and strong_edges >= 0.018:
        return True
    if axis_aligned >= 0.018 and axis_ratio >= 0.52 and strong_edges >= 0.025:
        return True
    return False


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

    def _map_original_to_stitched(
        self,
        original_ts: float,
        segments: List[Any],
        already_stitched: bool = False,
    ) -> Optional[float]:
        stitched_offset = 0.0
        total_dur = sum(
            (seg.segment_end - seg.segment_start) if hasattr(seg, "segment_end")
            else (seg.get("segment_end", 0.0) - seg.get("segment_start", 0.0))
            for seg in segments
        )
        if already_stitched:
            if 0.0 <= original_ts <= total_dur + 0.5:
                return original_ts
            return None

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
        configure_m_drive_isolation()
        output_path = os.path.join(self.job.output_dir, f"short_{self.idx}.mp4")
        os.makedirs(self.job.output_dir, exist_ok=True)
        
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
                        wm = WhisperModel(model_id, device=dev, compute_type=compute_t, download_root=MODEL_CACHE_DIR)
                    except Exception:
                        try:
                            wm = WhisperModel("medium", device=dev, compute_type=compute_t, download_root=MODEL_CACHE_DIR)
                        except Exception:
                            wm = WhisperModel("base", device=dev, compute_type=compute_t, download_root=MODEL_CACHE_DIR)

                    clean_lang = os.getenv("AETHER_WHISPER_LANGUAGE")
                    if clean_lang in (None, "", "auto"):
                        clean_lang = None
                    else:
                        clean_lang = str(clean_lang).strip().lower()
                    fname_lower = os.path.basename(self.job.source_path).lower()
                    is_indic_hint = (clean_lang in ("hi", "hinglish")) or any(
                        k in fname_lower for k in ("ravi", "gupta", "standup", "stand-up", "comedy", "hindi", "hinglish", "indian")
                    )
                    if is_indic_hint:
                        init_prompt = (
                            "नमस्ते! The following audio is Hindi, English, and Hinglish dialogue or stand-up comedy. "
                            "Transcribe verbatim in natural Devanagari script for Hindi words and Latin script for English loanwords without translating."
                        )
                    else:
                        init_prompt = "Transcribe the audio verbatim in its native spoken language without translating."
                    fw_lang = "hi" if clean_lang == "hinglish" else clean_lang
                    w_segs, _ = wm.transcribe(
                        stitched_audio_path,
                        word_timestamps=True,
                        language=fw_lang,
                        initial_prompt=init_prompt
                    )
                    auto_words = []
                    for s in w_segs:
                        for w in s.words:
                            auto_words.append({
                                "word": w.word,
                                "start": float(w.start),
                                "end": float(w.end),
                                "confidence": float(w.probability),
                                "_stitched": True,
                                "already_normalized": True,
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

            any_spatial_stitched = False
            for pe in spatial_events:
                ts = pe.get("timestamp", 0.0) if isinstance(pe, dict) else getattr(pe, "timestamp", 0.0)
                is_stitched_ev = bool(
                    (pe.get("_stitched") or pe.get("already_normalized"))
                    if isinstance(pe, dict)
                    else (getattr(pe, "_stitched", False) or getattr(pe, "already_normalized", False))
                )
                if is_stitched_ev:
                    any_spatial_stitched = True
                stitched_ts = self._map_original_to_stitched(ts, segs, already_stitched=is_stitched_ev)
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
                    pose_local = os.path.join(MODEL_CACHE_DIR, "yolo11s-pose.pt")
                    pose_m = YOLO(pose_local if os.path.exists(pose_local) else "yolo11s-pose.pt")
                    ffmpeg_bin = resolve_ffmpeg()
                    nvdec_ok = check_nvdec_available()
                    for seg in segs:
                        s_start = seg.segment_start if hasattr(seg, "segment_start") else seg.get("segment_start", 0.0)
                        s_end = seg.segment_end if hasattr(seg, "segment_end") else seg.get("segment_end", 0.0)
                        sample_rate = 6
                        seg_dur = max(0.01, float(s_end) - float(s_start))
                        f_bytes = 960 * 540 * 3
                        decoded_raw_frames: List[bytes] = []
                        for use_nvdec in ([True, False] if nvdec_ok else [False]):
                            cmd_p = [ffmpeg_bin, "-y"]
                            if use_nvdec:
                                cmd_p += ["-hwaccel", "nvdec"]
                            cmd_p += [
                                "-ss", f"{s_start:.3f}", "-t", f"{seg_dur:.3f}",
                                "-i", self.job.source_path,
                                "-r", str(sample_rate), "-s", "960x540",
                                "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"
                            ]
                            proc_p = subprocess.Popen(cmd_p, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                            decoded_raw_frames = []
                            while True:
                                raw_f = proc_p.stdout.read(f_bytes)
                                if not raw_f or len(raw_f) < f_bytes:
                                    break
                                decoded_raw_frames.append(raw_f)
                            proc_p.stdout.close()
                            proc_p.wait()
                            if decoded_raw_frames or not use_nvdec:
                                break
                        for f_i, raw_f in enumerate(decoded_raw_frames):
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

                                has_front_face = False
                                if kpts_list and len(kpts_list) >= 7:
                                    valid_face = [kp for kp in kpts_list[:3] if len(kp) >= 2 and (len(kp) < 3 or kp[2] >= 0.20)]
                                    if valid_face:
                                        head_cx = sum(kp[0] for kp in valid_face) / len(valid_face)
                                        head_cy = sum(kp[1] for kp in valid_face) / len(valid_face)
                                        has_front_face = True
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

                                if has_front_face:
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
                
            cuts_already_stitched = any_spatial_stitched or bool(getattr(self.job, "crop_path_data", None))
            for c in getattr(self.job, "scene_cut_frames", []):
                orig_ts = c / float(self.job.target_fps)
                stitched_ts = self._map_original_to_stitched(orig_ts, segs, already_stitched=cuts_already_stitched)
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
                        src_width=float(src_w),
                        src_height=float(src_h),
                        crop_width=float(src_h) * (9.0 / 16.0),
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

            stitched_segments: List[Tuple[float, float, np.ndarray]] = []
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
                    resolve_ffmpeg(), "-y",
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
                start_sample = max(0, min(len(seg_data) - 1, start_sample)) if len(seg_data) > 0 else 0
                start_zc = find_zero_crossing(seg_data, start_sample) if len(seg_data) > 1 else 0
                target_end = min(len(seg_data), start_zc + expected_samples)
                end_zc = find_zero_crossing(seg_data, target_end) if len(seg_data) > 1 else target_end
                if end_zc <= start_zc:
                    end_zc = min(len(seg_data), start_zc + expected_samples)

                chunk = seg_data[start_zc:end_zc].copy()
                cumulative_drift_samples += (len(chunk) - expected_samples)
                stitched_segments.append((float(start_time), float(end_time), chunk))

            # Apply ~40ms raised-cosine fade-out/fade-in across non-contiguous stitched seams to prevent clicks/pops
            fade_samples_target = int(round(0.040 * framerate))
            for k in range(len(stitched_segments) - 1):
                _, cur_end_s, cur_chunk = stitched_segments[k]
                next_start_s, _, next_chunk = stitched_segments[k + 1]
                if abs(next_start_s - cur_end_s) > 0.05:
                    fn_out = min(fade_samples_target, len(cur_chunk) // 4)
                    if fn_out > 1:
                        ramp_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fn_out, dtype=np.float64)))
                        cur_chunk[-fn_out:] = np.round(cur_chunk[-fn_out:].astype(np.float64) * ramp_out).astype(np.int16)
                    fn_in = min(fade_samples_target, len(next_chunk) // 4)
                    if fn_in > 1:
                        ramp_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fn_in, dtype=np.float64)))
                        next_chunk[:fn_in] = np.round(next_chunk[:fn_in].astype(np.float64) * ramp_in).astype(np.int16)

            stitched_audio = [c for _, _, c in stitched_segments]
            final_audio = np.concatenate(stitched_audio) if stitched_audio else np.array([], dtype=np.int16)
            total_clip_dur = sum(
                max(0.0, float(getattr(seg, "segment_end", 0.0) if hasattr(seg, "segment_end") else seg.get("segment_end", 0.0))
                    - float(getattr(seg, "segment_start", 0.0) if hasattr(seg, "segment_start") else seg.get("segment_start", 0.0)))
                for seg in segments
            )
            expected_total_samples = int(round(total_clip_dur * framerate))
            if expected_total_samples > 0:
                if len(final_audio) > expected_total_samples:
                    final_audio = final_audio[:expected_total_samples]
                elif len(final_audio) < expected_total_samples:
                    pad_len = expected_total_samples - len(final_audio)
                    final_audio = np.concatenate([final_audio, np.zeros(pad_len, dtype=np.int16)])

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
        """Queries width and height of the video file via media_tools."""
        try:
            return mt_probe_dimensions(video_path)
        except Exception as e:
            logger.error(f"[Clip {self.idx}] Video dimension probe failed: {e}")
            return 0, 0

    def _detect_best_hardware_encoder(self) -> str:
        """Detects best hardware NVENC encoder supported on the host GPU (tested with 1080x1920)."""
        if not torch.cuda.is_available():
            logger.info(f"[Clip {self.idx}] CUDA unavailable; using libx264 software encoder.")
            return "libx264"
        ffmpeg_bin = resolve_ffmpeg()
        for enc in ["h264_nvenc", "hevc_nvenc", "av1_nvenc"]:
            try:
                cmd = [
                    ffmpeg_bin, "-y",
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
            ffmpeg_bin = resolve_ffmpeg()
            nvdec_ok = check_nvdec_available()
            target_fps = float(self.job.target_fps)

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

            total_clip_dur = sum(max(0.0, e - s) for s, e in continuous_intervals)
            expected_total_frames = int(round(total_clip_dur * target_fps))
            frame_bytes = src_w * src_h * 3
            last_arr: Optional[np.ndarray] = None

            def _emit_frame(arr_u8: np.ndarray) -> bool:
                nonlocal slot
                acquired = False
                while not self.stop_event.is_set():
                    if self.empty_slots.acquire(timeout=0.1):
                        acquired = True
                        break
                if not acquired or self.stop_event.is_set():
                    return False
                cpu_tensor = torch.from_numpy(arr_u8)
                self.decode_slots[slot].copy_(cpu_tensor, non_blocking=True)
                self.decode_events[slot].record()
                self.decode_to_inference.put(slot)
                slot = (slot + 1) % RING_BUFFER_SIZE
                self.frame_count += 1
                return True

            for int_idx, (int_start, int_end) in enumerate(continuous_intervals):
                int_dur = max(0.01, float(int_end) - float(int_start))
                expected_int_frames = int(round(int_dur * target_fps))
                if int_idx == len(continuous_intervals) - 1 and expected_total_frames > 0:
                    expected_int_frames = max(0, expected_total_frames - self.frame_count)

                attempts = [True, False] if nvdec_ok else [False]
                interval_emitted = 0

                for use_nvdec in attempts:
                    cmd = [ffmpeg_bin, "-y"]
                    if use_nvdec:
                        cmd += ["-hwaccel", "nvdec", "-extra_hw_frames", "2"]
                    cmd += [
                        "-ss", f"{int_start:.3f}",
                        "-t", f"{int_dur:.3f}",
                        "-i", source_path,
                        "-r", str(self.job.target_fps),
                        "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "pipe:1"
                    ]
                    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

                    while not self.stop_event.is_set():
                        if expected_int_frames > 0 and interval_emitted >= expected_int_frames:
                            break
                        data = proc.stdout.read(frame_bytes)
                        if not data or len(data) < frame_bytes:
                            break

                        arr = np.frombuffer(data, dtype=np.uint8).copy().reshape(src_h, src_w, 3)
                        last_arr = arr
                        if not _emit_frame(arr):
                            break
                        interval_emitted += 1

                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()

                    if interval_emitted > 0 or not use_nvdec or self.stop_event.is_set():
                        break
                    logger.warning(
                        f"[Clip {self.idx}] NVDEC decode yielded 0 frames for [{int_start:.2f}s-{int_end:.2f}s]; "
                        f"falling back to CPU FFmpeg decode."
                    )

                # Pad exact remaining frames (if FFmpeg short by 1-2 frames) so |v_dur - a_dur| < 50ms
                while not self.stop_event.is_set() and last_arr is not None and interval_emitted < expected_int_frames:
                    if not _emit_frame(last_arr.copy()):
                        break
                    interval_emitted += 1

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

            # Temporal hysteresis state for widescreen screencast/graphic detection
            import bisect
            screencast_enter_streak = 0
            screencast_exit_streak = 0
            screencast_active = False
            scene_cut_frames_set = set(getattr(self.job, "scene_cut_frames", []) or [])
            sorted_cut_times = sorted(
                float(cf) / target_fps for cf in scene_cut_frames_set if cf > 0
            )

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

                if frame_idx in scene_cut_frames_set:
                    screencast_enter_streak = 0
                    screencast_exit_streak = 0
                    screencast_active = False

                # Source frame as float [1, C, H, W] in [0, 1]
                frame = self.decode_slots[slot].permute(2, 0, 1).unsqueeze(0).float() / 255.0

                # Extract grounded_target metadata first so person-vs-topic overlap can be checked cleanly
                p_bbox = None
                gt_target_type = ""
                gt_conf = 1.0
                gt = getattr(current_seg, "grounded_target", None) if hasattr(current_seg, "grounded_target") else current_seg.get("grounded_target", None)
                if gt is not None:
                    p_bbox = getattr(gt, "primary_bbox", None) if not isinstance(gt, dict) else gt.get("primary_bbox")
                    gt_target_type = str(getattr(gt, "target_type", "") if not isinstance(gt, dict) else gt.get("target_type", "")).upper().strip()
                    gt_conf = float(getattr(gt, "confidence", 1.0) if not isinstance(gt, dict) else gt.get("confidence", 1.0))

                # Determine current shot boundaries so spatial events NEVER bleed across hard scene cuts
                cut_idx = bisect.bisect_right(sorted_cut_times, stitched_time)
                cur_shot_s = sorted_cut_times[cut_idx - 1] if cut_idx > 0 else 0.0
                cur_shot_e = sorted_cut_times[cut_idx] if cut_idx < len(sorted_cut_times) else (clip_total_duration + 1.0)

                # Query active face bounding box and non-clutter topic bbox strictly within current shot
                current_face_bbox = None
                current_target_bbox = None
                current_target_label = None
                current_target_conf = 0.0
                current_target_action = None
                live_target_bbox = None
                p_bbox_matched_label = ""
                p_bbox_matched_conf = gt_conf
                frontal_face_verified = False
                best_strict_face = None

                if hasattr(self, "mapped_spatial_events") and self.mapped_spatial_events:
                    best_target_dist = 0.65
                    best_target_conf = -1.0
                    p_bbox_match_score = -1.0
                    p_bbox_is_clutter = False
                    p_bbox_has_non_clutter = False

                    for pe in self.mapped_spatial_events:
                        ts = float(pe.get("timestamp", 0.0) if isinstance(pe, dict) else getattr(pe, "timestamp", 0.0))
                        if ts < cur_shot_s - 0.02 or ts > cur_shot_e + 0.02:
                            continue
                        dist = abs(ts - stitched_time)
                        if dist > 0.80:
                            continue
                        conf = float(pe.get("confidence", 0.0) if isinstance(pe, dict) else getattr(pe, "confidence", 0.0))
                        lbl = str(pe.get("label", "") if isinstance(pe, dict) else getattr(pe, "label", "")).lower().strip()
                        action_lbl = pe.get("action_label", None) if isinstance(pe, dict) else getattr(pe, "action_label", None)
                        bbox = pe.get("bbox", None) if isinstance(pe, dict) else getattr(pe, "bbox", None)
                        if not bbox or len(bbox) < 4:
                            continue

                        # Cross-check gt.primary_bbox against spatial detections to identify clutter / true confidence
                        if p_bbox is not None and len(p_bbox) >= 4 and lbl not in HUMAN_DETECTION_LABELS:
                            iou_p = _bbox_iou(bbox, p_bbox)
                            cdist_p = math.hypot(float(bbox[0]) - float(p_bbox[0]), float(bbox[1]) - float(p_bbox[1]))
                            if iou_p >= 0.35 or cdist_p < 0.08:
                                match_s = iou_p + max(0.0, 0.08 - cdist_p)
                                if lbl in CLUTTER_LABELS:
                                    if not p_bbox_has_non_clutter:
                                        p_bbox_is_clutter = True
                                else:
                                    p_bbox_has_non_clutter = True
                                    p_bbox_is_clutter = False
                                if match_s > p_bbox_match_score:
                                    p_bbox_match_score = match_s
                                    p_bbox_matched_label = lbl
                                    p_bbox_matched_conf = min(gt_conf, conf)

                        if dist > 0.50 or conf < 0.45:
                            continue
                        cx_b = float(bbox[0])
                        if (cx_b < 0.06 or cx_b > 0.94) and conf < 0.60:
                            continue
                        is_item_lbl = (lbl in ITEM_LABELS or lbl in ("laptop", "screen", "cell phone", "book", "keyboard", "mouse", "held_product", "monitor", "tv", "display", "tablet"))
                        if is_item_lbl and lbl not in CLUTTER_LABELS:
                            if dist < best_target_dist - 0.10 or (abs(dist - best_target_dist) <= 0.10 and conf > best_target_conf):
                                current_target_bbox = bbox
                                live_target_bbox = bbox
                                current_target_label = lbl
                                current_target_conf = conf
                                current_target_action = action_lbl
                                best_target_dist = dist
                                best_target_conf = conf

                    if p_bbox_is_clutter and not p_bbox_has_non_clutter:
                        p_bbox = None

                    prelim_target_cx = (
                        float(current_target_bbox[0]) if current_target_bbox is not None
                        else (float(p_bbox[0]) if p_bbox and len(p_bbox) >= 2 else None)
                    )

                    for max_face_dist in (0.45, 0.90):
                        best_strict_dist = max_face_dist
                        best_strict_conf = -1.0
                        best_person_dist = max_face_dist
                        best_person_conf = -1.0

                        for pe in self.mapped_spatial_events:
                            ts = float(pe.get("timestamp", 0.0) if isinstance(pe, dict) else getattr(pe, "timestamp", 0.0))
                            if ts < cur_shot_s - 0.02 or ts > cur_shot_e + 0.02:
                                continue
                            dist = abs(ts - stitched_time)
                            if dist > max_face_dist:
                                continue
                            conf = float(pe.get("confidence", 0.0) if isinstance(pe, dict) else getattr(pe, "confidence", 0.0))
                            if conf < 0.35:
                                continue
                            lbl = str(pe.get("label", "") if isinstance(pe, dict) else getattr(pe, "label", "")).lower().strip()
                            bbox = pe.get("bbox", None) if isinstance(pe, dict) else getattr(pe, "bbox", None)
                            if not bbox or len(bbox) < 4:
                                continue
                            cx_b = float(bbox[0])
                            cy_b = float(bbox[1])
                            bw_b = float(bbox[2])
                            bh_b = float(bbox[3])

                            kpts = pe.get("keypoints", []) if isinstance(pe, dict) else getattr(pe, "keypoints", [])
                            valid_front = []
                            valid_ears = []
                            if kpts and len(kpts) >= 5:
                                valid_front = [
                                    kp for kp in kpts[:3]
                                    if len(kp) >= 2 and (len(kp) < 3 or kp[2] >= 0.20)
                                    and (abs(float(kp[0])) > 1e-4 or abs(float(kp[1])) > 1e-4)
                                ]
                                valid_ears = [
                                    kp for kp in kpts[3:5]
                                    if len(kp) >= 2 and (len(kp) < 3 or kp[2] >= 0.20)
                                    and (abs(float(kp[0])) > 1e-4 or abs(float(kp[1])) > 1e-4)
                                ]
                            has_face_kp_any = bool(valid_front or valid_ears)

                            if (cx_b < 0.06 or cx_b > 0.94) and conf < 0.60 and not (lbl in STRICT_FACE_LABELS or has_face_kp_any):
                                continue
                            if conf < 0.45 and not (lbl in STRICT_FACE_LABELS or has_face_kp_any):
                                continue

                            if lbl in STRICT_FACE_LABELS:
                                if dist < best_strict_dist - 0.10 or (abs(dist - best_strict_dist) <= 0.10 and conf > best_strict_conf):
                                    best_strict_face = (cx_b, cy_b, bw_b, bh_b, conf)
                                    best_strict_dist = dist
                                    best_strict_conf = conf
                            elif lbl in HUMAN_DETECTION_LABELS or lbl in ("person", "upper_body"):
                                if prelim_target_cx is not None and abs(cx_b - prelim_target_cx) < 0.15 and not has_face_kp_any:
                                    continue
                                adj_cx, adj_cy, adj_w, adj_h = cx_b, cy_b, bw_b, bh_b
                                has_evidence = False
                                has_face_kp = False
                                if has_face_kp_any:
                                    has_evidence = True
                                    has_face_kp = True
                                    if valid_front:
                                        front_cx = sum(float(kp[0]) for kp in valid_front) / len(valid_front)
                                        front_cy = sum(float(kp[1]) for kp in valid_front) / len(valid_front)
                                        if valid_ears:
                                            ear_cx = sum(float(kp[0]) for kp in valid_ears) / len(valid_ears)
                                            ear_cy = sum(float(kp[1]) for kp in valid_ears) / len(valid_ears)
                                            adj_cx = 0.75 * front_cx + 0.25 * ear_cx
                                            adj_cy = 0.75 * front_cy + 0.25 * ear_cy
                                        else:
                                            adj_cx, adj_cy = front_cx, front_cy
                                    else:
                                        adj_cx = sum(float(kp[0]) for kp in valid_ears) / len(valid_ears)
                                        adj_cy = sum(float(kp[1]) for kp in valid_ears) / len(valid_ears)
                                    all_fkp = valid_front + valid_ears
                                    kp_xs = [float(kp[0]) for kp in all_fkp]
                                    kp_span_w = (max(kp_xs) - min(kp_xs)) if len(kp_xs) >= 2 else 0.0
                                    adj_w = max(0.12, min(0.32, kp_span_w * 2.2 if kp_span_w > 0.01 else min(0.24, bw_b * 0.35)))
                                    adj_h = max(0.08, bh_b * 0.28)
                                elif kpts and len(kpts) >= 7:
                                    valid_upper = [
                                        kp for kp in kpts[5:7]
                                        if len(kp) >= 2 and (len(kp) < 3 or kp[2] >= 0.25)
                                        and (abs(float(kp[0])) > 1e-4 or abs(float(kp[1])) > 1e-4)
                                    ]
                                    if valid_upper and bh_b >= 0.25 and cy_b <= 0.70 and conf >= 0.60:
                                        has_evidence = True
                                        adj_cx = sum(float(kp[0]) for kp in valid_upper) / len(valid_upper)
                                        adj_cy = max(0.05, min(float(kp[1]) for kp in valid_upper) - 0.10 * bh_b)
                                        adj_w = max(0.08, bw_b * 0.45)
                                        adj_h = max(0.08, bh_b * 0.28)
                                elif bh_b >= 0.25 and cy_b <= 0.70 and conf >= 0.55:
                                    # Body-only box without keypoints: guide portrait pan but do NOT certify frontal face for split-screen
                                    has_evidence = True
                                    has_face_kp = False
                                    adj_cy = max(0.05, cy_b - 0.25 * bh_b)
                                    adj_w = max(0.08, bw_b * 0.45)
                                    adj_h = max(0.08, bh_b * 0.28)
                                if has_evidence:
                                    if dist < best_person_dist - 0.10 or (abs(dist - best_person_dist) <= 0.10 and conf > best_person_conf):
                                        best_person_fb = (adj_cx, adj_cy, adj_w, adj_h, conf)
                                        best_person_fb_has_face_kp = has_face_kp
                                        best_person_dist = dist
                                        best_person_conf = conf

                        if best_strict_face is not None or best_person_fb is not None:
                            break

                    current_face_bbox = best_strict_face if best_strict_face is not None else best_person_fb
                    frontal_face_verified = (best_strict_face is not None) or (
                        best_person_fb is not None and best_person_fb_has_face_kp
                    )

                # Extract topic and live speaker coordinates (NEVER fall back to stale gt.secondary_bbox when face is None)
                target_cx = cx_norm
                target_cy = cy_norm if cy_norm is not None else 0.5
                if current_target_bbox is not None and len(current_target_bbox) >= 2:
                    target_cx = float(current_target_bbox[0])
                    target_cy = float(current_target_bbox[1])
                elif p_bbox and len(p_bbox) >= 2:
                    target_cx = float(p_bbox[0])
                    target_cy = float(p_bbox[1])

                live_speaker_verified = (current_face_bbox is not None)
                spk_cx = float(current_face_bbox[0]) if live_speaker_verified else cx_norm
                raw_spk_cy = float(current_face_bbox[1]) if live_speaker_verified else 0.40
                spk_cy = max(0.25, min(0.55, raw_spk_cy))
                if current_target_bbox is None and p_bbox and len(p_bbox) >= 4:
                    current_target_bbox = p_bbox
                    current_target_label = p_bbox_matched_label or current_target_label
                    current_target_conf = p_bbox_matched_conf

                eff_target_lbl = (current_target_label or p_bbox_matched_label or "").lower().strip()
                eff_target_conf = current_target_conf if current_target_bbox is not None else (p_bbox_matched_conf if p_bbox is not None else 0.0)
                is_article_ui = (best_strict_face is None) and _is_fullscreen_text_article(frame)
                is_bottom_kb_mouse_fp = (
                    (best_strict_face is None)
                    and not frontal_face_verified
                    and current_target_bbox is not None
                    and len(current_target_bbox) >= 4
                    and float(current_target_bbox[1]) > 0.80
                    and float(current_target_bbox[2]) < 0.25
                    and (eff_target_lbl in ("keyboard", "mouse") or gt_target_type in ("HELD_OBJECT", "PRODUCT"))
                    and (not live_speaker_verified or is_article_ui or _is_widescreen_screencast_or_graphic(frame, None, current_target_bbox, eff_target_lbl))
                )

                # Temporal hysteresis for widescreen screencast/webpage/end-card detection
                if is_article_ui:
                    screencast_enter_streak += 2
                    screencast_exit_streak = 0
                    if screencast_enter_streak >= 2:
                        screencast_active = True
                elif live_speaker_verified:
                    screencast_active = False
                    screencast_enter_streak = 0
                    screencast_exit_streak = 0
                else:
                    sc_hit = _is_widescreen_screencast_or_graphic(
                        frame, current_face_bbox, current_target_bbox, current_target_label
                    )
                    if sc_hit:
                        screencast_enter_streak += 1
                        screencast_exit_streak = 0
                        if screencast_enter_streak >= 5:
                            screencast_active = True
                    else:
                        screencast_enter_streak = 0
                        if screencast_active:
                            screencast_exit_streak += 1
                            if screencast_exit_streak >= 10:
                                screencast_active = False
                                screencast_exit_streak = 0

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

                seg_focal_str = str(getattr(current_seg, "focal_target", None) if hasattr(current_seg, "focal_target") else current_seg.get("focal_target", "")).upper().strip()
                is_demo_or_screen_seg = (
                    gt_target_type in ("SCREEN", "HELD_OBJECT", "PRODUCT", "ACTION_SCENE")
                    or seg_focal_str in ("FOCAL_DISPLAY", "HELD_OBJECT", "ACTION_SCENE")
                    or bool(norm_layout and ("TOPIC" in norm_layout or "CLOSEUP" in norm_layout or "SPLIT" in norm_layout))
                )
                true_crop_w_norm = (float(src_h) * (float(target_w) / float(target_h))) / max(1.0, float(src_w))
                bbox_chk = current_target_bbox or (p_bbox if p_bbox and len(p_bbox) >= 4 else None)
                is_dark_monitor_back = _is_dark_edge_monitor_or_uninformative(
                    frame, bbox_chk, eff_target_lbl, gt_target_type
                )
                is_low_conf_ungrounded_target = (
                    is_demo_or_screen_seg
                    and eff_target_conf < 0.55
                )
                is_wide_topic_bbox = bool(
                    bbox_chk is not None and len(bbox_chk) >= 4 and float(bbox_chk[2]) > true_crop_w_norm * 1.05
                )
                is_back_of_head_guard = (
                    not frontal_face_verified
                    and is_demo_or_screen_seg
                    and eff_target_conf < 0.55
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
                # 2. Universal Monitor, Webpage & Graphic Display:
                #    Preserve full 100% uncropped widescreen frame via CANVAS_GRAPHIC_FIT so UI/webpages are never sliced!
                elif shot_mode in ("SHOT_GRAPHIC_FIT", "CANVAS_GRAPHIC_FIT") or screencast_active or is_article_ui or is_bottom_kb_mouse_fp or is_back_of_head_guard or (norm_layout and ("FOCAL_DISPLAY" in norm_layout or "CANVAS_GRAPHIC_FIT" in norm_layout or "CONTENT_FIT" in norm_layout or norm_layout in ("BROLL", "GRAPHIC", "FULL_SCREEN", "B_ROLL") or getattr(current_seg, "focal_target", None) == "FOCAL_DISPLAY")):
                    rendered_tensor = render_canvas_graphic_fit(
                        frame=frame,
                        target_w=target_w,
                        target_h=target_h,
                        dynamic_remap=False,
                    )
                # 3. Dual-Pane Split Screen: ONLY when live frontal face/head is verified AND live localized non-clutter
                #    target_bbox exists in the current shot (bw < 0.70, bh < 0.70, conf >= 0.58) with abs(spk_cx - target_cx) >= 0.30 and IoU < 0.20.
                elif norm_layout and ("SPLIT" in norm_layout or norm_layout == "DUAL_PANE_SPLIT_SCREEN"):
                    distinct_target_bbox = live_target_bbox
                    distinct_target_lbl = (current_target_label or "").lower().strip()
                    distinct_target_conf = current_target_conf if live_target_bbox is not None else 0.0
                    dt_bw = float(distinct_target_bbox[2]) if distinct_target_bbox and len(distinct_target_bbox) >= 4 else 1.0
                    dt_bh = float(distinct_target_bbox[3]) if distinct_target_bbox and len(distinct_target_bbox) >= 4 else 1.0
                    dt_is_clutter = distinct_target_lbl in CLUTTER_LABELS
                    min_split_conf = 0.65 if (distinct_target_lbl in SCREEN_DETECTION_LABELS and current_target_action != "held_product") else 0.58
                    is_screen_focal = (getattr(current_seg, "focal_target", None) in ("FOCAL_DISPLAY", "SCREEN") or gt_target_type == "SCREEN")
                    iou_val = _bbox_iou(current_face_bbox, distinct_target_bbox) if (live_speaker_verified and distinct_target_bbox is not None) else 1.0
                    can_render_split = (
                        live_speaker_verified
                        and frontal_face_verified
                        and distinct_target_bbox is not None
                        and p_bbox is not None
                        and not is_screen_focal
                        and not is_dark_monitor_back
                        and not is_low_conf_ungrounded_target
                        and not dt_is_clutter
                        and dt_bw < 0.70
                        and dt_bh < 0.70
                        and distinct_target_conf >= min_split_conf
                        and abs(spk_cx - target_cx) >= 0.30
                        and iou_val < 0.20
                    )
                    if can_render_split:
                        rendered_tensor = render_dual_pane_split_screen(
                            frame=frame,
                            speaker_cx=spk_cx,
                            topic_cx=target_cx,
                            topic_cy=target_cy,
                            target_w=target_w,
                            target_h=target_h,
                            config=split_cfg,
                            speaker_cy=spk_cy,
                        )
                    elif is_screen_focal or screencast_active or is_bottom_kb_mouse_fp or is_back_of_head_guard or is_dark_monitor_back:
                        if is_dark_monitor_back and live_speaker_verified and frontal_face_verified:
                            rendered_tensor = render_smart_portrait_pan(
                                frame=frame,
                                cx_norm=spk_cx,
                                target_w=target_w,
                                target_h=target_h,
                                face_bbox=current_face_bbox,
                                target_bbox=None,
                                w_crop_norm=w_crop_norm,
                                h_crop_norm=h_crop_norm,
                                cy_norm=cy_norm,
                            )
                        else:
                            rendered_tensor = render_canvas_graphic_fit(
                                frame=frame,
                                target_w=target_w,
                                target_h=target_h,
                                dynamic_remap=False,
                            )
                    elif distinct_target_bbox is not None and not live_speaker_verified and not dt_is_clutter and distinct_target_conf >= 0.55 and dt_bw < 0.75 and dt_bh < 0.75:
                        crop_chk = calculate_dynamic_topic_crop_2d(
                            cx_norm=float(distinct_target_bbox[0]),
                            cy_norm=float(distinct_target_bbox[1]),
                            bw_norm=float(distinct_target_bbox[2]),
                            bh_norm=float(distinct_target_bbox[3]),
                            src_w=float(src_w),
                            src_h=float(src_h),
                            target_aspect=float(target_w) / float(target_h),
                        )
                        if crop_chk.get("needs_canvas_fit") or (dt_bw > true_crop_w_norm * 1.05) or (current_target_label in SCREEN_DETECTION_LABELS):
                            rendered_tensor = render_canvas_graphic_fit(
                                frame=frame,
                                target_w=target_w,
                                target_h=target_h,
                                dynamic_remap=False,
                            )
                        else:
                            rendered_tensor = render_full_frame_topic_closeup(
                                frame=frame,
                                cx_norm=target_cx,
                                cy_norm=target_cy,
                                w_crop_norm=w_crop_norm,
                                h_crop_norm=h_crop_norm,
                                target_w=target_w,
                                target_h=target_h,
                                target_bbox=distinct_target_bbox,
                            )
                    else:
                        rendered_tensor = render_smart_portrait_pan(
                            frame=frame,
                            cx_norm=spk_cx if live_speaker_verified else cx_norm,
                            target_w=target_w,
                            target_h=target_h,
                            face_bbox=current_face_bbox,
                            target_bbox=current_target_bbox,
                            w_crop_norm=w_crop_norm,
                            h_crop_norm=h_crop_norm,
                            cy_norm=cy_norm,
                        )
                # 4. Explicit EngagementEvaluator Topic / Object Close-up (evaluated BEFORE generic shot_mode == SHOT_PORTRAIT_PAN)
                elif norm_layout and ("TOPIC" in norm_layout or "CLOSEUP" in norm_layout or norm_layout in ("FULL_FRAME_TOPIC_CLOSEUP", "TOPIC_FOCAL")):
                    bbox_for_fit = current_target_bbox or (p_bbox if p_bbox and len(p_bbox) >= 4 else None)
                    if bbox_for_fit is None or eff_target_lbl in CLUTTER_LABELS or is_low_conf_ungrounded_target or is_dark_monitor_back:
                        if (is_low_conf_ungrounded_target or is_dark_monitor_back) and not (live_speaker_verified and frontal_face_verified):
                            rendered_tensor = render_canvas_graphic_fit(
                                frame=frame,
                                target_w=target_w,
                                target_h=target_h,
                                dynamic_remap=False,
                            )
                        else:
                            rendered_tensor = render_smart_portrait_pan(
                                frame=frame,
                                cx_norm=spk_cx if live_speaker_verified else cx_norm,
                                target_w=target_w,
                                target_h=target_h,
                                face_bbox=current_face_bbox,
                                target_bbox=None,
                                w_crop_norm=w_crop_norm,
                                h_crop_norm=h_crop_norm,
                                cy_norm=cy_norm,
                            )
                    else:
                        use_canvas_fit = False
                        if len(bbox_for_fit) >= 4:
                            crop_chk = calculate_dynamic_topic_crop_2d(
                                cx_norm=float(bbox_for_fit[0]),
                                cy_norm=float(bbox_for_fit[1]),
                                bw_norm=float(bbox_for_fit[2]),
                                bh_norm=float(bbox_for_fit[3]),
                                src_w=float(src_w),
                                src_h=float(src_h),
                                target_aspect=float(target_w) / float(target_h),
                            )
                            use_canvas_fit = bool(crop_chk.get("needs_canvas_fit")) or (float(bbox_for_fit[2]) > true_crop_w_norm * 1.05)
                        if use_canvas_fit:
                            rendered_tensor = render_canvas_graphic_fit(
                                frame=frame,
                                target_w=target_w,
                                target_h=target_h,
                                dynamic_remap=False,
                            )
                        else:
                            rendered_tensor = render_full_frame_topic_closeup(
                                frame=frame,
                                cx_norm=target_cx,
                                cy_norm=target_cy,
                                w_crop_norm=w_crop_norm,
                                h_crop_norm=h_crop_norm,
                                target_w=target_w,
                                target_h=target_h,
                                target_bbox=bbox_for_fit,
                            )
                # 5. High-Confidence Human Speaker Portrait: Centered horizontally with OSQP trajectory & adaptive headroom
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
                # Subtitle Anchor: In 3-Zone mode, place subtitles just below widescreen video (ambient Zone 3 margin)
                if is_3zone:
                    fg_h_calc = int(round(float(src_h) * (float(target_w) / float(src_w))))
                    start_y_fg = (target_h - fg_h_calc) // 2
                    sub_baseline_y = float(start_y_fg + fg_h_calc + 75)
                else:
                    sub_baseline_y = float(target_h) * 0.65

                # Keep working canvas in float32 [1, target_h, target_w, 3] across subtitles & banners
                work_float = rendered_tensor.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).unsqueeze(0)

                # Subtitle Compositor (Premultiplied Alpha Porter-Duff Over)
                if self.subtitle_compositor and self.job.transcript_words:
                    w_words = self.job.transcript_words
                    w_first = w_words[0]
                    w_last = w_words[-1]
                    is_stitched_tagged = bool(isinstance(w_first, dict) and (w_first.get("_stitched") or w_first.get("already_normalized")))
                    w_min = float(w_first.get("start", 0.0) if isinstance(w_first, dict) else getattr(w_first, "start", 0.0))
                    w_max = float(w_last.get("end", 0.0) if isinstance(w_last, dict) else getattr(w_last, "end", 0.0))
                    first_seg_s = getattr(self.clip.segments[0], "segment_start", 0.0) if hasattr(self.clip.segments[0], "segment_start") else self.clip.segments[0].get("segment_start", 0.0)

                    # Accurately detect whether word timestamps are in absolute video time or 0-based stitched time
                    if is_stitched_tagged:
                        lookup_time = stitched_time
                    elif w_max > clip_total_duration + 1.0:
                        lookup_time = original_time
                    elif first_seg_s > 0.5 and w_min >= max(0.0, first_seg_s - 0.5):
                        lookup_time = original_time
                    else:
                        lookup_time = stitched_time

                    work_float = self.subtitle_compositor.composite_frame(
                        frame=work_float,
                        timestamp=lookup_time,
                        words=self.job.transcript_words,
                        target_w=target_w,
                        target_h=target_h,
                        baseline_y=sub_baseline_y,
                        clamp_safe_zone=(not is_3zone),
                    )

                # 3-Zone Top Hook Banner & Bottom Context Punchline Compositing
                if self.subtitle_compositor and (top_banner_rgba is not None or bottom_banner_rgba is not None):
                    fg_h_calc = int(round(float(src_h) * (float(target_w) / float(src_w))))
                    start_y_fg = (target_h - fg_h_calc) // 2
                    end_y_fg = start_y_fg + fg_h_calc

                    if top_banner_rgba is not None:
                        y_top_center = max(110, start_y_fg // 2)
                        work_float = self.subtitle_compositor.composite_banner(
                            frame=work_float,
                            banner_rgba=top_banner_rgba,
                            y_center=y_top_center,
                            target_w=target_w,
                            target_h=target_h
                        )
                    if bottom_banner_rgba is not None:
                        y_bottom_center = min(target_h - 100, end_y_fg + (target_h - end_y_fg) // 2 + 40)
                        work_float = self.subtitle_compositor.composite_banner(
                            frame=work_float,
                            banner_rgba=bottom_banner_rgba,
                            y_center=y_bottom_center,
                            target_w=target_w,
                            target_h=target_h
                        )

                processed_final = (work_float.squeeze(0).clamp(0.0, 1.0) * 255.0).byte().clone()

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
                resolve_ffmpeg(), "-y",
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
                cmd += [
                    "-preset", "p7", "-tune", "hq", "-b:v", "6M", "-maxrate", "9M", "-bufsize", "12M",
                    "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                ]
            elif "nvenc" in codec_to_use:
                cmd += [
                    "-preset", "p6", "-tune", "hq", "-rc", "vbr", "-cq", "19", "-b:v", "0",
                    "-maxrate", "14M", "-bufsize", "20M", "-spatial_aq", "1", "-temporal_aq", "1",
                    "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                ]
            else:
                cmd += [
                    "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                ]

            if total_duration > 0:
                cmd += ["-t", f"{total_duration:.3f}"]

            cmd += [
                "-c:a", "aac", "-b:a", "192k",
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
                resolve_ffmpeg(), "-y",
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
