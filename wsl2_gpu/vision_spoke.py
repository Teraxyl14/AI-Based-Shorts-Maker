import os
import sys
import json
import math
import asyncio
import logging
import subprocess
import time
import nats
from nats.js.api import ConsumerConfig
from typing import List, Tuple, Optional


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from shared.paths import MODEL_CACHE_DIR, configure_m_drive_isolation
from shared.schemas import SceneChange, SpatialEvent
from shared.nats_subjects import VIDEO_INGEST, METADATA_VISION
from wsl2_gpu.media_tools import resolve_ffmpeg, probe_media_streams

logger = logging.getLogger("AetherVisionSpoke")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

# Configurable YOLO model tag via env var for hot-swap modularity
SPATIAL_TRACKER_MODEL = os.getenv("SPATIAL_TRACKER_MODEL", "yolo11s-pose")
# Frame sampling rate for pose detection (seconds between samples)
POSE_SAMPLE_INTERVAL = 0.5
# Scene change detection threshold (histogram diff)
SCENE_CHANGE_THRESHOLD = 0.35

# Background/fixture COCO classes that are NEVER small hand-held demonstration items
NON_HOLDABLE_BACKGROUND_LABELS = frozenset({
    "traffic light", "potted plant", "chair", "couch", "bed", "dining table",
    "microwave", "oven", "refrigerator", "sink", "toilet", "bench", "clock",
    "vase", "fire hydrant", "stop sign", "parking meter", "tv", "monitor",
    "synthetic_wrist_roi", "saliency", "person", "human",
})

# ─── Hand-Object Proximity & Demonstration ROI Helpers ──────────────────────

def compute_wrist_object_proximity(
    wrist_keypoints: List[Tuple[float, float, float]],
    object_bbox: Tuple[float, float, float, float],
    x_aspect_scale: float = 1.0,
) -> Tuple[float, int]:
    """Computes minimum Euclidean distance between left/right wrist keypoints and object bbox center.

    Keypoints: COCO 17-point skeleton where index 9 is left wrist and index 10 is right wrist.
    BBox: (cx, cy, w, h) normalized coordinates.
    Returns: (min_distance, nearest_wrist_index) or (float('inf'), -1) if no valid wrists.
    """
    if not wrist_keypoints or len(wrist_keypoints) < 11:
        return (float("inf"), -1)

    cx, cy, _, _ = object_bbox
    min_dist = float("inf")
    nearest_wrist = -1

    for idx in (9, 10):
        kp = wrist_keypoints[idx]
        if len(kp) >= 2:
            kx, ky = kp[0], kp[1]
            conf = kp[2] if len(kp) >= 3 else 1.0
            if conf >= 0.35 and (abs(kx) > 1e-4 or abs(ky) > 1e-4):
                d = math.sqrt(((cx - kx) * x_aspect_scale) ** 2 + (cy - ky) ** 2)
                if d < min_dist:
                    min_dist = d
                    nearest_wrist = idx

    return (min_dist, nearest_wrist)


def associate_hand_object_proximity(
    spatial_events: List[SpatialEvent],
    proximity_threshold: Optional[float] = None
) -> List[SpatialEvent]:
    """Associates detected objects with nearby wrists.
    Assigns action_label='held_product' when object is within hand proximity.
    """
    frames_dict = {}
    for ev in spatial_events:
        key = ev.frame_idx if ev.frame_idx != 0 else round(ev.timestamp, 2)
        frames_dict.setdefault(key, []).append(ev)

    aspect_scale = (16.0 / 9.0) if proximity_threshold is None else 1.0
    for key, evs in frames_dict.items():
        person_events = [e for e in evs if e.label == "person" and e.keypoints]
        obj_events = [
            e for e in evs
            if str(e.label).lower().strip() not in NON_HOLDABLE_BACKGROUND_LABELS
            and float(getattr(e, "confidence", 1.0)) >= 0.40
        ]

        for obj in obj_events:
            _, _, w, h = obj.bbox
            if math.isnan(w) or math.isnan(h):
                continue
            if proximity_threshold is not None:
                thresh = proximity_threshold
            elif math.isinf(w) or math.isinf(h):
                thresh = float("inf")
            else:
                thresh = min(max(max(w, h) * 0.65, 0.18), 0.26)
            for p in person_events:
                dist, _ = compute_wrist_object_proximity(p.keypoints, obj.bbox, x_aspect_scale=aspect_scale)
                if dist < thresh:
                    obj.action_label = "held_product"
                    break

    return spatial_events


def generate_synthetic_demonstration_roi(
    person_event: SpatialEvent,
    existing_objects: List[SpatialEvent]
) -> Optional[SpatialEvent]:
    """Generates synthetic demonstration ROI fallback when gestures indicate demonstration
    but COCO object detection misses fine-grained product parts.
    """
    if person_event.label != "person" or not person_event.keypoints or len(person_event.keypoints) < 17:
        return None

    # Check if an existing object is already held or near hands
    for obj in existing_objects:
        if obj.action_label == "held_product":
            return None
        dist, _ = compute_wrist_object_proximity(person_event.keypoints, obj.bbox)
        _, _, w, h = obj.bbox
        if dist < max(max(w, h) * 1.2, 0.18):
            return None

    kps = person_event.keypoints
    l_wrist = kps[9]
    r_wrist = kps[10]
    gesture = person_event.action_label or ""

    is_demo = gesture in ("pointing", "waving", "demonstrating", "holding", "leaning_forward")

    def _kp_valid(kp, min_conf: float = 0.35) -> bool:
        if len(kp) < 2:
            return False
        c = kp[2] if len(kp) >= 3 else 1.0
        return c >= min_conf and (abs(kp[0]) > 1e-4 or abs(kp[1]) > 1e-4)

    if not (_kp_valid(l_wrist) or _kp_valid(r_wrist)):
        return None

    sh_ok = _kp_valid(kps[5], 0.25) and _kp_valid(kps[6], 0.25)
    hip_ok = _kp_valid(kps[11], 0.25) and _kp_valid(kps[12], 0.25)
    shoulder_y = ((kps[5][1] + kps[6][1]) / 2.0) if sh_ok else 0.35
    hip_y = ((kps[11][1] + kps[12][1]) / 2.0) if hip_ok else (shoulder_y + 0.35)

    l_active = _kp_valid(l_wrist) and sh_ok and hip_ok and (shoulder_y - 0.20 < l_wrist[1] < hip_y + 0.05)
    r_active = _kp_valid(r_wrist) and sh_ok and hip_ok and (shoulder_y - 0.20 < r_wrist[1] < hip_y + 0.05)

    if not is_demo and not (l_active or r_active):
        return None

    # Select the most active valid wrist
    if l_active and r_active:
        chosen_wrist = l_wrist if l_wrist[1] < r_wrist[1] else r_wrist
    elif l_active:
        chosen_wrist = l_wrist
    elif r_active:
        chosen_wrist = r_wrist
    elif _kp_valid(l_wrist):
        chosen_wrist = l_wrist
    else:
        chosen_wrist = r_wrist

    cx = max(0.15, min(0.85, chosen_wrist[0]))
    cy = max(0.20, min(0.80, chosen_wrist[1]))
    synth_bbox = (round(cx, 3), round(cy, 3), 0.25, 0.35)

    return SpatialEvent(
        timestamp=person_event.timestamp,
        frame_idx=person_event.frame_idx,
        track_id=200000 + person_event.track_id,
        label="synthetic_wrist_roi",
        bbox=synth_bbox,
        confidence=0.50,
        keypoints=[],
        action_label="held_product"
    )


class VisionSpoke:
    """GPU-resident visual pre-pass: Kornia scene-change detection + YOLO11s-Pose skeletal tracking.

    All frame processing stays on GPU tensors — no NumPy round-trips.
    Publishes timestamped SceneChange and PoseKeypoint event streams to NATS.
    """

    def __init__(self, nats_url: str):
        self.nats_url = nats_url
        self.nc = None
        self.js = None
        self.yolo_model = None
        self.device = None

    def _load_models(self):
        """Lazy-load YOLO pose model and configure torch device."""
        if self.yolo_model is not None:
            return

        configure_m_drive_isolation()
        import torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Vision Spoke using device: {self.device}")

        # Load Primary Human Tracker (respects SPATIAL_TRACKER_MODEL env var, defaults to yolo11s-pose)
        configured_pose = os.getenv("SPATIAL_TRACKER_MODEL", "yolo11s-pose").strip() or "yolo11s-pose"
        pose_filename = configured_pose if configured_pose.endswith(".pt") else f"{configured_pose}.pt"
        logger.info(f"Loading primary human tracker model ({pose_filename})...")
        pose_path = os.path.join(MODEL_CACHE_DIR, pose_filename)
        try:
            from ultralytics import YOLO
            os.makedirs(MODEL_CACHE_DIR, exist_ok=True)
            if os.path.exists(pose_path):
                self.yolo_pose_model = YOLO(pose_path)
            elif os.path.exists(pose_filename):
                self.yolo_pose_model = YOLO(pose_filename)
            elif os.path.exists(os.path.join(MODEL_CACHE_DIR, "yolo11s-pose.pt")):
                self.yolo_pose_model = YOLO(os.path.join(MODEL_CACHE_DIR, "yolo11s-pose.pt"))
            else:
                self.yolo_pose_model = YOLO(configured_pose)
            logger.info(f"Primary tracker model ({pose_filename}) loaded successfully.")
        except Exception as e:
            logger.warning(f"Failed to load {pose_filename} ({e}); falling back to yolo11s-pose...")
            try:
                from ultralytics import YOLO
                self.yolo_pose_model = YOLO("yolo11s-pose.pt")
            except Exception as e2:
                logger.error(f"Failed to load YOLO11s-Pose model: {e2}")
                self.yolo_pose_model = "mock"

        # Load Object Detector for Non-Human Items (YOLO11s / YOLOv8s)
        logger.info("Loading YOLO object detector model...")
        t0 = time.perf_counter()
        try:
            from ultralytics import YOLO
            if os.path.exists(os.path.join(MODEL_CACHE_DIR, "yolo11s.pt")):
                self.yoloe_model = YOLO(os.path.join(MODEL_CACHE_DIR, "yolo11s.pt"))
            elif os.path.exists("yolo11s.pt"):
                self.yoloe_model = YOLO("yolo11s.pt")
            elif os.path.exists(os.path.join(MODEL_CACHE_DIR, "yoloe26s.pt")):
                self.yoloe_model = YOLO(os.path.join(MODEL_CACHE_DIR, "yoloe26s.pt"))
            elif os.path.exists(os.path.join(MODEL_CACHE_DIR, "yolov8s.pt")):
                self.yoloe_model = YOLO(os.path.join(MODEL_CACHE_DIR, "yolov8s.pt"))
            elif os.path.exists("yolov8s.pt"):
                self.yoloe_model = YOLO("yolov8s.pt")
            else:
                try:
                    self.yoloe_model = YOLO("yolo11s.pt")
                except Exception:
                    self.yoloe_model = None

            elapsed = time.perf_counter() - t0
            if self.yoloe_model is not None:
                logger.info(f"YOLO detector model loaded in {elapsed:.2f}s")
            else:
                logger.info("YOLO object detector not available.")
        except Exception as e:
            logger.warning(f"Optional YOLO detector not loaded: {e}.")
            self.yoloe_model = None

        self.yolo_model = self.yolo_pose_model if getattr(self, 'yolo_pose_model', 'mock') != 'mock' else self.yoloe_model


    def _get_video_info(self, source_path: str) -> tuple:
        """Returns (duration, fps, width, height) via media_tools."""
        try:
            info = probe_media_streams(source_path)
            duration = float(info.get("duration") or 300.0)
            fps = float(info.get("fps") or 30.0)
            width = int(info.get("width") or 1920)
            height = int(info.get("height") or 1080)
            return duration, fps, width, height
        except Exception as e:
            logger.warning(f"Media probe failed: {e}. Using defaults.")
            return 300.0, 30.0, 1920, 1080

    @staticmethod
    def _compute_3x3_block_descriptors(frame_tensor: "torch.Tensor"):
        """Vectorized GPU computation of 3x3 block color histograms (16 bins/ch) + edge energy."""
        import torch
        # frame_tensor: [1, 3, H, W] float32 in [0, 1], H=180, W=320
        _, _, h, w = frame_tensor.shape
        bh, bw = h // 3, w // 3
        trimmed = frame_tensor[:, :, : bh * 3, : bw * 3]
        # Reshape into 9 spatial blocks: [9, 3, bh, bw]
        blocks = trimmed.squeeze(0).unfold(1, bh, bh).unfold(2, bw, bw)
        blocks = blocks.permute(1, 2, 0, 3, 4).reshape(9, 3, bh, bw)

        # Quantize pixel values to 16 bins [0..15] across all 9x3 channels via scatter_add
        bins = torch.clamp((blocks * 15.999).long(), 0, 15).reshape(9, 3, -1)
        hist = torch.zeros((9, 3, 16), device=frame_tensor.device, dtype=torch.float32)
        hist.scatter_add_(2, bins, torch.ones_like(bins, dtype=torch.float32))
        c_hists = hist.reshape(9, 48)
        c_hists = c_hists / (c_hists.sum(dim=1, keepdim=True) + 1e-8)

        dx = torch.abs(blocks[:, :, :, 1:] - blocks[:, :, :, :-1]).mean(dim=(1, 2, 3))
        dy = torch.abs(blocks[:, :, 1:, :] - blocks[:, :, :-1, :]).mean(dim=(1, 2, 3))
        edge_energies = dx + dy
        return c_hists, edge_energies

    def _eval_scene_transition(self, prev_desc, curr_desc, frame_idx: int, sample_fps: float, fps: float) -> Optional[SceneChange]:
        """Evaluates 3x3 block chi-squared + edge discontinuity between adjacent GPU descriptors."""
        import torch
        prev_c, prev_e = prev_desc
        curr_c, curr_e = curr_desc
        c_diff = 0.5 * torch.sum((curr_c - prev_c) ** 2 / (curr_c + prev_c + 1e-8), dim=1)
        e_diff = torch.abs(curr_e - prev_e) / (torch.maximum(curr_e, prev_e) + 1e-4)
        d_vec = 0.60 * c_diff + 0.40 * e_diff

        discontinuous_blocks = int((d_vec >= 0.28).sum().item())
        mean_diff = float(d_vec.mean().item())
        diff_variance = float(d_vec.var(unbiased=False).item())
        is_uniform_lighting_wash = (diff_variance < 0.003 and discontinuous_blocks < 7 and mean_diff < 0.45)

        if (discontinuous_blocks >= 5 and mean_diff >= 0.30 and not is_uniform_lighting_wash) or mean_diff >= 0.60:
            timestamp = frame_idx / sample_fps
            src_frame = int(timestamp * fps)
            change_type = "hard_cut" if (discontinuous_blocks >= 6 and mean_diff > 0.48) else "dissolve"
            return SceneChange(
                timestamp=timestamp,
                confidence=min(1.0, mean_diff),
                frame_idx=src_frame,
                change_type=change_type
            )
        return None

    def detect_scene_changes(self, source_path: str, duration: float, fps: float) -> List[SceneChange]:
        """Detects hard cuts and scene transitions using vectorized 2D Spatial Block Color + Edge Differencing on GPU."""
        import torch

        scene_changes = []
        logger.info("Running vectorized 2D Spatial Block HSV + Edge scene-change detection...")
        t0 = time.perf_counter()

        try:
            sample_fps = 2.0
            extract_cmd = [
                resolve_ffmpeg(), "-y",
                "-i", source_path,
                "-vf", f"fps={sample_fps},scale=320:180",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "pipe:1"
            ]

            proc = subprocess.Popen(
                extract_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=320 * 180 * 3 * 4
            )

            frame_size = 320 * 180 * 3
            prev_descriptors = None
            frame_idx = 0

            while True:
                raw = proc.stdout.read(frame_size)
                if len(raw) < frame_size:
                    break

                frame_tensor = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(1, 180, 320, 3)
                frame_tensor = frame_tensor.permute(0, 3, 1, 2).float().to(self.device) / 255.0
                curr_desc = self._compute_3x3_block_descriptors(frame_tensor)

                if prev_descriptors is not None:
                    sc = self._eval_scene_transition(prev_descriptors, curr_desc, frame_idx, sample_fps, fps)
                    if sc is not None:
                        scene_changes.append(sc)

                prev_descriptors = curr_desc
                frame_idx += 1

            proc.wait()

        except Exception as e:
            logger.error(f"Scene change detection failed: {e}", exc_info=True)

        elapsed = time.perf_counter() - t0
        logger.info(f"Scene detection complete in {elapsed:.2f}s. Found {len(scene_changes)} scene changes.")
        return scene_changes

    @staticmethod
    def _detect_screen_ui_frame(frame_np) -> bool:
        """Detects fullscreen webpages, spec sheets, slides, or code UI via rectilinear edge + flat background stats."""
        try:
            import numpy as np
            small = frame_np[::4, ::4].astype(np.float32) / 255.0
            gray = 0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]
            dx = np.abs(gray[:, 1:] - gray[:, :-1])
            dy = np.abs(gray[1:, :] - gray[:-1, :])
            flat_ratio = float(((dx[:-1, :] < 0.012) & (dy[:, :-1] < 0.012)).mean())
            row_edges = float((dy.mean(axis=1) > 0.04).mean())
            col_edges = float((dx.mean(axis=0) > 0.04).mean())
            # White/light webpages or clean dark UIs have high flat background + crisp horizontal/vertical dividers
            lum_bright = float((gray > 0.85).mean())
            lum_dark = float((gray < 0.15).mean())
            return flat_ratio > 0.78 and (lum_bright > 0.35 or lum_dark > 0.45) and (row_edges > 0.02 or col_edges > 0.02)
        except Exception:
            return False

    def _reset_trackers(self) -> None:
        """Resets ByteTrack predictor state between videos to stop track-ID bloat across jobs."""
        for m in (getattr(self, "yolo_pose_model", None), getattr(self, "yoloe_model", None)):
            if m is not None and m != "mock" and hasattr(m, "predictor") and m.predictor is not None:
                try:
                    m.predictor = None
                except Exception:
                    pass

    def _process_yolo_frame(
        self,
        frame_np,
        timestamp: float,
        fps: float,
        frame_w: int,
        frame_h: int,
        frame_idx: int,
        is_stage_perf: bool,
        spatial_events: List[SpatialEvent],
    ) -> None:
        """Runs Tier 1 Pose + Tier 2 Object + Screen UI + Saliency on a single decoded RGB frame."""
        import numpy as np

        detected = False
        frame_events: List[SpatialEvent] = []
        # Ultralytics expects BGR numpy arrays; FFmpeg decoded rgb24.
        frame_bgr = np.ascontiguousarray(frame_np[:, :, ::-1])

        if getattr(self, 'yolo_pose_model', "mock") != "mock":
            try:
                try:
                    pose_results = self.yolo_pose_model.track(
                        frame_bgr, persist=True, tracker="bytetrack.yaml",
                        classes=[0], verbose=False, conf=0.35
                    )
                except Exception:
                    pose_results = self.yolo_pose_model(
                        frame_bgr, classes=[0], verbose=False, conf=0.35
                    )

                if pose_results and len(pose_results) > 0 and pose_results[0].boxes is not None and len(pose_results[0].boxes) > 0:
                    boxes = pose_results[0].boxes.xywhn.cpu().numpy()
                    confs = pose_results[0].boxes.conf.cpu().numpy()
                    track_ids = (
                        pose_results[0].boxes.id.int().cpu().tolist()
                        if pose_results[0].boxes.id is not None
                        else list(range(len(boxes)))
                    )
                    kps = pose_results[0].keypoints.data if pose_results[0].keypoints is not None else None

                    for i in range(len(boxes)):
                        bbox = tuple(float(v) for v in boxes[i])
                        keypoints = []
                        if kps is not None and i < len(kps):
                            keypoints_raw = kps[i].cpu().numpy()
                            keypoints = [
                                (float(kp[0] / frame_w), float(kp[1] / frame_h), float(kp[2]))
                                for kp in keypoints_raw
                            ]
                        gesture = self._classify_gesture(keypoints)
                        tid = track_ids[i] if i < len(track_ids) else i
                        ev = SpatialEvent(
                            timestamp=timestamp,
                            frame_idx=int(timestamp * fps),
                            track_id=int(tid),
                            label="person",
                            bbox=bbox,
                            confidence=float(confs[i]),
                            keypoints=keypoints,
                            action_label=gesture
                        )
                        frame_events.append(ev)
                        spatial_events.append(ev)
                    detected = True
            except Exception as e:
                logger.warning(f"Pose tracking error at frame {frame_idx}: {e}")

        if getattr(self, 'yoloe_model', None) is not None:
            try:
                try:
                    obj_results = self.yoloe_model.track(
                        frame_bgr, persist=True, tracker="bytetrack.yaml",
                        verbose=False, conf=0.35
                    )
                except Exception:
                    obj_results = self.yoloe_model(frame_bgr, verbose=False, conf=0.35)

                if obj_results and len(obj_results) > 0 and obj_results[0].boxes is not None and len(obj_results[0].boxes) > 0:
                    obj_boxes = obj_results[0].boxes.xywhn.cpu().numpy()
                    obj_classes = obj_results[0].boxes.cls.cpu().numpy()
                    obj_confs = obj_results[0].boxes.conf.cpu().numpy()
                    obj_names = obj_results[0].names
                    obj_track_ids = (
                        obj_results[0].boxes.id.int().cpu().tolist()
                        if obj_results[0].boxes.id is not None
                        else None
                    )

                    for j in range(len(obj_boxes)):
                        cls_id = int(obj_classes[j])
                        label = obj_names[cls_id] if obj_names else "object"
                        if getattr(self, 'yolo_pose_model', "mock") != "mock" and label.lower() in ("person", "human"):
                            continue
                        bbox = tuple(float(v) for v in obj_boxes[j])
                        tid = (100000 + obj_track_ids[j]) if obj_track_ids and j < len(obj_track_ids) else (100000 + j)
                        ev = SpatialEvent(
                            timestamp=timestamp,
                            frame_idx=int(timestamp * fps),
                            track_id=int(tid),
                            label=label,
                            bbox=bbox,
                            confidence=float(obj_confs[j]),
                            keypoints=[]
                        )
                        frame_events.append(ev)
                        spatial_events.append(ev)
                        detected = True
            except Exception as e:
                logger.warning(f"Object detection error at frame {frame_idx}: {e}")

        has_dominant_person = any(
            e.label == "person" and e.confidence >= 0.45 and (e.bbox[2] * e.bbox[3]) >= 0.06
            for e in frame_events
        )
        if (not has_dominant_person) and self._detect_screen_ui_frame(frame_np):
            screen_ev = SpatialEvent(
                timestamp=timestamp,
                frame_idx=int(timestamp * fps),
                track_id=900000,
                label="screen",
                bbox=(0.5, 0.5, 1.0, 1.0),
                confidence=0.85,
                keypoints=[],
            )
            frame_events.append(screen_ev)
            spatial_events.append(screen_ev)
            detected = True

        if frame_events:
            associate_hand_object_proximity(frame_events)

        if not is_stage_perf:
            for p_ev in [e for e in frame_events if e.label == "person" and e.action_label in ("pointing", "waving", "demonstrating", "holding")]:
                existing_objs = [e for e in frame_events if e.label != "person"]
                synth_roi = generate_synthetic_demonstration_roi(p_ev, existing_objs)
                if synth_roi is not None:
                    frame_events.append(synth_roi)
                    spatial_events.append(synth_roi)
                    detected = True

        if not detected:
            spatial_events.append(SpatialEvent(
                timestamp=timestamp,
                frame_idx=int(timestamp * fps),
                track_id=0,
                label="saliency",
                bbox=(0.5, 0.5, 1.0, 1.0),
                confidence=0.1
            ))

    def analyze_video_single_pass(
        self,
        source_path: str,
        duration: float,
        fps: float,
        content_profile: Optional[str] = None,
    ) -> Tuple[List[SceneChange], List[SpatialEvent]]:
        """Single-pass FFmpeg decode at 960x540 feeding both GPU 3x3 scene detection and YOLO tracking."""
        import numpy as np
        import torch
        import torch.nn.functional as F

        if getattr(self, 'yolo_pose_model', None) is None and getattr(self, 'yoloe_model', None) is None:
            self._load_models()

        both_unavailable = (getattr(self, 'yoloe_model', None) is None) and (getattr(self, 'yolo_pose_model', "mock") == "mock")
        if both_unavailable:
            return self.detect_scene_changes(source_path, duration, fps), self.detect_spatial_events(
                source_path, duration, fps, content_profile=content_profile
            )

        self._reset_trackers()
        scene_changes: List[SceneChange] = []
        spatial_events: List[SpatialEvent] = []
        effective_interval = 1.0 if duration > 3600.0 else POSE_SAMPLE_INTERVAL
        sample_fps = 1.0 / effective_interval
        frame_w, frame_h = 960, 540
        frame_size = frame_w * frame_h * 3
        resolved_profile = (content_profile or os.getenv("AETHER_CONTENT_PROFILE", "")).upper()
        is_stage_perf = "STAGE_PERFORMANCE" in resolved_profile

        logger.info(
            f"Running single-pass Vision analysis ({sample_fps:.2f} fps, {frame_w}x{frame_h}, "
            f"stage_perf={is_stage_perf})..."
        )
        t0 = time.perf_counter()

        try:
            extract_cmd = [
                resolve_ffmpeg(), "-y",
                "-i", source_path,
                "-vf", f"fps={sample_fps},scale={frame_w}:{frame_h}",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "pipe:1"
            ]
            proc = subprocess.Popen(
                extract_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=frame_size * 4
            )
            prev_desc = None
            frame_idx = 0

            while True:
                raw = proc.stdout.read(frame_size)
                if len(raw) < frame_size:
                    break
                timestamp = frame_idx * effective_interval
                frame_np = np.frombuffer(raw, dtype=np.uint8).reshape(frame_h, frame_w, 3)

                # Downsample on GPU to 320x180 for 3x3 block scene-change detection
                t_frame = torch.from_numpy(frame_np.copy()).unsqueeze(0).permute(0, 3, 1, 2).float().to(self.device) / 255.0
                t_small = F.interpolate(t_frame, size=(180, 320), mode="bilinear", align_corners=False)
                curr_desc = self._compute_3x3_block_descriptors(t_small)
                if prev_desc is not None:
                    sc = self._eval_scene_transition(prev_desc, curr_desc, frame_idx, sample_fps, fps)
                    if sc is not None:
                        scene_changes.append(sc)
                prev_desc = curr_desc

                # Run YOLO pose + object tracking on the same decoded frame
                self._process_yolo_frame(
                    frame_np=frame_np,
                    timestamp=timestamp,
                    fps=fps,
                    frame_w=frame_w,
                    frame_h=frame_h,
                    frame_idx=frame_idx,
                    is_stage_perf=is_stage_perf,
                    spatial_events=spatial_events,
                )
                frame_idx += 1

            proc.wait()
        except Exception as e:
            logger.error(f"Single-pass vision analysis failed: {e}", exc_info=True)

        elapsed = time.perf_counter() - t0
        logger.info(
            f"Single-pass vision analysis complete in {elapsed:.2f}s: "
            f"{len(scene_changes)} scenes, {len(spatial_events)} spatial events."
        )
        return scene_changes, spatial_events

    def detect_spatial_events(
        self,
        source_path: str,
        duration: float,
        fps: float,
        content_profile: Optional[str] = None,
    ) -> List[SpatialEvent]:
        """Runs 3-tier tracking hierarchy (YOLO11s-Pose primary + ByteTrack, YOLO object detector, Saliency)."""
        self._reset_trackers()
        spatial_events = []
        logger.info(f"Running 3-tier spatial detection (sampling every {POSE_SAMPLE_INTERVAL}s)...")
        t0 = time.perf_counter()

        # Ensure models are loaded
        if getattr(self, 'yolo_pose_model', None) is None and getattr(self, 'yoloe_model', None) is None:
            self._load_models()

        # Check if both models are unavailable
        both_unavailable = (getattr(self, 'yoloe_model', None) is None) and (getattr(self, 'yolo_pose_model', "mock") == "mock")
        if both_unavailable:
            logger.warning("YOLO models unavailable. Generating mock spatial events.")
            t = 0.0
            idx = 0
            while t < duration:
                spatial_events.append(SpatialEvent(
                    timestamp=t,
                    frame_idx=int(t * fps),
                    track_id=0,
                    label="person",
                    bbox=(0.5, 0.5, 0.6, 0.8), # cx, cy, w, h
                    confidence=0.9,
                    keypoints=[(0.5, 0.1, 0.9)] * 17,
                    action_label="standing"
                ))
                t += POSE_SAMPLE_INTERVAL
                idx += 1
            return spatial_events

        resolved_profile = (content_profile or os.getenv("AETHER_CONTENT_PROFILE", "")).upper()
        is_stage_perf = "STAGE_PERFORMANCE" in resolved_profile

        try:
            effective_interval = 1.0 if duration > 3600.0 else POSE_SAMPLE_INTERVAL
            sample_fps = 1.0 / effective_interval
            frame_w, frame_h = 960, 540
            frame_size = frame_w * frame_h * 3
            extract_cmd = [
                resolve_ffmpeg(), "-y",
                "-i", source_path,
                "-vf", f"fps={sample_fps},scale={frame_w}:{frame_h}",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "pipe:1"
            ]

            proc = subprocess.Popen(
                extract_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=frame_size * 4
            )

            frame_idx = 0

            import numpy as np

            while True:
                raw = proc.stdout.read(frame_size)
                if len(raw) < frame_size:
                    break

                timestamp = frame_idx * effective_interval
                frame_np = np.frombuffer(raw, dtype=np.uint8).reshape(frame_h, frame_w, 3)
                self._process_yolo_frame(
                    frame_np=frame_np,
                    timestamp=timestamp,
                    fps=fps,
                    frame_w=frame_w,
                    frame_h=frame_h,
                    frame_idx=frame_idx,
                    is_stage_perf=is_stage_perf,
                    spatial_events=spatial_events,
                )
                frame_idx += 1

            proc.wait()

        except Exception as e:
            logger.error(f"Spatial detection failed: {e}", exc_info=True)

        elapsed = time.perf_counter() - t0
        logger.info(f"Spatial detection complete in {elapsed:.2f}s. Found {len(spatial_events)} events.")
        return spatial_events

    @staticmethod
    def _classify_gesture(keypoints: list) -> str:
        """Confidence-gated gesture classification from COCO 17-point skeleton."""
        try:
            if len(keypoints) < 17:
                return "unknown"

            def _ok(idx: int, min_conf: float = 0.35) -> bool:
                kp = keypoints[idx]
                c = kp[2] if len(kp) >= 3 else 1.0
                return c >= min_conf and (abs(kp[0]) > 1e-4 or abs(kp[1]) > 1e-4)

            l_ok = _ok(9) and _ok(5)
            r_ok = _ok(10) and _ok(6)
            if (l_ok and keypoints[9][1] < keypoints[5][1] - 0.05) or (r_ok and keypoints[10][1] < keypoints[6][1] - 0.05):
                if l_ok and r_ok and abs(keypoints[9][0] - keypoints[10][0]) > 0.30:
                    return "pointing"
                return "waving"

            if _ok(0) and _ok(5) and _ok(6) and _ok(11) and _ok(12):
                hip_center_y = (keypoints[11][1] + keypoints[12][1]) / 2.0
                shoulder_center_y = (keypoints[5][1] + keypoints[6][1]) / 2.0
                torso_len = hip_center_y - shoulder_center_y
                head_offset = shoulder_center_y - keypoints[0][1]
                if torso_len > 0.05 and 0 < head_offset <= torso_len * 0.40:
                    return "leaning_forward"

            return "standing"
        except (IndexError, TypeError):
            return "unknown"

    # Module-level helpers exposed on class
    compute_wrist_object_proximity = staticmethod(lambda kps, bbox: compute_wrist_object_proximity(kps, bbox))
    associate_hand_object_proximity = staticmethod(lambda events, thresh=None: associate_hand_object_proximity(events, thresh))
    generate_synthetic_demonstration_roi = staticmethod(lambda p, objs: generate_synthetic_demonstration_roi(p, objs))

    async def run(self):
        """Connects to NATS and processes video.ingest messages."""
        logger.info(f"Connecting to NATS at {self.nats_url}...")
        self.nc = await nats.connect(self.nats_url)
        self.js = self.nc.jetstream()

        # Subscribe to video.ingest (Durable Subscription with hardened config)
        sub = await self.js.subscribe(
            subject=VIDEO_INGEST,
            durable="vision_spoke",
            config=ConsumerConfig(ack_wait=600.0, max_ack_pending=12)
        )

        logger.info(f"Subscribed to '{VIDEO_INGEST}' as durable subscription. Awaiting messages...")

        try:
            async for msg in sub.messages:
                try:
                    payload = json.loads(msg.data.decode("utf-8"))
                    source_path = payload.get("source_path")
                    logger.info(f"Received vision ingest request for: {source_path}")

                    if not source_path or not os.path.exists(source_path):
                        logger.error(f"Invalid source path: {source_path}")
                        await msg.ack()
                        continue

                    # Lazy-load models on first job
                    await asyncio.to_thread(self._load_models)

                    # Get video metadata
                    duration, fps, width, height = await asyncio.to_thread(
                        self._get_video_info, source_path
                    )
                    logger.info(f"Video: {duration:.1f}s, {fps:.1f}fps, {width}x{height}")

                    # Run Kornia scene-change detection (GPU)
                    scene_changes = await asyncio.to_thread(
                        self.detect_scene_changes, source_path, duration, fps
                    )

                    # Run 3-tier spatial tracking hierarchy
                    spatial_events = await asyncio.to_thread(
                        self.detect_spatial_events, source_path, duration, fps
                    )

                    # Publish to metadata.vision
                    out_payload = {
                        "source_path": source_path,
                        "video_duration": duration,
                        "scene_changes": [sc.model_dump() for sc in scene_changes],
                        "spatial_events": [pe.model_dump() for pe in spatial_events],
                        "timestamp": time.time()
                    }

                    await self.js.publish(METADATA_VISION, json.dumps(out_payload).encode("utf-8"))
                    logger.info(f"Successfully published vision metadata to '{METADATA_VISION}' "
                               f"({len(scene_changes)} scene changes, {len(spatial_events)} spatial events)")

                    await msg.ack()
                except Exception as e:
                    logger.error(f"Error processing message in vision spoke: {str(e)}", exc_info=True)
                    await msg.nak()
        except asyncio.CancelledError:
            logger.info("Vision Spoke cancelled, closing...")
        finally:
            if self.nc:
                await self.nc.close()


if __name__ == "__main__":
    nats_url = os.getenv("NATS_URL", "nats://localhost:4222")
    spoke = VisionSpoke(nats_url)
    try:
        asyncio.run(spoke.run())
    except KeyboardInterrupt:
        logger.info("Shutdown requested.")
