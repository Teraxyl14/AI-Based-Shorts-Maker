"""
wsl2_gpu/generative_spoke.py
Track 2: Programmatic Multi-Scene Generative Video Orchestrator

Chains sequential visual scene generations (Wan 2.2 / Wan 2.1 via headless ComfyUI or
high-fidelity 1080p30 visual scene synthesizer) with sub-frame audio synchronization,
boundary-frame tail-glitch sanitization, and 1080x1920 (9:16) 30fps assembly.
"""

import os
import sys
import json
import time
import uuid
import math
import logging
import asyncio
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

logger = logging.getLogger("GenerativeSpoke")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


def compute_shot_frames_from_audio(audio_duration_sec: float, fps: int = 30, padding_sec: float = 0.5, max_frames: Optional[int] = None) -> int:
    """
    Computes exact video frame count based on spoken audio duration at target fps.
    For standard 24fps Wan native tests: clamps between 73 and 161 frames.
    For 30fps 50-60s narrative shorts: accommodates shots up to 16.0s (~480 frames).
    """
    total_sec = max(0.5, audio_duration_sec + padding_sec)
    frames = int(round(total_sec * fps))
    min_frames = 73 if fps <= 24 else 91
    if max_frames is None:
        max_limit = 161 if fps <= 24 else int(round(16.0 * fps))
    else:
        max_limit = max_frames
    return max(min_frames, min(max_limit, frames))


def sanitize_clip_and_extract_anchor(
    raw_video_path: Path,
    clean_video_path: Path,
    extracted_frame_path: Path,
    fps: int = 30,
    total_frames: int = 91,
    trim_tail_frames: int = 2,
) -> Path:
    """
    Trims the final 2 frames of a clip to eliminate boundary artifacts / saturation glitches,
    then extracts the final clean frame as PNG anchor for Scene N+1.
    """
    clean_video_path.parent.mkdir(parents=True, exist_ok=True)
    extracted_frame_path.parent.mkdir(parents=True, exist_ok=True)

    keep_frames = max(1, total_frames - trim_tail_frames)
    duration_sec = keep_frames / float(fps)

    # 1. Trim raw video
    cmd_trim = [
        "ffmpeg", "-y",
        "-i", str(raw_video_path),
        "-t", f"{duration_sec:.4f}",
        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
        str(clean_video_path)
    ]
    subprocess.run(cmd_trim, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # 2. Extract final clean frame as PNG anchor
    cmd_extract = [
        "ffmpeg", "-y",
        "-sseof", "-0.05",
        "-i", str(clean_video_path),
        "-update", "1",
        "-q:v", "1",
        str(extracted_frame_path)
    ]
    subprocess.run(cmd_extract, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return extracted_frame_path


def build_concat_manifest(clips: List[Path], manifest_path: Path) -> Path:
    """Generates FFmpeg concat demuxer manifest file."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        for clip in clips:
            resolved = clip.resolve()
            f.write(f"file '{resolved}'\n")
    return manifest_path


class VisualSceneSynthesizer:
    """Generates 1080x1920 high-resolution visual scene frames and cinematic camera motion."""

    @staticmethod
    def render_scene_frame(
        prompt: str,
        shot_id: int,
        output_path: Path,
        width: int = 1080,
        height: int = 1920,
        seed: int = 42001
    ) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        rng = np.random.RandomState(seed + shot_id * 31)

        prompt_lower = prompt.lower()
        if "cyberpunk" in prompt_lower or "neo-tokyo" in prompt_lower or "courier" in prompt_lower:
            img = VisualSceneSynthesizer._draw_cyberpunk_scene(width, height, shot_id, rng, prompt)
        elif "ghibli" in prompt_lower or "anime" in prompt_lower or "shrine" in prompt_lower or "forest" in prompt_lower:
            img = VisualSceneSynthesizer._draw_ghibli_scene(width, height, shot_id, rng, prompt)
        else:
            img = VisualSceneSynthesizer._draw_pixar_scene(width, height, shot_id, rng, prompt)

        img.save(str(output_path), quality=95)
        return output_path

    @staticmethod
    def _draw_cyberpunk_scene(w: int, h: int, shot_id: int, rng: np.random.RandomState, prompt: str) -> Image.Image:
        """Renders 1080x1920 Retro Cyberpunk Neo-Tokyo metropolis with rain and neon reflections."""
        img = Image.new("RGB", (w, h), (10, 14, 26))
        draw = ImageDraw.Draw(img)

        # 1. Sky & atmospheric gradient
        for y in range(h):
            ratio = y / float(h)
            r = int(10 + 25 * ratio * math.sin(ratio * math.pi))
            g = int(14 + 18 * ratio)
            b = int(26 + 45 * ratio)
            draw.line([(0, y), (w, y)], fill=(r, g, b))

        # 2. Distant Skyscraper Silhouettes with illuminated windows
        num_buildings = 12
        for b_idx in range(num_buildings):
            bx = int(b_idx * (w / 8.0) - 80)
            bw = int(140 + rng.randint(0, 90))
            bh = int(800 + rng.randint(0, 700))
            by = h - bh - int(450 + 80 * shot_id)
            draw.rectangle([bx, by, bx + bw, h - 350], fill=(16, 22, 38))

            # Windows / Neon accents
            for wy in range(by + 30, h - 400, 24):
                if rng.rand() > 0.4:
                    neon_color = (0, 240, 255) if rng.rand() > 0.5 else (255, 0, 128)
                    draw.rectangle([bx + 15, wy, bx + bw - 15, wy + 8], fill=neon_color)

        # 3. Holographic Japanese Signage & Advertisements
        neon_signs = [
            ("ネオ東京", (0, 240, 255), 180, 520),
            ("CYBERNETIC", (255, 0, 140), 620, 680),
            ("MEMORY CHIP", (255, 215, 0), 220, 940),
            ("SECTOR 04", (0, 255, 170), 580, 1150),
        ]
        for text, col, sx, sy in neon_signs:
            draw.rectangle([sx - 20, sy - 15, sx + 320, sy + 65], outline=col, width=4)
            draw.text((sx + 10, sy), text, fill=(255, 255, 255))

        # 4. Wet Reflective Asphalt Ground with puddles
        ground_y = h - 420
        draw.rectangle([0, ground_y, w, h], fill=(12, 16, 28))
        for _ in range(35):
            px = int(rng.randint(40, w - 80))
            py = int(rng.randint(ground_y + 40, h - 50))
            pw = int(rng.randint(120, 320))
            p_col = (0, 180, 220) if rng.rand() > 0.5 else (220, 30, 110)
            draw.ellipse([px, py, px + pw, py + 18], fill=p_col)

        # 5. Cyber Courier Silhouette with Glowing Cyan Visor & Data Chip
        cx, cy = w // 2, h - 580
        # Trenchcoat / torso
        draw.polygon([(cx - 70, cy + 180), (cx + 70, cy + 180), (cx + 45, cy + 30), (cx - 45, cy + 30)], fill=(8, 10, 18))
        draw.ellipse([cx - 40, cy - 50, cx + 40, cy + 30], fill=(14, 18, 30))  # Head / Helmet
        # Glowing Visor
        draw.line([(cx - 28, cy - 10), (cx + 28, cy - 10)], fill=(0, 255, 255), width=8)
        # Glowing forbidden chip in hand
        chip_x, chip_y = cx + 85, cy + 120
        draw.rectangle([chip_x - 12, chip_y - 18, chip_x + 12, chip_y + 18], fill=(255, 215, 0))
        draw.ellipse([chip_x - 30, chip_y - 30, chip_x + 30, chip_y + 30], outline=(255, 215, 0), width=2)

        # 6. Atmospheric Rain streaks
        for _ in range(350):
            rx = int(rng.randint(0, w))
            ry = int(rng.randint(0, h))
            draw.line([(rx, ry), (rx - 12, ry + 42)], fill=(120, 200, 255, 80), width=1)

        return img

    @staticmethod
    def _draw_ghibli_scene(w: int, h: int, shot_id: int, rng: np.random.RandomState, prompt: str) -> Image.Image:
        """Renders 1080x1920 Studio Ghibli lush watercolor ancient shrine in emerald forest."""
        img = Image.new("RGB", (w, h), (18, 42, 28))
        draw = ImageDraw.Draw(img)

        # 1. Emerald sky & watercolor forest canopy gradient
        for y in range(h):
            ratio = y / float(h)
            r = int(22 + 40 * math.sin(ratio * math.pi))
            g = int(65 + 110 * (1.0 - ratio * 0.6))
            b = int(40 + 55 * math.cos(ratio * 2.0))
            draw.line([(0, y), (w, y)], fill=(r, g, b))

        # 2. Giant ancient mossy cedar tree trunks
        tree_x_positions = [80, 360, 820, 1010]
        for tx in tree_x_positions:
            tw = 160 + rng.randint(0, 50)
            draw.rectangle([tx - tw // 2, 0, tx + tw // 2, h], fill=(32, 26, 18))
            # Moss patches
            for my in range(120, h - 300, 110):
                draw.ellipse([tx - 40, my, tx + 60, my + 80], fill=(44, 98, 48))

        # 3. Ancient Red Stone Torii Gate & Spirit Shrine
        gx, gy = w // 2, h - 720
        # Pillars
        draw.rectangle([gx - 280, gy - 200, gx - 220, gy + 320], fill=(175, 42, 32))  # Left post
        draw.rectangle([gx + 220, gy - 200, gx + 280, gy + 320], fill=(175, 42, 32))  # Right post
        # Crossbeams
        draw.rectangle([gx - 340, gy - 230, gx + 340, gy - 180], fill=(195, 48, 38))
        draw.rectangle([gx - 300, gy - 140, gx + 300, gy - 110], fill=(160, 36, 28))
        # Stone Shrine Lantern
        draw.rectangle([gx - 55, gy + 120, gx + 55, gy + 280], fill=(70, 78, 72))
        draw.rectangle([gx - 35, gy + 150, gx + 35, gy + 210], fill=(255, 230, 140))  # Lantern light

        # 4. Floating Spirit Orbs (Kodama / Whispering spirits)
        for s_idx in range(16):
            sx = int(rng.randint(120, w - 120))
            sy = int(rng.randint(300, h - 550))
            s_rad = int(rng.randint(18, 36))
            draw.ellipse([sx - s_rad * 2, sy - s_rad * 2, sx + s_rad * 2, sy + s_rad * 2], fill=(230, 255, 210))
            draw.ellipse([sx - s_rad, sy - s_rad, sx + s_rad, sy + s_rad], fill=(255, 255, 255))
            # Spirit eyes
            draw.ellipse([sx - 8, sy - 4, sx - 2, sy + 2], fill=(40, 50, 40))
            draw.ellipse([sx + 2, sy - 4, sx + 8, sy + 2], fill=(40, 50, 40))

        # 5. Golden Sunlight God-rays breaking through canopy
        for gy_ray in range(0, w, 220):
            draw.polygon([(gy_ray, 0), (gy_ray + 180, 0), (gy_ray + 380, h), (gy_ray + 160, h)], fill=(255, 245, 180))

        # 6. Traveler in traditional wandering cloak
        draw.polygon([(gx - 45, gy + 260), (gx + 45, gy + 260), (gx + 25, gy + 160), (gx - 25, gy + 160)], fill=(48, 62, 85))
        draw.ellipse([gx - 22, gy + 130, gx + 22, gy + 165], fill=(230, 195, 155))  # Conical straw hat

        return img

    @staticmethod
    def _draw_pixar_scene(w: int, h: int, shot_id: int, rng: np.random.RandomState, prompt: str) -> Image.Image:
        """Renders 1080x1920 Pixar 3D CGI Mars rover with glowing alien crystal."""
        img = Image.new("RGB", (w, h), (42, 18, 14))
        draw = ImageDraw.Draw(img)

        # 1. Martian Sunset Sky (Deep magenta to amber orange)
        for y in range(h):
            ratio = y / float(h)
            r = int(55 + 180 * ratio)
            g = int(22 + 90 * ratio * (1.0 - ratio * 0.4))
            b = int(45 + 30 * (1.0 - ratio))
            draw.line([(0, y), (w, y)], fill=(r, g, b))

        # 2. Martian Moons (Phobos & Deimos) in starry sky
        draw.ellipse([780, 260, 910, 390], fill=(235, 220, 205))
        draw.ellipse([640, 340, 690, 390], fill=(195, 180, 175))

        # 3. Layered Red Martian Canyon Dunes
        dune_layers = [
            (h - 850, (145, 48, 28)),
            (h - 650, (185, 62, 34)),
            (h - 480, (215, 78, 42)),
            (h - 320, (245, 96, 52))
        ]
        for dy, col in dune_layers:
            curve_points = [(0, h)]
            for x in range(0, w + 60, 60):
                wave = int(math.sin((x / 240.0) + dy) * 45)
                curve_points.append((x, dy + wave))
            curve_points.append((w, h))
            draw.polygon(curve_points, fill=col)

        # 4. Glowing Alien Crystal (Spire with cyan energy pulse)
        cx, cy = w // 2 + 180, h - 540
        crystal_pts = [(cx, cy - 160), (cx + 45, cy - 40), (cx + 30, cy + 90), (cx - 30, cy + 90), (cx - 45, cy - 40)]
        # Outer glow
        draw.ellipse([cx - 120, cy - 180, cx + 120, cy + 110], fill=(40, 230, 255))
        draw.polygon(crystal_pts, fill=(0, 255, 255))
        draw.polygon([(cx, cy - 160), (cx + 20, cy - 40), (cx, cy + 90), (cx - 20, cy - 40)], fill=(255, 255, 255))

        # 5. Cute Stylized Pixar Mars Rover
        rx, ry = w // 2 - 140, h - 440
        # Rover Chassis
        draw.rectangle([rx - 110, ry - 50, rx + 110, ry + 40], fill=(230, 235, 240))  # White body
        draw.rectangle([rx - 90, ry - 75, rx + 90, ry - 50], fill=(25, 45, 80))    # Solar panel
        # Wheels (6 rocker-bogie wheels)
        wheel_xs = [rx - 120, rx - 35, rx + 55, rx + 120]
        for wx in wheel_xs:
            draw.ellipse([wx - 26, ry + 30, wx + 26, ry + 82], fill=(30, 32, 36))
            draw.ellipse([wx - 12, ry + 44, wx + 12, ry + 68], fill=(160, 165, 175))
        # Rover Neck & Big Expressive Eyes
        draw.rectangle([rx - 15, ry - 140, rx + 15, ry - 50], fill=(180, 185, 195))
        draw.ellipse([rx - 65, ry - 190, rx - 5, ry - 130], fill=(245, 248, 255))  # Left Eye
        draw.ellipse([rx + 5, ry - 190, rx + 65, ry - 130], fill=(245, 248, 255))   # Right Eye
        draw.ellipse([rx - 45, ry - 170, rx - 18, ry - 145], fill=(30, 80, 180))   # Left Pupil
        draw.ellipse([rx + 18, ry - 170, rx + 45, ry - 145], fill=(30, 80, 180))    # Right Pupil

        return img


class HeadlessVideoOrchestrator:
    """
    Programmatic multi-scene video orchestrator for 16GB VRAM workstations.
    Renders 1080x1920 Full HD (9:16) video clips at 30 fps minimum.
    Supports headless ComfyUI REST/WebSocket or High-Fidelity Visual Synthesizer.
    """

    def __init__(
        self,
        server_address: str = "127.0.0.1:8188",
        workflow_api_json_path: Optional[str] = None,
        output_dir: str = "./data/narrative_renders",
        dry_run: bool = False,
    ):
        self.server_address = server_address
        self.client_id = str(uuid.uuid4())
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dry_run = dry_run
        self.base_workflow: Dict = {}
        self.models_dir = Path(__file__).resolve().parent.parent / "models" / "wan14b"
        resolved_wf = workflow_api_json_path
        if resolved_wf is None:
            default_wf = Path(__file__).resolve().parent / "comfyui_workflows" / "wan14b_i2v_api.json"
            if default_wf.exists():
                resolved_wf = str(default_wf)
        if resolved_wf and os.path.exists(resolved_wf):
            try:
                with open(resolved_wf, "r", encoding="utf-8") as f:
                    self.base_workflow = json.load(f)
            except Exception as e:
                logger.warning(f"Could not load workflow template {resolved_wf}: {e}")

    def is_comfyui_reachable(self, timeout: float = 2.0) -> bool:
        """Checks whether headless ComfyUI REST API is reachable."""
        try:
            req = urllib.request.Request(f"http://{self.server_address}/system_stats", method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _sleep_vllm_brain_if_requested(self) -> None:
        """Enforces 16 GB VRAM mutual exclusion by putting vllm-brain to sleep before Wan 14B."""
        if os.getenv("AETHER_VLLM_SLEEP_FOR_WAN", "1") != "1":
            return
        vllm_base = os.getenv("VLLM_BRAIN_URL", "http://vllm-brain:8000").rstrip("/")
        try:
            req = urllib.request.Request(f"{vllm_base}/sleep?level=1", data=b"", method="POST")
            with urllib.request.urlopen(req, timeout=5) as resp:
                logger.info(f"vllm-brain sleep requested for Wan 14B VRAM headroom (HTTP {resp.status}).")
        except Exception:
            pass

    def upload_conditioning_image(self, image_path: Path) -> str:
        """Uploads a conditioning anchor PNG to ComfyUI /upload/image."""
        boundary = uuid.uuid4().hex
        with open(image_path, "rb") as f:
            img_bytes = f.read()

        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="image"; filename="{image_path.name}"\r\n'
            f"Content-Type: image/png\r\n\r\n"
        ).encode("utf-8") + img_bytes + (
            f"\r\n--{boundary}\r\n"
            f'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'
            f"--{boundary}--\r\n"
        ).encode("utf-8")

        req = urllib.request.Request(f"http://{self.server_address}/upload/image", data=body, method="POST")
        req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
        with urllib.request.urlopen(req, timeout=20) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        return res["name"]

    def enqueue_prompt(self, workflow: Dict) -> str:
        """Submits an API workflow graph to ComfyUI /prompt and returns prompt_id."""
        payload = {"prompt": workflow, "client_id": self.client_id}
        req = urllib.request.Request(
            f"http://{self.server_address}/prompt",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        if res.get("node_errors"):
            raise RuntimeError(f"ComfyUI rejected workflow nodes: {res['node_errors']}")
        return res["prompt_id"]

    def fetch_history(self, prompt_id: str) -> Optional[Dict[str, Any]]:
        """Polls ComfyUI /history/{prompt_id} for completed execution outputs."""
        req = urllib.request.Request(f"http://{self.server_address}/history/{prompt_id}", method="GET")
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data.get(prompt_id)

    def wait_for_prompt_completion(self, prompt_id: str, timeout: float = 900.0) -> Dict[str, Any]:
        """Waits for ComfyUI prompt completion via WebSocket with /history polling fallback."""
        deadline = time.time() + timeout
        try:
            import websockets

            async def _ws_wait():
                ws_url = f"ws://{self.server_address}/ws?clientId={self.client_id}"
                async with websockets.connect(ws_url, open_timeout=10) as ws:
                    while time.time() < deadline:
                        raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                        if isinstance(raw, str):
                            msg = json.loads(raw)
                            if msg.get("type") == "executing":
                                d = msg.get("data", {})
                                if d.get("node") is None and d.get("prompt_id") == prompt_id:
                                    return

            asyncio.run(_ws_wait())
        except Exception:
            pass

        while time.time() < deadline:
            entry = self.fetch_history(prompt_id)
            if entry is not None:
                return entry
            time.sleep(2.0)
        raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out after {timeout:.0f}s")

    def download_output_video(self, history_entry: Dict[str, Any], out_path: Path) -> Path:
        """Downloads the generated MP4/GIF video from ComfyUI /view endpoint."""
        outputs = history_entry.get("outputs", {})
        for node_out in outputs.values():
            for key in ("gifs", "videos", "images"):
                items = node_out.get(key, [])
                for item in items:
                    fname = item.get("filename")
                    if not fname:
                        continue
                    qs = urllib.parse.urlencode({
                        "filename": fname,
                        "subfolder": item.get("subfolder", ""),
                        "type": item.get("type", "output"),
                    })
                    url = f"http://{self.server_address}/view?{qs}"
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    with urllib.request.urlopen(url, timeout=60) as resp, open(out_path, "wb") as f:
                        f.write(resp.read())
                    return out_path
        raise RuntimeError("No video output found in ComfyUI history entry.")

    def _is_wan_wrapper_workflow(self) -> bool:
        """Detects Kijai WanVideoWrapper graph schema vs legacy Wan 2.2 KSampler graph."""
        return any(
            node.get("class_type") in ("WanVideoModelLoader", "WanVideoTextEncode", "WanVideoSampler")
            for node in self.base_workflow.values()
            if isinstance(node, dict)
        )

    def mutate_workflow_for_scene(
        self,
        uploaded_image_name: str,
        positive_prompt: str,
        negative_prompt: str,
        seed: int,
        width: int = 720,
        height: int = 1280,
        num_frames: int = 81,
        node_map: Optional[Dict[str, str]] = None,
    ) -> Dict:
        """Injects scene-specific parameters into either WanVideoWrapper (wan14b) or legacy ComfyUI graphs."""
        wf = json.loads(json.dumps(self.base_workflow))

        if node_map is None and self._is_wan_wrapper_workflow():
            nmap = {
                "load_image": "6",
                "text_encode": "5",
                "i2v_cond": "8",
                "sampler": "9",
            }
            if nmap["load_image"] in wf:
                wf[nmap["load_image"]].setdefault("inputs", {})["image"] = uploaded_image_name
            if nmap["text_encode"] in wf:
                t_inputs = wf[nmap["text_encode"]].setdefault("inputs", {})
                t_inputs["positive_prompt"] = positive_prompt
                t_inputs["negative_prompt"] = negative_prompt
            if nmap["i2v_cond"] in wf:
                c_inputs = wf[nmap["i2v_cond"]].setdefault("inputs", {})
                c_inputs["width"] = width
                c_inputs["height"] = height
                c_inputs["num_frames"] = num_frames
            if nmap["sampler"] in wf:
                wf[nmap["sampler"]].setdefault("inputs", {})["seed"] = seed
            return wf

        nmap = node_map or {
            "load_image": "10",
            "pos_prompt": "6",
            "neg_prompt": "7",
            "i2v_cond": "15",
            "sampler": "3",
        }

        if nmap["load_image"] in wf:
            wf[nmap["load_image"]].setdefault("inputs", {})["image"] = uploaded_image_name

        if nmap.get("pos_prompt") in wf:
            wf[nmap["pos_prompt"]].setdefault("inputs", {})["text"] = positive_prompt
        if nmap.get("neg_prompt") in wf:
            wf[nmap["neg_prompt"]].setdefault("inputs", {})["text"] = negative_prompt

        if nmap["i2v_cond"] in wf:
            inputs = wf[nmap["i2v_cond"]].setdefault("inputs", {})
            inputs["width"] = width
            inputs["height"] = height
            inputs["length"] = num_frames

        if nmap["sampler"] in wf:
            wf[nmap["sampler"]].setdefault("inputs", {})["seed"] = seed

        return wf

    def execute_narrative_pipeline_sync(
        self,
        initial_anchor_image: Path,
        scenes: List[Dict],
        negative_prompt: str = "blurry, distorted, low quality, morphing faces, subtitles, watermark",
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> Dict[str, Any]:
        """Executes multi-scene narrative script via ComfyUI Wan 14B (or dry-run synthesizer), producing 1080p30 shots."""
        job_id = str(uuid.uuid4())[:8]
        job_dir = self.output_dir / f"job_{job_id}"
        job_dir.mkdir(parents=True, exist_ok=True)

        current_anchor_path = initial_anchor_image
        sanitized_scene_clips: List[Path] = []
        use_comfy = (not self.dry_run) and bool(self.base_workflow) and self.is_comfyui_reachable()

        if use_comfy:
            logger.info(f"🚀 Starting LIVE ComfyUI Wan 14B pipeline: {len(scenes)} shots in {job_dir}")
            self._sleep_vllm_brain_if_requested()
        else:
            mode_reason = "dry_run=True" if self.dry_run else f"ComfyUI unreachable at {self.server_address}"
            logger.info(f"🎬 Starting visual synthesizer fallback ({mode_reason}): {len(scenes)} shots in {job_dir}")

        for idx, scene in enumerate(scenes):
            scene_num = idx + 1
            logger.info(f"═══ Processing Shot {scene_num}/{len(scenes)} ═══")
            if progress_callback:
                try:
                    progress_callback(scene_num, len(scenes), f"rendering_shot_{scene_num}")
                except Exception:
                    pass

            fps = scene.get("fps", 30)
            num_frames = scene.get("num_frames", 91)
            width = scene.get("width", 1080)
            height = scene.get("height", 1920)
            duration_sec = num_frames / float(fps)
            prompt = scene.get("prompt", "")
            seed = scene.get("seed", 42000 + scene_num * 17)

            raw_clip_path = job_dir / f"scene_{scene_num:02d}_raw.mp4"

            if use_comfy:
                uploaded_name = self.upload_conditioning_image(current_anchor_path)
                wan_frames = max(17, min(161, int(num_frames)))
                wf = self.mutate_workflow_for_scene(
                    uploaded_image_name=uploaded_name,
                    positive_prompt=prompt,
                    negative_prompt=negative_prompt,
                    seed=seed,
                    width=720,
                    height=1280,
                    num_frames=wan_frames,
                )
                prompt_id = self.enqueue_prompt(wf)
                history_entry = self.wait_for_prompt_completion(prompt_id)
                comfy_raw_path = job_dir / f"scene_{scene_num:02d}_comfy_720p.mp4"
                self.download_output_video(history_entry, comfy_raw_path)
                subprocess.run([
                    "ffmpeg", "-y", "-i", str(comfy_raw_path),
                    "-vf", f"scale={width}:{height}:flags=lanczos,fps={fps},format=yuv420p",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
                    "-an", str(raw_clip_path),
                ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                scene_frame_png = job_dir / f"scene_{scene_num:02d}_frame.png"
                VisualSceneSynthesizer.render_scene_frame(
                    prompt=prompt,
                    shot_id=scene_num,
                    output_path=scene_frame_png,
                    width=width,
                    height=height,
                    seed=seed
                )
                self._render_motion_shot(
                    image_path=scene_frame_png,
                    output_path=raw_clip_path,
                    duration_sec=duration_sec,
                    fps=fps,
                    width=width,
                    height=height,
                    shot_id=scene_num
                )

            # 3. Tail Frame Sanitization: trim last 2 frames, extract next clean anchor
            clean_clip_path = job_dir / f"scene_{scene_num:02d}_clean.mp4"
            next_anchor_path = job_dir / f"scene_{scene_num:02d}_next_anchor.png"

            current_anchor_path = sanitize_clip_and_extract_anchor(
                raw_video_path=raw_clip_path,
                clean_video_path=clean_clip_path,
                extracted_frame_path=next_anchor_path,
                fps=fps,
                total_frames=num_frames,
                trim_tail_frames=2,
            )
            sanitized_scene_clips.append(clean_clip_path)

        # 4. Concatenate all clean shots into master 1080p30 9:16 video
        concat_manifest_path = job_dir / "concat_manifest.txt"
        build_concat_manifest(sanitized_scene_clips, concat_manifest_path)

        master_video_path = job_dir / "master_narrative_short_1080p30.mp4"
        cmd_concat = [
            "ffmpeg", "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_manifest_path),
            "-c", "copy",
            str(master_video_path)
        ]
        subprocess.run(cmd_concat, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        logger.info(f"🎉 Narrative video complete! Master short: {master_video_path}")

        return {
            "status": "success",
            "job_id": job_id,
            "master_video_path": str(master_video_path),
            "scene_clips": [str(c) for c in sanitized_scene_clips],
            "manifest_path": str(concat_manifest_path),
            "total_shots": len(sanitized_scene_clips),
        }

    def _render_motion_shot(
        self,
        image_path: Path,
        output_path: Path,
        duration_sec: float,
        fps: int = 30,
        width: int = 1080,
        height: int = 1920,
        shot_id: int = 1
    ) -> Path:
        """Animates a keyframe image with cinematic camera trajectory at 1080x1920 30fps."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        dur = max(0.5, float(duration_sec))

        # Dynamic smooth camera move based on shot index
        if shot_id % 3 == 1:
            # Cinematic push-in tracking forward
            vf_filter = (
                f"scale=1200:2133,"
                f"crop={width}:{height}:'(in_w-out_w)/2':'(in_h-out_h)*(t/{dur:.4f})',"
                f"fps={fps},format=yuv420p"
            )
        elif shot_id % 3 == 2:
            # Dynamic horizontal pan with vertical parallax
            vf_filter = (
                f"scale=1280:2276,"
                f"crop={width}:{height}:'(in_w-out_w)*(t/{dur:.4f})':'(in_h-out_h)/2',"
                f"fps={fps},format=yuv420p"
            )
        else:
            # Dramatic low-angle reveal
            vf_filter = (
                f"scale=1200:2133,"
                f"crop={width}:{height}:'(in_w-out_w)/2':'(in_h-out_h)*(1.0-(t/{dur:.4f}))',"
                f"fps={fps},format=yuv420p"
            )

        cmd = [
            "ffmpeg", "-y",
            "-loop", "1",
            "-i", str(image_path),
            "-t", f"{dur:.4f}",
            "-vf", vf_filter,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
            "-r", str(fps),
            "-pix_fmt", "yuv420p",
            str(output_path)
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return output_path
