"""
wsl2_gpu/generative_spoke.py
Division 1: End-to-End 1-Minute Narrative Video Orchestrator.

Coordinates:
1. Arbitrary-style 1-minute script planning (`ScriptDirector`)
2. Artifact-free per-shot voiceover + word alignment (`tts_engine`)
3. Native PyTorch Wan 2.1 14B synthesis (`wan_engine.WanNarrativeEngine`, default) or ComfyUI
4. PTS-resetting re-encode video concatenation via `wsl2_gpu.media_tools.run_ffmpeg`
5. GPU/CPU kinetic word-pop subtitle compositing (`SubtitleCompositor`)
6. Synchronized 48 kHz AAC 192 kbps muxing (`|v_dur - a_dur| <= 0.050s`, `-movflags +faststart`)
7. Atomic `GENERATIVE_STATUS_PATH` updates + CLI (`--request-json` / `--job-file`) + NATS (`generative.story`)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import shutil
import sys
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import torch
from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from shared.nats_subjects import GENERATIVE_STORY  # noqa: E402
from shared.paths import (  # noqa: E402
    GENERATIVE_STATUS_PATH,
    NARRATIVE_RENDERS_DIR,
    TMP_DIR,
    WAN_MODELS_DIR,
    configure_m_drive_isolation,
)
from shared.schemas import GenerativeStoryRequest  # noqa: E402
from wsl2_gpu.media_tools import (  # noqa: E402
    probe_video,
    run_ffmpeg,
    validate_av_durations,
)

logger = logging.getLogger("GenerativeSpoke")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


def compute_shot_frames_from_audio(
    audio_duration_sec: float,
    fps: int = 30,
    padding_sec: float = 0.5,
    max_frames: Optional[int] = None,
) -> int:
    """
    Computes exact video frame count based on spoken audio duration at target fps.
    For native Wan 16fps (`4k+1` rule) or 24fps/30fps timelines, snaps safely within bounds.
    """
    total_sec = max(0.5, float(audio_duration_sec) + float(padding_sec))
    frames = int(round(total_sec * fps))
    if fps <= 16:
        # Snap to Wan causal VAE 4k+1 cadence (plus tail trim allowance)
        k = max(4, int(math.ceil((frames - 1) / 4.0)))
        snapped = 4 * k + 1
        cap = max_frames if max_frames is not None else 129
        return max(17, min(cap, snapped))

    min_frames = 73 if fps <= 24 else 91
    max_limit = max_frames if max_frames is not None else (161 if fps <= 24 else int(round(16.0 * fps)))
    return max(min_frames, min(max_limit, frames))


def sanitize_clip_and_extract_anchor(
    raw_video_path: Path,
    clean_video_path: Path,
    extracted_frame_path: Path,
    fps: int = 30,
    total_frames: int = 91,
    trim_tail_frames: int = 4,
) -> Path:
    """
    Trims the trailing `trim_tail_frames` from a raw clip to eliminate boundary
    saturation/drift glitches, then extracts the final clean frame as PNG anchor for Shot N+1.
    """
    clean_video_path = Path(clean_video_path)
    extracted_frame_path = Path(extracted_frame_path)
    clean_video_path.parent.mkdir(parents=True, exist_ok=True)
    extracted_frame_path.parent.mkdir(parents=True, exist_ok=True)

    keep_frames = max(1, int(total_frames) - max(0, int(trim_tail_frames)))
    duration_sec = keep_frames / float(fps)

    run_ffmpeg(
        [
            "-y",
            "-i",
            str(raw_video_path),
            "-frames:v",
            str(keep_frames),
            "-t",
            f"{duration_sec:.4f}",
            "-vf",
            "setpts=PTS-STARTPTS,format=yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-r",
            str(fps),
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(clean_video_path),
        ]
    )

    run_ffmpeg(
        [
            "-y",
            "-sseof",
            "-0.05",
            "-i",
            str(clean_video_path),
            "-update",
            "1",
            "-q:v",
            "1",
            str(extracted_frame_path),
        ]
    )
    return extracted_frame_path


def build_concat_manifest(clips: List[Path], manifest_path: Path) -> Path:
    """Generates FFmpeg concat demuxer manifest file."""
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        for clip in clips:
            resolved = Path(clip).resolve()
            f.write(f"file '{resolved}'\n")
    return manifest_path


def concat_video_clips_pts_safe(clips: List[Path], output_path: Path, fps: int = 30) -> Path:
    """
    Concatenates multiple MP4 shots via filter_complex `concat=n=K:v=1:a=0` + `setpts=PTS-STARTPTS`
    re-encode (replacing `-c copy` so DTS/PTS discontinuities and boundary freezes are zero).
    """
    if not clips:
        raise ValueError("Cannot concatenate empty clip list")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if len(clips) == 1:
        run_ffmpeg(
            [
                "-y",
                "-i",
                str(clips[0]),
                "-vf",
                f"fps={fps},setpts=PTS-STARTPTS,format=yuv420p",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "16",
                "-an",
                str(output_path),
            ]
        )
        return output_path

    cmd: List[str] = ["-y"]
    filter_parts: List[str] = []
    for idx, clip in enumerate(clips):
        cmd.extend(["-i", str(clip)])
        filter_parts.append(f"[{idx}:v]fps={fps},setpts=PTS-STARTPTS,format=yuv420p[v{idx}]")

    in_labels = "".join(f"[v{i}]" for i in range(len(clips)))
    filter_graph = ";".join(filter_parts) + f";{in_labels}concat=n={len(clips)}:v=1:a=0[vout]"

    cmd.extend(
        [
            "-filter_complex",
            filter_graph,
            "-map",
            "[vout]",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "16",
            "-r",
            str(fps),
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(output_path),
        ]
    )
    run_ffmpeg(cmd)
    return output_path


def concat_audio_wavs(wavs: List[Path], output_wav: Path, sample_rate: int = 48000) -> Path:
    """Concatenates per-shot locked WAV files cleanly into a single 48 kHz mono PCM WAV."""
    if not wavs:
        raise ValueError("Cannot concatenate empty WAV list")
    output_wav = Path(output_wav)
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    cmd: List[str] = ["-y"]
    for w in wavs:
        cmd.extend(["-i", str(w)])
    in_labels = "".join(f"[{i}:a]" for i in range(len(wavs)))
    filter_graph = f"{in_labels}concat=n={len(wavs)}:v=0:a=1[aout]"
    cmd.extend(
        [
            "-filter_complex",
            filter_graph,
            "-map",
            "[aout]",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(output_wav),
        ]
    )
    run_ffmpeg(cmd)
    return output_wav


def composite_kinetic_subtitles_and_mux(
    video_path: Path,
    audio_path: Path,
    words: List[Dict[str, Any]],
    output_mp4_path: Path,
    fps: int = 30,
    width: int = 1080,
    height: int = 1920,
) -> Path:
    """
    Composites containerless kinetic word-pop subtitles via `SubtitleCompositor`
    and muxes with `audio_path` at `48000 Hz` AAC `192 kbps` with `-movflags +faststart`
    and `|v_dur - a_dur| <= 0.050s`.
    """
    import av  # type: ignore
    from wsl2_gpu.subtitle_compositor import SubtitleCompositor

    configure_m_drive_isolation()
    output_mp4_path = Path(output_mp4_path)
    output_mp4_path.parent.mkdir(parents=True, exist_ok=True)

    sub_video_path = Path(TMP_DIR) / f"subtitled_{output_mp4_path.stem}_{os.getpid()}.mp4"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    compositor = SubtitleCompositor()
    if words:
        compositor.build_word_atlas(words, target_w=width)

    with av.open(str(video_path), mode="r") as in_cont, av.open(str(sub_video_path), mode="w") as out_cont:
        in_stream = in_cont.streams.video[0]
        out_stream = out_cont.add_stream("libx264", rate=fps)
        out_stream.width = width
        out_stream.height = height
        out_stream.pix_fmt = "yuv420p"
        out_stream.options = {"crf": "17", "preset": "medium"}

        frame_idx = 0
        for frame in in_cont.decode(in_stream):
            rgb = frame.to_ndarray(format="rgb24")
            if words:
                t_sec = frame_idx / float(fps)
                frame_t = (
                    torch.from_numpy(rgb)
                    .to(device=device, dtype=torch.float32)
                    .div_(255.0)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                )
                out_t = compositor.composite_frame(
                    frame_t,
                    timestamp=t_sec,
                    words=words,
                    target_w=width,
                    target_h=height,
                )
                rgb = (
                    out_t[0]
                    .permute(1, 2, 0)
                    .clamp(0.0, 1.0)
                    .mul(255.0)
                    .byte()
                    .cpu()
                    .numpy()
                )
            out_frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for pkt in out_stream.encode(out_frame):
                out_cont.mux(pkt)
            frame_idx += 1

        for pkt in out_stream.encode():
            out_cont.mux(pkt)

    v_probe = probe_video(str(sub_video_path))
    v_dur = float(v_probe.get("duration") or 0.0)

    try:
        cmd_mux = [
            "-y",
            "-i",
            str(sub_video_path),
            "-i",
            str(audio_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-af",
            f"apad=whole_dur={v_dur:.4f}" if v_dur > 0.0 else "anull",
        ]
        if v_dur > 0.0:
            cmd_mux.extend(["-t", f"{v_dur:.4f}"])
        cmd_mux.extend(["-movflags", "+faststart", str(output_mp4_path)])
        run_ffmpeg(cmd_mux)
    finally:
        if sub_video_path.exists():
            try:
                sub_video_path.unlink()
            except Exception:
                pass

    return output_mp4_path


class VisualSceneSynthesizer:
    """
    Explicit dry-run-only visual frame synthesizer (`dry_run=True` unit test stub).
    Never invoked in live `dry_run=False` generation.
    """

    @staticmethod
    def render_scene_frame(
        prompt: str,
        shot_id: int,
        output_path: Path,
        width: int = 1080,
        height: int = 1920,
        seed: int = 42001,
    ) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        rng = np.random.RandomState(seed + shot_id * 31)

        img = Image.new("RGB", (width, height), (18, 22, 34))
        draw = ImageDraw.Draw(img)
        base_r, base_g, base_b = int(rng.randint(25, 95)), int(rng.randint(30, 110)), int(rng.randint(50, 140))
        for y in range(0, height, 4):
            ratio = y / float(height)
            col = (
                max(0, min(255, int(base_r + 70 * math.sin(ratio * math.pi + shot_id)))),
                max(0, min(255, int(base_g + 60 * ratio))),
                max(0, min(255, int(base_b + 80 * (1.0 - ratio)))),
            )
            draw.rectangle([0, y, width, y + 4], fill=col)

        for _ in range(18):
            cx = int(rng.randint(80, width - 80))
            cy = int(rng.randint(200, height - 260))
            rad = int(rng.randint(40, 160))
            accent = (int(rng.randint(120, 255)), int(rng.randint(120, 255)), int(rng.randint(140, 255)))
            draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=accent, width=4)

        img.save(str(output_path), quality=95)
        return output_path


class HeadlessVideoOrchestrator:
    """
    Programmatic multi-scene video orchestrator for 16 GB VRAM workstations.
    Uses native PyTorch `WanNarrativeEngine` (`dry_run=False` default), optional ComfyUI
    (`AETHER_GENERATIVE_BACKEND=comfyui`), or `VisualSceneSynthesizer` ONLY when `dry_run=True`.
    """

    def __init__(
        self,
        server_address: str = "127.0.0.1:8188",
        workflow_api_json_path: Optional[str] = None,
        output_dir: Optional[str] = None,
        dry_run: bool = False,
    ):
        configure_m_drive_isolation()
        self.server_address = server_address
        self.client_id = str(uuid.uuid4())
        self.output_dir = Path(output_dir or NARRATIVE_RENDERS_DIR)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dry_run = bool(dry_run)
        self.base_workflow: Dict[str, Any] = {}
        self.models_dir = Path(WAN_MODELS_DIR)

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
        try:
            req = urllib.request.Request(f"http://{self.server_address}/system_stats", method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _sleep_vllm_brain_if_requested(self) -> None:
        from wsl2_gpu.wan_engine import sleep_vllm_brain
        sleep_vllm_brain()

    def upload_conditioning_image(self, image_path: Path) -> str:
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

    def enqueue_prompt(self, workflow: Dict[str, Any]) -> str:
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
        req = urllib.request.Request(f"http://{self.server_address}/history/{prompt_id}", method="GET")
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data.get(prompt_id)

    def wait_for_prompt_completion(self, prompt_id: str, timeout: float = 900.0) -> Dict[str, Any]:
        deadline = time.time() + timeout
        try:
            import websockets  # type: ignore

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
        outputs = history_entry.get("outputs", {})
        for node_out in outputs.values():
            for key in ("gifs", "videos", "images"):
                for item in node_out.get(key, []):
                    fname = item.get("filename")
                    if not fname:
                        continue
                    qs = urllib.parse.urlencode(
                        {
                            "filename": fname,
                            "subfolder": item.get("subfolder", ""),
                            "type": item.get("type", "output"),
                        }
                    )
                    url = f"http://{self.server_address}/view?{qs}"
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    with urllib.request.urlopen(url, timeout=60) as resp, open(out_path, "wb") as f:
                        f.write(resp.read())
                    return out_path
        raise RuntimeError("No video output found in ComfyUI history entry.")

    def _is_wan_wrapper_workflow(self) -> bool:
        return any(
            isinstance(node, dict) and node.get("class_type") in ("WanVideoModelLoader", "WanVideoTextEncode", "WanVideoSampler")
            for node in self.base_workflow.values()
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
    ) -> Dict[str, Any]:
        wf = json.loads(json.dumps(self.base_workflow))

        if node_map is None and self._is_wan_wrapper_workflow():
            nmap = {"load_image": "6", "text_encode": "5", "i2v_cond": "8", "sampler": "9"}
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

        nmap = node_map or {"load_image": "10", "pos_prompt": "6", "neg_prompt": "7", "i2v_cond": "15", "sampler": "3"}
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
        initial_anchor_image: Optional[Path],
        scenes: List[Dict[str, Any]],
        negative_prompt: str = "blurry, distorted, low quality, morphing faces, subtitles, watermark",
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        job_id: Optional[str] = None,
        continuous_story: bool = True,
    ) -> Dict[str, Any]:
        """
        Executes multi-scene narrative video synthesis producing 1080x1920 @ 30fps shots:
        - Live default (`dry_run=False`): Native PyTorch `WanNarrativeEngine` (or ComfyUI if `AETHER_GENERATIVE_BACKEND=comfyui`)
        - Dry run (`dry_run=True` only): `VisualSceneSynthesizer` test stub
        """
        job_id = job_id or str(uuid.uuid4())[:8]
        job_dir = self.output_dir / f"job_{job_id}"
        job_dir.mkdir(parents=True, exist_ok=True)

        backend = os.getenv("AETHER_GENERATIVE_BACKEND", "native").strip().lower()
        use_comfy = (not self.dry_run) and backend == "comfyui" and bool(self.base_workflow) and self.is_comfyui_reachable()

        sanitized_scene_clips: List[Path] = []
        shot_metas: List[Dict[str, Any]] = []

        if self.dry_run:
            logger.info(f"🧪 Executing dry-run visual synthesizer ({len(scenes)} shots) in {job_dir}")
            for idx, scene in enumerate(scenes):
                scene_num = idx + 1
                if progress_callback:
                    progress_callback(scene_num, len(scenes), f"dry_run_shot_{scene_num}")
                fps = int(scene.get("fps", 30))
                raw_frames = int(scene.get("raw_frames", scene.get("num_frames", 91)))
                trim_tail = int(scene.get("trim_tail_frames", 4 if fps <= 16 else 2))
                sub_windows = scene.get("sub_window_frames")
                if sub_windows and isinstance(sub_windows, (list, tuple)):
                    post_trim_dur = sum(max(0.5, (int(wf) - trim_tail) / float(fps)) for wf in sub_windows)
                else:
                    post_trim_dur = max(0.5, (raw_frames - trim_tail) / float(fps))
                width = int(scene.get("width", 1080))
                height = int(scene.get("height", 1920))
                prompt = scene.get("prompt", "")
                seed = int(scene.get("seed", 42000 + scene_num * 17))
                target_frames_30 = max(1, int(round(post_trim_dur * 30.0)))
                trim_30 = int(round(trim_tail * (30.0 / fps))) if fps <= 16 else trim_tail
                total_frames_30 = target_frames_30 + trim_30
                total_dur = total_frames_30 / 30.0

                scene_frame_png = job_dir / f"scene_{scene_num:02d}_frame.png"
                raw_clip_path = job_dir / f"scene_{scene_num:02d}_raw.mp4"
                clean_clip_path = job_dir / f"scene_{scene_num:02d}_clean.mp4"
                next_anchor_path = job_dir / f"scene_{scene_num:02d}_next_anchor.png"

                VisualSceneSynthesizer.render_scene_frame(
                    prompt=prompt, shot_id=scene_num, output_path=scene_frame_png, width=width, height=height, seed=seed
                )
                self._render_motion_shot(
                    image_path=scene_frame_png,
                    output_path=raw_clip_path,
                    duration_sec=total_dur,
                    fps=30,
                    width=width,
                    height=height,
                    shot_id=scene_num,
                )
                sanitize_clip_and_extract_anchor(
                    raw_video_path=raw_clip_path,
                    clean_video_path=clean_clip_path,
                    extracted_frame_path=next_anchor_path,
                    fps=30,
                    total_frames=total_frames_30,
                    trim_tail_frames=trim_30,
                )
                probed = probe_video(str(clean_clip_path))
                actual_dur = float(probed.get("duration") or (target_frames_30 / 30.0))
                sanitized_scene_clips.append(clean_clip_path)
                shot_metas.append(
                    {
                        "shot_id": scene_num,
                        "output_mp4": str(clean_clip_path),
                        "post_trim_duration_sec": round(post_trim_dur, 4),
                        "actual_duration_sec": round(actual_dur, 4),
                    }
                )
        elif use_comfy:
            if initial_anchor_image is None or not Path(initial_anchor_image).exists():
                raise RuntimeError("ComfyUI backend requires an initial anchor image.")
            logger.info(f"🚀 Starting LIVE ComfyUI Wan 14B pipeline ({len(scenes)} shots) in {job_dir}")
            self._sleep_vllm_brain_if_requested()
            current_anchor_path = Path(initial_anchor_image)
            for idx, scene in enumerate(scenes):
                scene_num = idx + 1
                if progress_callback:
                    progress_callback(scene_num, len(scenes), f"comfy_shot_{scene_num}")
                width = int(scene.get("width", 1080))
                height = int(scene.get("height", 1920))
                raw_frames = int(scene.get("raw_frames", scene.get("num_frames", 97)))
                trim_tail = int(scene.get("trim_tail_frames", 4))
                seed = int(scene.get("seed", 42000 + scene_num * 17))
                uploaded_name = self.upload_conditioning_image(current_anchor_path)
                wf = self.mutate_workflow_for_scene(
                    uploaded_image_name=uploaded_name,
                    positive_prompt=scene.get("prompt", ""),
                    negative_prompt=negative_prompt,
                    seed=seed,
                    width=720,
                    height=1280,
                    num_frames=max(17, min(161, raw_frames)),
                )
                prompt_id = self.enqueue_prompt(wf)
                history_entry = self.wait_for_prompt_completion(prompt_id)
                comfy_raw = job_dir / f"scene_{scene_num:02d}_comfy.mp4"
                raw_clip_path = job_dir / f"scene_{scene_num:02d}_raw.mp4"
                self.download_output_video(history_entry, comfy_raw)
                run_ffmpeg(
                    [
                        "-y",
                        "-i",
                        str(comfy_raw),
                        "-vf",
                        f"scale={width}:{height}:flags=lanczos,fps=30,format=yuv420p",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "medium",
                        "-crf",
                        "16",
                        "-an",
                        str(raw_clip_path),
                    ]
                )
                clean_clip_path = job_dir / f"scene_{scene_num:02d}_clean.mp4"
                next_anchor_path = job_dir / f"scene_{scene_num:02d}_next_anchor.png"
                current_anchor_path = sanitize_clip_and_extract_anchor(
                    raw_video_path=raw_clip_path,
                    clean_video_path=clean_clip_path,
                    extracted_frame_path=next_anchor_path,
                    fps=16,
                    total_frames=raw_frames,
                    trim_tail_frames=trim_tail,
                )
                sanitized_scene_clips.append(clean_clip_path)
                shot_metas.append({"shot_id": scene_num, "output_mp4": str(clean_clip_path)})
        else:
            # Primary live path: Native PyTorch Wan 2.1 14B engine
            from wsl2_gpu.wan_engine import WanNarrativeEngine

            logger.info(f"🚀 Starting Native PyTorch Wan 2.1 14B pipeline ({len(scenes)} shots) in {job_dir}")
            engine = WanNarrativeEngine(models_dir=self.models_dir)
            shot_metas = engine.generate_narrative_shots(
                shots=scenes,
                output_dir=job_dir,
                negative_prompt=negative_prompt,
                initial_anchor_image=initial_anchor_image,
                continuous_story=continuous_story,
                progress_callback=progress_callback,
            )
            sanitized_scene_clips = [Path(m["output_mp4"]) for m in shot_metas]

        concat_manifest_path = job_dir / "concat_manifest.txt"
        build_concat_manifest(sanitized_scene_clips, concat_manifest_path)

        master_video_path = job_dir / "master_narrative_short_1080p30.mp4"
        concat_video_clips_pts_safe(sanitized_scene_clips, master_video_path, fps=30)

        return {
            "status": "success",
            "job_id": job_id,
            "job_dir": str(job_dir),
            "master_video_path": str(master_video_path),
            "scene_clips": [str(c) for c in sanitized_scene_clips],
            "shot_metas": shot_metas,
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
        shot_id: int = 1,
    ) -> Path:
        """Animates a dry-run keyframe image with smooth camera pan at 1080x1920 30fps."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        dur = max(0.5, float(duration_sec))

        if shot_id % 3 == 1:
            vf_filter = f"scale=1200:2133,crop={width}:{height}:'(in_w-out_w)/2':'(in_h-out_h)*(t/{dur:.4f})',fps={fps},format=yuv420p"
        elif shot_id % 3 == 2:
            vf_filter = f"scale=1280:2276,crop={width}:{height}:'(in_w-out_w)*(t/{dur:.4f})':'(in_h-out_h)/2',fps={fps},format=yuv420p"
        else:
            vf_filter = f"scale=1200:2133,crop={width}:{height}:'(in_w-out_w)/2':'(in_h-out_h)*(1.0-(t/{dur:.4f}))',fps={fps},format=yuv420p"

        run_ffmpeg(
            [
                "-y",
                "-loop",
                "1",
                "-i",
                str(image_path),
                "-t",
                f"{dur:.4f}",
                "-vf",
                vf_filter,
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "16",
                "-r",
                str(fps),
                "-pix_fmt",
                "yuv420p",
                str(output_path),
            ]
        )
        return output_path


# ─── End-to-End Division 1 Job Runner (Contract with M4 web_server.py) ───────

def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def run_narrative_job(
    request_dict: Dict[str, Any],
    *,
    status_path: Optional[Union[str, Path]] = None,
    status_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    dry_run: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Executes the complete Division 1 1-minute 9:16 narrative pipeline end-to-end:
      1. ScriptDirector (arbitrary style + 55-65s closed-form shot plan)
      2. Per-shot TTS (`post_trim_shot_dur - 0.3s`, padded cleanly) + Faster-Whisper word timestamps
      3. Native Wan 2.1 14B synthesis (`dry_run=False` default)
      4. PTS-resetting concat via `media_tools`
      5. Kinetic `SubtitleCompositor` burn-in + 48 kHz AAC 192 kbps mux + `-movflags +faststart`
      6. Output `master_narrative_short_1080p30.mp4`, `thumbnail.jpg`, `metadata.json` + atomic status JSON
    """
    configure_m_drive_isolation()
    req = GenerativeStoryRequest(**request_dict)
    job_id = req.job_id or str(uuid.uuid4())[:8]
    resolved_status_path = Path(status_path or GENERATIVE_STATUS_PATH)
    start_ts = time.time()

    if dry_run is None:
        dry_run = os.getenv("AETHER_ALLOW_DRY_RUN", "0") == "1" and (not torch.cuda.is_available())

    state: Dict[str, Any] = {
        "status": "processing",
        "job_id": job_id,
        "story_title": req.topic[:60],
        "genre": req.genre,
        "style": req.style,
        "narrative_mode": req.narrative_mode,
        "target_duration_sec": req.target_duration_sec,
        "current_shot": 0,
        "total_shots": req.num_shots or 10,
        "current_stage": "scripting",
        "master_video_path": None,
        "video_url": None,
        "thumbnail_url": None,
        "scene_clips": [],
        "shots": [],
        "started_at": start_ts,
        "timestamp": start_ts,
        "elapsed_seconds": 0.0,
        "recent_logs": [],
        "error": None,
    }

    def _publish_state(log_msg: Optional[str] = None) -> None:
        now = time.time()
        state["timestamp"] = now
        state["elapsed_seconds"] = round(now - start_ts, 2)
        if log_msg:
            state["recent_logs"].append(log_msg)
            state["recent_logs"] = state["recent_logs"][-80:]
        _atomic_write_json(resolved_status_path, state)
        if status_callback:
            try:
                status_callback(dict(state))
            except Exception:
                pass

    try:
        from wsl2_gpu.script_director import NarrativeGenre, NarrativeMode, ScriptDirector
        from wsl2_gpu.tts_engine import get_audio_duration_seconds, synthesize_speech_wav
        from wsl2_gpu.wan_engine import _worker_cuda_cleanup, sleep_vllm_brain

        _publish_state(f"🎬 Planning narrative script: '{req.topic}' (style={req.style or req.genre})")

        style_clean = (req.style or "").strip()
        req_genre_up = (req.genre or "").strip().upper()
        if style_clean and req_genre_up in ("PHOTOREAL_CINEMATIC", "SCI_FI", "CUSTOM_STYLE", ""):
            if req_genre_up == "PHOTOREAL_CINEMATIC" and any(k in style_clean.lower() for k in ("photoreal", "35mm", "alexa", "live action")):
                genre_enum = NarrativeGenre.PHOTOREAL_CINEMATIC
            else:
                genre_enum = NarrativeGenre.CUSTOM_STYLE
        else:
            genre_enum = getattr(
                NarrativeGenre,
                req_genre_up,
                NarrativeGenre.CUSTOM_STYLE if style_clean else NarrativeGenre.PHOTOREAL_CINEMATIC,
            )
        state["genre"] = genre_enum.value
        mode_enum = getattr(NarrativeMode, req.narrative_mode.upper(), NarrativeMode.SINGLE_CONTINUOUS_STORY)

        director = ScriptDirector()
        try:
            story = director.generate_story_script(
                topic=req.topic,
                genre=genre_enum,
                narrative_mode=mode_enum,
                num_shots=req.num_shots,
                style=req.style,
                target_duration_sec=req.target_duration_sec,
            )
        finally:
            if not dry_run:
                sleep_vllm_brain()
                _worker_cuda_cleanup()

        job_dir = Path(NARRATIVE_RENDERS_DIR) / f"job_{job_id}"
        work_dir = job_dir / "_work"
        work_dir.mkdir(parents=True, exist_ok=True)

        state["story_title"] = story.story_title
        state["total_shots"] = len(story.shots)
        state["shots"] = [
            {
                "shot_id": s.shot_id,
                "camera_direction": s.camera_direction,
                "dialogue": s.dialogue,
                "duration_sec": round(s.target_duration_sec, 4),
            }
            for s in story.shots
        ]
        state["current_stage"] = "tts_voiceover"
        _publish_state(f"📝 Script ready: '{story.story_title}' ({len(story.shots)} shots). Synthesizing voiceover...")

        # Stage 2: Per-shot TTS + Word Alignment (with strict [55.0, 64.5]s 1-min duration clamp)
        audio_clips: List[Path] = []
        word_ts_per_shot: List[List[Dict[str, Any]]] = []
        scene_dicts: List[Dict[str, Any]] = []
        planned_total = 0.0
        enforce_1min_bound = 55.0 <= float(req.target_duration_sec) <= 65.0
        max_total_1min = 64.5
        base_shot_durs = [
            sum((wf - s.trim_tail_frames) / float(s.fps) for wf in (getattr(s, "sub_window_frames", None) or [s.frame_count]))
            for s in story.shots
        ]

        for idx, shot in enumerate(story.shots):
            shot_wav = work_dir / f"shot_{shot.shot_id:02d}_voice.wav"
            _, word_ts = synthesize_speech_wav(
                shot.dialogue,
                shot_wav,
                voice_persona=shot.voice_persona,
                sample_rate=48000,
                target_duration_sec=shot.target_duration_sec,
            )
            actual_audio_dur = get_audio_duration_seconds(shot_wav)

            sub_windows = list(getattr(shot, "sub_window_frames", None) or [shot.frame_count])
            remaining_base = sum(base_shot_durs[idx + 1 :])
            max_shot_allowed = (
                max(shot.target_duration_sec, max_total_1min - planned_total - remaining_base)
                if enforce_1min_bound
                else 1e9
            )

            # Ensure closed-form 4k+1 frames cover actual audio duration without exceeding 64.5s total
            if actual_audio_dur > shot.target_duration_sec + 0.04:
                desired_dur = min(actual_audio_dur, max_shot_allowed)
                if desired_dur > shot.target_duration_sec + 0.04:
                    extra_native = int(math.ceil((desired_dur - shot.target_duration_sec) * shot.fps))
                    k_extra = int(math.ceil(extra_native / 4.0))
                    # Clamp k_extra so post-trim duration does not exceed max_shot_allowed
                    while k_extra > 0:
                        cand_last = sub_windows[-1] + 4 * k_extra
                        cand_dur = (
                            sum((wf - shot.trim_tail_frames) / float(shot.fps) for wf in sub_windows[:-1])
                            + (cand_last - shot.trim_tail_frames) / float(shot.fps)
                        )
                        if cand_dur <= max_shot_allowed + 1e-4:
                            break
                        k_extra -= 1
                    if k_extra > 0:
                        last_wf = sub_windows[-1] + 4 * k_extra
                        if last_wf <= 129:
                            sub_windows[-1] = last_wf
                        else:
                            sub_windows[-1] = 129
                            rem_native = last_wf - 129 + shot.trim_tail_frames
                            k_new = max(4, int(math.ceil((rem_native - 1) / 4.0)))
                            sub_windows.append(min(129, 4 * k_new + 1))

            post_trim_dur = sum((wf - shot.trim_tail_frames) / float(shot.fps) for wf in sub_windows)

            # If audio still slightly exceeds post_trim_dur, gently pace audio (atempo <= 1.25x) so duration stays <= 64.5s
            if actual_audio_dur > post_trim_dur - 0.05:
                target_speech_cap = max(0.5, post_trim_dur - 0.12)
                speed = min(1.25, max(1.02, actual_audio_dur / target_speech_cap))
                paced_tmp = Path(TMP_DIR) / f"paced_{shot_wav.stem}_{os.getpid()}.wav"
                run_ffmpeg(
                    [
                        "-y",
                        "-i",
                        str(shot_wav),
                        "-af",
                        f"atempo={speed:.4f},apad=whole_dur={post_trim_dur:.4f}",
                        "-t",
                        f"{post_trim_dur:.4f}",
                        "-ar",
                        "48000",
                        "-ac",
                        "1",
                        "-c:a",
                        "pcm_s16le",
                        str(paced_tmp),
                    ]
                )
                if paced_tmp.exists():
                    shutil.move(str(paced_tmp), str(shot_wav))
                    word_ts = [
                        {
                            **w,
                            "start": round(float(w["start"]) / speed, 3),
                            "end": round(min(post_trim_dur, float(w["end"]) / speed), 3),
                        }
                        for w in word_ts
                    ]

            raw_frames = sub_windows[0]
            state["shots"][idx]["duration_sec"] = round(post_trim_dur, 4)
            planned_total += post_trim_dur
            audio_clips.append(shot_wav)
            word_ts_per_shot.append(word_ts)
            scene_dicts.append(
                {
                    "shot_id": shot.shot_id,
                    "prompt": shot.action_prompt,
                    "dialogue": shot.dialogue,
                    "seed": shot.seed,
                    "width": 1080,
                    "height": 1920,
                    "raw_frames": raw_frames,
                    "sub_window_frames": sub_windows,
                    "num_frames": raw_frames,
                    "trim_tail_frames": shot.trim_tail_frames,
                    "fps": shot.fps,
                }
            )

        if enforce_1min_bound:
            # Final safety guard keeping total post-trim duration strictly inside [55.0, 64.5]s
            while planned_total > max_total_1min:
                trimmed_any = False
                for idx in sorted(range(len(scene_dicts)), key=lambda i: state["shots"][i]["duration_sec"], reverse=True):
                    sw = scene_dicts[idx]["sub_window_frames"]
                    if sw[-1] - 4 >= 21:
                        sw[-1] -= 4
                        scene_dicts[idx]["raw_frames"] = sw[0]
                        scene_dicts[idx]["num_frames"] = sw[0]
                        new_dur = sum((wf - scene_dicts[idx]["trim_tail_frames"]) / float(scene_dicts[idx]["fps"]) for wf in sw)
                        planned_total -= (state["shots"][idx]["duration_sec"] - new_dur)
                        state["shots"][idx]["duration_sec"] = round(new_dur, 4)
                        trimmed_any = True
                        if planned_total <= max_total_1min:
                            break
                if not trimmed_any:
                    break
            while planned_total < 55.0:
                added_any = False
                for idx in range(len(scene_dicts)):
                    sw = scene_dicts[idx]["sub_window_frames"]
                    if sw[-1] + 4 <= 129:
                        sw[-1] += 4
                        scene_dicts[idx]["raw_frames"] = sw[0]
                        scene_dicts[idx]["num_frames"] = sw[0]
                        new_dur = sum((wf - scene_dicts[idx]["trim_tail_frames"]) / float(scene_dicts[idx]["fps"]) for wf in sw)
                        planned_total += (new_dur - state["shots"][idx]["duration_sec"])
                        state["shots"][idx]["duration_sec"] = round(new_dur, 4)
                        added_any = True
                        if planned_total >= 55.0:
                            break
                if not added_any:
                    break

        # Stage 3: Video Generation (Native Wan 2.1 14B or explicit dry-run)
        state["current_stage"] = "video_synthesis"
        _publish_state(f"🎥 Synthesizing {len(scene_dicts)} shots ({planned_total:.2f}s target)...")

        orchestrator = HeadlessVideoOrchestrator(
            output_dir=str(NARRATIVE_RENDERS_DIR),
            dry_run=bool(dry_run),
        )

        def _on_shot_progress(cur_shot: int, total: int, msg: str) -> None:
            state["current_shot"] = cur_shot
            state["total_shots"] = total
            state["current_stage"] = msg
            _publish_state(f"Shot {cur_shot}/{total}: {msg}")

        gen_res = orchestrator.execute_narrative_pipeline_sync(
            initial_anchor_image=None,
            scenes=scene_dicts,
            negative_prompt=story.negative_prompt,
            progress_callback=_on_shot_progress,
            job_id=job_id,
            continuous_story=(mode_enum == NarrativeMode.SINGLE_CONTINUOUS_STORY),
        )

        # Stage 4 & 5: Lock each shot's audio & subtitle offsets to ACTUAL probed shot clip duration
        state["current_stage"] = "compositing_subtitles"
        _publish_state("✨ Locking per-shot audio/subtitles to exact rendered shot durations...")

        locked_audio_clips: List[Path] = []
        global_words: List[Dict[str, Any]] = []
        timeline_cursor = 0.0
        scene_clip_paths = [Path(p) for p in gen_res.get("scene_clips", [])]
        shot_metas = gen_res.get("shot_metas", [])

        for idx, (a_clip, word_ts) in enumerate(zip(audio_clips, word_ts_per_shot)):
            actual_shot_dur = float(state["shots"][idx]["duration_sec"])
            if idx < len(scene_clip_paths) and scene_clip_paths[idx].exists():
                p_info = probe_video(str(scene_clip_paths[idx]))
                if float(p_info.get("duration") or 0.0) > 0.0:
                    actual_shot_dur = float(p_info["duration"])
            elif idx < len(shot_metas) and float(shot_metas[idx].get("actual_duration_sec") or 0.0) > 0.0:
                actual_shot_dur = float(shot_metas[idx]["actual_duration_sec"])

            # Pad/lock shot WAV to exact actual_shot_dur (zero cumulative A/V drift across shots)
            locked_wav = work_dir / f"shot_{idx+1:02d}_locked.wav"
            run_ffmpeg(
                [
                    "-y",
                    "-i",
                    str(a_clip),
                    "-af",
                    f"apad=whole_dur={actual_shot_dur:.4f}",
                    "-t",
                    f"{actual_shot_dur:.4f}",
                    "-ar",
                    "48000",
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    str(locked_wav),
                ]
            )
            locked_audio_clips.append(locked_wav)

            for w in word_ts:
                w_start = timeline_cursor + float(w["start"])
                w_end = min(timeline_cursor + actual_shot_dur, timeline_cursor + float(w["end"]))
                if w_end > w_start:
                    global_words.append(
                        {
                            "word": w["word"],
                            "start": round(w_start, 3),
                            "end": round(w_end, 3),
                            "confidence": float(w.get("probability", 1.0)),
                        }
                    )

            state["shots"][idx]["duration_sec"] = round(actual_shot_dur, 4)
            timeline_cursor += actual_shot_dur

        master_audio_wav = work_dir / "master_audio_48k.wav"
        concat_audio_wavs(locked_audio_clips, master_audio_wav, sample_rate=48000)

        silent_video_path = Path(gen_res["master_video_path"])
        silent_copy = work_dir / "stitched_silent_1080p30.mp4"
        shutil.move(str(silent_video_path), str(silent_copy))

        final_mp4 = job_dir / "master_narrative_short_1080p30.mp4"
        composite_kinetic_subtitles_and_mux(
            video_path=silent_copy,
            audio_path=master_audio_wav,
            words=global_words,
            output_mp4_path=final_mp4,
            fps=30,
            width=1080,
            height=1920,
        )

        av_check = validate_av_durations(str(final_mp4), max_delta_ms=50.0)
        probe = probe_video(str(final_mp4))
        dur_sec = float(probe.get("duration") or timeline_cursor)

        thumb_path = job_dir / "thumbnail.jpg"
        thumb_seek = max(0.5, min(dur_sec * 0.25, dur_sec - 0.5))
        run_ffmpeg(["-y", "-ss", f"{thumb_seek:.2f}", "-i", str(final_mp4), "-vframes", "1", "-q:v", "2", str(thumb_path)])

        video_url = f"/api/media/narrative/{job_id}/master_narrative_short_1080p30.mp4"
        thumbnail_url = f"/api/media/narrative/{job_id}/thumbnail.jpg"

        metadata = {
            "job_id": job_id,
            "story_title": story.story_title,
            "topic": req.topic,
            "genre": story.genre.value,
            "style": req.style or story.style,
            "narrative_mode": story.narrative_mode.value,
            "duration_seconds": round(dur_sec, 3),
            "resolution": f"{probe.get('width', 1080)}x{probe.get('height', 1920)}",
            "fps": probe.get("fps", 30.0),
            "size_mb": round(os.path.getsize(final_mp4) / (1024 * 1024), 2),
            "video_url": video_url,
            "thumbnail_url": thumbnail_url,
            "shots": state["shots"],
            "av_validation": av_check,
            "created_at": time.time(),
        }
        _atomic_write_json(job_dir / "metadata.json", metadata)

        state.update(
            {
                "status": "completed",
                "current_shot": len(scene_dicts),
                "total_shots": len(scene_dicts),
                "current_stage": "completed",
                "master_video_path": str(final_mp4),
                "video_url": video_url,
                "thumbnail_url": thumbnail_url,
                "scene_clips": gen_res.get("scene_clips", []),
                "error": None,
            }
        )
        _publish_state(f"🎉 Master narrative video complete: {final_mp4} ({dur_sec:.2f}s, delta={av_check.get('delta_ms', 0):.1f}ms)")
        return {**state, "metadata": metadata}

    except Exception as exc:
        logger.exception(f"Division 1 narrative job {job_id} failed: {exc}")
        try:
            from wsl2_gpu.wan_engine import _worker_cuda_cleanup
            _worker_cuda_cleanup()
        except Exception:
            pass
        state["status"] = "failed"
        state["current_stage"] = "failed"
        state["error"] = str(exc)
        _publish_state(f"❌ Narrative job failed: {exc}")
        raise


async def run_nats_generative_worker(nats_url: Optional[str] = None) -> None:
    """Subscribes to `shared.nats_subjects.GENERATIVE_STORY` and executes Division 1 jobs."""
    import nats  # type: ignore

    url = nats_url or os.getenv("NATS_URL", "nats://localhost:4222")
    nc = await nats.connect(url)
    logger.info(f"Division 1 NATS worker subscribed to '{GENERATIVE_STORY}' on {url}")

    async def _on_msg(msg):
        try:
            payload = json.loads(msg.data.decode("utf-8"))
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, lambda: run_narrative_job(payload))
        except Exception as exc:
            logger.error(f"NATS generative.story job failed: {exc}")

    await nc.subscribe(GENERATIVE_STORY, cb=_on_msg)
    try:
        while True:
            await asyncio.sleep(1.0)
    finally:
        await nc.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Project Aether Division 1 Narrative Worker")
    parser.add_argument("--request-json", type=str, default=None, help="JSON string or path to JSON request")
    parser.add_argument("--job-file", type=str, default=None, help="Path to JSON request file")
    parser.add_argument("--status-path", type=str, default=None, help="Override status JSON output path")
    parser.add_argument("--dry-run", action="store_true", help="Run with explicit dry-run visual synthesizer")
    parser.add_argument("--nats-worker", action="store_true", help="Run persistent NATS subscriber on generative.story")
    args = parser.parse_args()

    if args.nats_worker:
        asyncio.run(run_nats_generative_worker())
        return

    raw = args.job_file or args.request_json
    if not raw:
        parser.error("Provide --request-json, --job-file, or --nats-worker")

    if os.path.isfile(raw):
        with open(raw, "r", encoding="utf-8") as f:
            req_dict = json.load(f)
    else:
        req_dict = json.loads(raw)

    res = run_narrative_job(
        req_dict,
        status_path=args.status_path,
        dry_run=True if args.dry_run else None,
    )
    print(json.dumps({"status": res["status"], "job_id": res["job_id"], "master_video_path": res["master_video_path"]}, indent=2))


if __name__ == "__main__":
    main()
