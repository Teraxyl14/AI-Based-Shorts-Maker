"""
wsl2_gpu/wan_engine.py
Native Low-Level PyTorch Wan 2.1 14B Inference Engine (Division 1).

Clean, original PyTorch + `safetensors.safe_open` implementation operating directly
on cached weights in `models/wan14b/`:
- Kijai FP8 E4M3FN zero-scale safe streaming & block swapping (`WanBlockSwapExecutor`)
  staying strictly < 14.5 GB VRAM on 16 GB RTX 5080 and avoiding Windows pagefile exhaustion
- Sub-Stage 1: `UMT5EncoderFP8` (24-layer UMT5-XXL + SentencePiece tokenizer)
- Sub-Stage 2: `CLIPVisionHEncoder` (32-layer ViT-H/14 FP16)
- Sub-Stage 3: `WanCausal3DVAE` (Causal 3D VAE with spatial+temporal tiling)
- Sub-Stage 4: `WanDiT3D` (40-block 16-ch T2V & 36-ch I2V DiT + Flow-Matching UniPC solver)
- Closed-form duration & frame-trim arithmetic (4k+1 @ 16fps -> trim 4 tail frames -> 1080x1920 @ 30fps)
"""

from __future__ import annotations

import gc
import logging
import math
import os
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from shared.paths import (  # noqa: E402
    TMP_DIR,
    WAN_MODELS_DIR,
    WAN_TOKENIZER_DIR,
    configure_m_drive_isolation,
)
from wsl2_gpu.media_tools import probe_video, run_ffmpeg  # noqa: E402

logger = logging.getLogger("WanEngine")


# ─── Constants & Hardware Guards ─────────────────────────────────────────────

DEFAULT_GEN_RES_480P: Tuple[int, int] = (480, 832)   # (W, H) 9:16 portrait
DEFAULT_GEN_RES_720P: Tuple[int, int] = (720, 1280)  # (W, H) 9:16 portrait
TARGET_OUT_RES: Tuple[int, int] = (1080, 1920)       # (W, H) Full HD 9:16
NATIVE_FPS: int = 16
TARGET_FPS: int = 30
MAX_VRAM_GB: float = 13.5
MAX_GPU_TEMP_C: float = 82.0

# Wan 2.1 Causal 3D VAE latent channel normalization constants (16 channels)
WAN_VAE_MEAN = [
    -0.7571, -0.7089, -0.9113, 0.1075,
    -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632,
    -0.1922, -0.9497, 0.2503, -0.2921,
]
WAN_VAE_STD = [
    2.8184, 1.4541, 2.3275, 2.6558,
    1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579,
    1.6382, 1.1253, 2.8251, 1.9160,
]


def get_generation_resolution() -> Tuple[int, int]:
    """Returns `(width, height)` for native DiT generation (`480x832` default, `720x1280` if `AETHER_WAN_RES=720p`)."""
    res_env = os.getenv("AETHER_WAN_RES", "480p").strip().lower()
    if res_env in ("720p", "720x1280", "hd"):
        return DEFAULT_GEN_RES_720P
    return DEFAULT_GEN_RES_480P


def compute_closed_form_shot_plan(
    target_duration_sec: float = 60.0,
    num_shots: Optional[int] = None,
    fps: int = NATIVE_FPS,
    trim_tail_frames: int = 4,
) -> List[Dict[str, Any]]:
    """
    Computes closed-form `4k+1` raw diffusion frame counts and post-trim durations
    landing inside `[55.0, 65.0]s` for 1-minute mode. When `num_shots` is small
    (e.g., `num_shots=4` for 60s), automatically splits each logical shot into chained
    4k+1 sub-windows so total duration stays inside `[55.0, 65.0]s`.
    """
    if num_shots is None:
        num_shots = 10 if target_duration_sec >= 45.0 else max(3, int(round(target_duration_sec / 5.5)))

    num_shots = max(1, int(num_shots))
    max_window_raw = 129
    max_window_post_trim_dur = max(1.0, (max_window_raw - trim_tail_frames) / float(fps))
    desired_shot_dur = target_duration_sec / float(num_shots)
    sub_windows_per_shot = max(1, int(math.ceil(desired_shot_dur / max_window_post_trim_dur)))

    desired_win_dur = desired_shot_dur / float(sub_windows_per_shot)
    desired_raw = desired_win_dur * fps + trim_tail_frames
    k = max(4, int(round((desired_raw - 1.0) / 4.0)))
    win_raw = max(17, min(max_window_raw, 4 * k + 1))

    shot_sub_windows: List[List[int]] = [[win_raw] * sub_windows_per_shot for _ in range(num_shots)]

    # Fine-tune 4k+1 window lengths so total post-trim duration hits target_duration_sec cleanly
    if target_duration_sec >= 45.0:
        for idx in range(num_shots * sub_windows_per_shot):
            s_i = idx // sub_windows_per_shot
            w_i = idx % sub_windows_per_shot
            cur_total = sum(
                (rf - trim_tail_frames) / float(fps)
                for sw in shot_sub_windows
                for rf in sw
            )
            if cur_total < 56.5 and shot_sub_windows[s_i][w_i] + 4 <= max_window_raw:
                shot_sub_windows[s_i][w_i] += 4
            elif cur_total > 63.5 and shot_sub_windows[s_i][w_i] - 4 >= 21:
                shot_sub_windows[s_i][w_i] -= 4

    plan: List[Dict[str, Any]] = []
    for idx, sw in enumerate(shot_sub_windows):
        pt_native = sum(max(1, rf - trim_tail_frames) for rf in sw)
        pt_dur = pt_native / float(fps)
        out_30fps = sum(max(1, int(round(((rf - trim_tail_frames) / float(fps)) * TARGET_FPS))) for rf in sw)
        plan.append(
            {
                "shot_id": idx + 1,
                "raw_frames": sw[0],
                "sub_window_frames": sw,
                "trim_tail_frames": trim_tail_frames,
                "post_trim_native_frames": pt_native,
                "post_trim_duration_sec": round(pt_dur, 4),
                "output_frames_30fps": out_30fps,
                "native_fps": fps,
                "target_fps": TARGET_FPS,
            }
        )
    return plan


def sleep_vllm_brain() -> None:
    """Invokes `POST /sleep?level=1` on VLLM_BRAIN_URL before loading heavy Wan weights."""
    if os.getenv("AETHER_VLLM_SLEEP_FOR_WAN", "1") != "1":
        return
    base = (os.getenv("VLLM_BRAIN_URL") or os.getenv("AETHER_VLLM_URL") or "http://vllm-brain:8000").rstrip("/")
    if base.endswith("/v1/chat/completions"):
        base = base[: -len("/v1/chat/completions")]
    elif base.endswith("/v1"):
        base = base[: -len("/v1")]
    try:
        req = urllib.request.Request(f"{base}/sleep?level=1", data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=15) as resp:
            logger.info(f"vllm-brain sleep(level=1) acknowledged (HTTP {resp.status}).")
    except Exception as exc:
        logger.debug(f"vllm-brain sleep skipped ({exc}).")


def _worker_cuda_cleanup() -> None:
    """Strict between-stage host RAM and CUDA VRAM reclamation."""
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass


def get_gpu_temperature_c() -> Optional[float]:
    """Queries GPU temperature via pynvml or nvidia-smi."""
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        temp = float(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
        pynvml.nvmlShutdown()
        return temp
    except Exception:
        pass
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if res.returncode == 0 and res.stdout.strip():
            return float(res.stdout.strip().splitlines()[0].strip())
    except Exception:
        pass
    return None


def check_gpu_budget(min_free_gb: float = 2.0, max_temp_c: float = MAX_GPU_TEMP_C) -> Dict[str, Any]:
    """
    Verifies GPU VRAM availability (`< 14.5 GB` active target) and thermal headroom (`< 82°C`).
    Applies a brief thermal cooldown if GPU temperature exceeds `max_temp_c`.
    """
    info: Dict[str, Any] = {"cuda_available": torch.cuda.is_available(), "free_gb": 0.0, "total_gb": 0.0, "temp_c": None}
    temp = get_gpu_temperature_c()
    info["temp_c"] = temp
    if temp is not None and temp >= max_temp_c:
        logger.warning(f"GPU temperature {temp:.1f}°C >= {max_temp_c:.1f}°C; cooling down...")
        for _ in range(6):
            time.sleep(5.0)
            temp = get_gpu_temperature_c()
            info["temp_c"] = temp
            if temp is None or temp < max_temp_c - 3.0:
                break

    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        free_gb = free_b / (1024 ** 3)
        total_gb = total_b / (1024 ** 3)
        used_gb = total_gb - free_gb
        info["free_gb"] = round(free_gb, 2)
        info["total_gb"] = round(total_gb, 2)
        info["used_gb"] = round(used_gb, 2)
        if free_gb < min_free_gb:
            _worker_cuda_cleanup()
            free_b, total_b = torch.cuda.mem_get_info()
            info["free_gb"] = round(free_b / (1024 ** 3), 2)
    return info


# ─── Safetensors FP8 Safe Loader & Block Swapper ─────────────────────────────

def _cast_tensor(t: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    """Casts Kijai zero-scale FP8 (float8_e4m3fn) or float tensors cleanly to target_dtype."""
    if t.dtype == target_dtype:
        return t
    return t.to(dtype=target_dtype)


def load_safetensors_filtered(
    path: Path,
    *,
    prefix_filter: Optional[str] = None,
    key_filter: Optional[Callable[[str], bool]] = None,
    cast_dtype: Optional[torch.dtype] = torch.bfloat16,
    keep_fp8: bool = False,
    pin_memory: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    Loads selected tensors inside a short-lived `safe_open` context manager, clones
    un-casted views so the underlying file mmap unmaps immediately on exit, and closes
    file handles immediately to prevent Windows pagefile exhaustion.
    """
    state: Dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for key in f.keys():
            if prefix_filter and not key.startswith(prefix_filter):
                continue
            if key_filter and not key_filter(key):
                continue
            t = f.get_tensor(key)
            if t.dtype == torch.float8_e4m3fn:
                if not keep_fp8 and cast_dtype is not None:
                    t = t.to(dtype=cast_dtype)
                else:
                    t = t.clone()
            elif cast_dtype is not None and t.is_floating_point():
                t = t.to(dtype=cast_dtype) if t.dtype != cast_dtype else t.clone()
            else:
                t = t.clone()
            if pin_memory and torch.cuda.is_available():
                try:
                    t = t.pin_memory()
                except Exception:
                    pass
            state[key] = t
    gc.collect()
    return state


def _reset_params_to_empty_cpu(module: nn.Module, dtype: torch.dtype) -> None:
    """Replaces module parameters (including meta tensors) with 0-element CPU Parameters (0 bytes)."""
    for submod in module.modules():
        for name, param in list(submod._parameters.items()):
            if param is not None:
                submod._parameters[name] = nn.Parameter(
                    torch.empty(0, dtype=dtype, device="cpu"),
                    requires_grad=False,
                )


class WanBlockSwapExecutor:
    """
    Manages layer-by-layer FP8->BF16 streaming and dynamic CUDA block-swapping across
    40 Wan DiT blocks using 2 small reusable pinned CPU host staging buffers (< 1 GB total)
    and an async `copy_stream` prefetching block `idx + 1` concurrently with block `idx` compute,
    keeping peak VRAM strictly < 13.5 GB on 16 GB RTX 5080.
    """

    def __init__(
        self,
        checkpoint_path: Path,
        device: torch.device,
        compute_dtype: torch.dtype = torch.bfloat16,
        max_vram_gb: float = MAX_VRAM_GB,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device
        self.compute_dtype = compute_dtype
        self.max_vram_gb = max_vram_gb
        self.use_cuda = device.type == "cuda"
        self.copy_stream = torch.cuda.Stream(device=device) if self.use_cuda else None
        self.cpu_block_buffers: List[Dict[str, torch.Tensor]] = []
        self.gpu_resident_indices: set[int] = set()
        self.resident_limit: int = 0

        # Double-buffered pinned CPU staging (< 1 GB total) + reusable GPU swap slots
        self._pinned_staging: List[Dict[str, torch.Tensor]] = [{}, {}]
        self._gpu_swap_slots: List[Optional["WanAttentionBlock"]] = [None, None]
        self._gpu_swap_slot_params: List[Dict[str, nn.Parameter]] = [{}, {}]
        self._gpu_transfer_scratch: Dict[str, torch.Tensor] = {}
        self._copy_done_events: List[Optional[torch.cuda.Event]] = [None, None]
        self._compute_done_events: List[Optional[torch.cuda.Event]] = [None, None]

    def determine_resident_budget(self, num_blocks: int = 40, approx_block_gb: Optional[float] = None) -> int:
        """
        Computes how many DiT blocks can remain GPU-resident from actual BF16 footprint
        in `self.cpu_block_buffers` (counting FP8 as 2 bytes/elem in BF16), reserving
        headroom for non-block weights, 2 double-buffered swap slots, batched CFG activations,
        and CUDA driver overhead.
        """
        if not self.use_cuda:
            return 0

        compute_elem_bytes = 2 if self.compute_dtype in (torch.bfloat16, torch.float16) else 4
        non_empty = [b for b in self.cpu_block_buffers if b]
        if non_empty:
            total_block_bytes = sum(
                sum(t.numel() * compute_elem_bytes for t in blk.values())
                for blk in non_empty
            )
            block_bytes = max(1, total_block_bytes // len(non_empty))
        else:
            block_bytes = int((approx_block_gb or 0.78) * (1024 ** 3))

        free_b, total_b = torch.cuda.mem_get_info()
        used_b = total_b - free_b
        cap_b = min(total_b, int(self.max_vram_gb * (1024 ** 3)))
        reserve_b = int(7.2 * (1024 ** 3))
        usable_b = min(max(0, cap_b - used_b), free_b)
        headroom_b = max(0, usable_b - reserve_b)
        n_res = int(headroom_b // block_bytes)

        # Cap resident blocks safely on 16 GB class GPUs so double-buffered swap + B=2 CFG never OOM
        default_cap = "6" if block_bytes >= int(0.70 * (1024 ** 3)) else "7"
        env_cap = max(0, int(os.getenv("AETHER_WAN_MAX_RESIDENT_BLOCKS", default_cap)))
        hw_cap = min(num_blocks, env_cap) if total_b <= int(17.5 * (1024 ** 3)) else num_blocks
        self.resident_limit = max(0, min(hw_cap, n_res))
        logger.info(
            f"BlockSwap budget: block_bf16={block_bytes / (1024 ** 3):.3f} GiB, "
            f"free={free_b / (1024 ** 3):.2f} GiB, headroom={headroom_b / (1024 ** 3):.2f} GiB -> "
            f"{self.resident_limit}/{num_blocks} resident blocks"
        )
        return self.resident_limit

    def preload_cpu_blocks_fp8(self, num_blocks: int = 40) -> None:
        """
        Loads all 40 DiT block weights from safetensors into compact unpinned FP8 CPU buffers
        (~0.35 GB/block = ~14 GB total, never pinning all 14 GB at once) and closes file handle immediately.
        """
        self.cpu_block_buffers = [{} for _ in range(num_blocks)]
        with safe_open(str(self.checkpoint_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                if not key.startswith("blocks."):
                    continue
                parts = key.split(".", 2)
                if len(parts) < 3 or not parts[1].isdigit():
                    continue
                b_idx = int(parts[1])
                if 0 <= b_idx < num_blocks:
                    t = f.get_tensor(key)
                    if t.dtype != torch.float8_e4m3fn and t.is_floating_point():
                        t = t.to(dtype=self.compute_dtype) if t.dtype != self.compute_dtype else t.clone()
                    else:
                        t = t.clone()
                    self.cpu_block_buffers[b_idx][parts[2]] = t
        gc.collect()

    def _ensure_staging_and_slots(self, model: "WanDiT3D", sample_idx: int) -> None:
        """
        Lazily allocates 2 small reusable pinned CPU staging buffers (~0.4 GB each, < 1 GB total),
        1 GPU FP8 transfer scratch dict, and 2 reusable GPU compute slots.
        """
        if not self.use_cuda:
            return
        weights = self.cpu_block_buffers[sample_idx]
        if not weights:
            return

        for slot in (0, 1):
            if not self._pinned_staging[slot]:
                buf: Dict[str, torch.Tensor] = {}
                for name, cpu_t in weights.items():
                    try:
                        buf[name] = torch.empty_like(cpu_t, device="cpu", pin_memory=True)
                    except Exception:
                        buf[name] = torch.empty_like(cpu_t, device="cpu")
                self._pinned_staging[slot] = buf

            if self._gpu_swap_slots[slot] is None:
                blk = WanAttentionBlock(
                    dim=model.dim,
                    ffn_dim=model.ffn_dim,
                    num_heads=model.num_heads,
                    has_img_attn=model.is_i2v,
                )
                blk.requires_grad_(False)
                blk.to(device=self.device, dtype=self.compute_dtype)
                self._gpu_swap_slots[slot] = blk
                self._gpu_swap_slot_params[slot] = dict(blk.named_parameters())

        if not self._gpu_transfer_scratch:
            self._gpu_transfer_scratch = {
                name: torch.empty(cpu_t.shape, dtype=cpu_t.dtype, device=self.device)
                for name, cpu_t in weights.items()
            }

    def _stage_and_prefetch_slot(self, slot: int, block_idx: int) -> None:
        """Copies block `block_idx` into pinned staging `slot` and launches async H2D + upcast on `copy_stream`."""
        weights = self.cpu_block_buffers[block_idx]
        if not weights or self.copy_stream is None:
            return

        prev_copy = self._copy_done_events[slot]
        if prev_copy is not None:
            prev_copy.synchronize()

        staged = self._pinned_staging[slot]
        for name, cpu_t in weights.items():
            if name in staged:
                staged[name].copy_(cpu_t)

        prev_compute = self._compute_done_events[slot]
        if prev_compute is not None:
            self.copy_stream.wait_event(prev_compute)

        slot_params = self._gpu_swap_slot_params[slot]
        with torch.cuda.stream(self.copy_stream):
            for name, pin_t in staged.items():
                if name in slot_params:
                    scratch = self._gpu_transfer_scratch[name]
                    scratch.copy_(pin_t, non_blocking=True)
                    slot_params[name].data.copy_(scratch)
            ev = torch.cuda.Event()
            ev.record(self.copy_stream)
            self._copy_done_events[slot] = ev

    def execute_non_resident_blocks(
        self,
        model: "WanDiT3D",
        x: torch.Tensor,
        non_resident_indices: List[int],
        t_proj: torch.Tensor,
        rope_freqs: torch.Tensor,
        ctx: torch.Tensor,
        img_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Streams non-resident blocks via 2-slot pinned staging + async `copy_stream` prefetch
        overlapping block `idx + 1` H2D transfer with block `idx` compute.
        """
        if not non_resident_indices:
            return x
        if not self.use_cuda or self.copy_stream is None:
            for idx in non_resident_indices:
                self.materialize_block_on_device(model.active_block, idx)
                x = model.active_block(x, t_proj, rope_freqs, ctx, img_context=img_context)
                self.release_block_from_device(model.active_block, idx)
            return x

        self._ensure_staging_and_slots(model, non_resident_indices[0])
        self._stage_and_prefetch_slot(0, non_resident_indices[0])

        cur_stream = torch.cuda.current_stream(self.device)
        for pos, idx in enumerate(non_resident_indices):
            cur_slot = pos % 2
            nxt_slot = (pos + 1) % 2
            if pos + 1 < len(non_resident_indices):
                self._stage_and_prefetch_slot(nxt_slot, non_resident_indices[pos + 1])

            copy_ev = self._copy_done_events[cur_slot]
            if copy_ev is not None:
                cur_stream.wait_event(copy_ev)

            blk = self._gpu_swap_slots[cur_slot]
            assert blk is not None
            x = blk(x, t_proj, rope_freqs, ctx, img_context=img_context)

            comp_ev = torch.cuda.Event()
            comp_ev.record(cur_stream)
            self._compute_done_events[cur_slot] = comp_ev

        return x

    def materialize_block_on_device(self, block: nn.Module, block_idx: int) -> None:
        """Streams block weights to GPU and upcasts FP8 -> BF16 on the compute device."""
        weights = self.cpu_block_buffers[block_idx]
        if not weights:
            return
        params = dict(block.named_parameters())
        if self.use_cuda and self.copy_stream is not None:
            prev_copy = self._copy_done_events[0]
            if prev_copy is not None:
                prev_copy.synchronize()

            if not self._pinned_staging[0]:
                buf: Dict[str, torch.Tensor] = {}
                for name, cpu_t in weights.items():
                    try:
                        buf[name] = torch.empty_like(cpu_t, device="cpu", pin_memory=True)
                    except Exception:
                        buf[name] = torch.empty_like(cpu_t, device="cpu")
                self._pinned_staging[0] = buf

            staged = self._pinned_staging[0]
            staged_names: Dict[str, torch.Tensor] = {}
            fallback_names: Dict[str, torch.Tensor] = {}
            for name, cpu_t in weights.items():
                if name in params:
                    pin_t = staged.get(name)
                    if pin_t is not None and pin_t.shape == cpu_t.shape and pin_t.dtype == cpu_t.dtype:
                        pin_t.copy_(cpu_t)
                        staged_names[name] = pin_t
                    else:
                        fallback_names[name] = cpu_t

            with torch.cuda.stream(self.copy_stream):
                for name, pin_t in staged_names.items():
                    gpu_t = pin_t.to(device=self.device, non_blocking=True)
                    if gpu_t.dtype != self.compute_dtype:
                        gpu_t = gpu_t.to(dtype=self.compute_dtype)
                    params[name].data = gpu_t
                for name, cpu_t in fallback_names.items():
                    gpu_t = cpu_t.to(device=self.device)
                    if gpu_t.dtype != self.compute_dtype:
                        gpu_t = gpu_t.to(dtype=self.compute_dtype)
                    params[name].data = gpu_t
                ev = torch.cuda.Event()
                ev.record(self.copy_stream)
                self._copy_done_events[0] = ev

            torch.cuda.current_stream(self.device).wait_stream(self.copy_stream)
            self.copy_stream.synchronize()
        else:
            for name, cpu_t in weights.items():
                if name in params:
                    gpu_t = cpu_t.to(device=self.device)
                    if gpu_t.dtype != self.compute_dtype:
                        gpu_t = gpu_t.to(dtype=self.compute_dtype)
                    params[name].data = gpu_t

    def release_block_from_device(self, block: nn.Module, block_idx: int) -> None:
        """Releases non-resident GPU block tensor storage immediately after block forward."""
        if block_idx in self.gpu_resident_indices:
            return
        for p in block.parameters():
            p.data = torch.empty(0, dtype=self.compute_dtype, device="cpu")

    def populate_resident_blocks(
        self,
        model: "WanDiT3D",
        num_blocks: int = 40,
        approx_block_gb: Optional[float] = None,
    ) -> int:
        """Keeps up to `determine_resident_budget()` DiT blocks GPU-resident while staying < 13.5 GB."""
        model.resident_blocks.clear()
        if not self.use_cuda or not self.cpu_block_buffers:
            self.gpu_resident_indices.clear()
            return 0
        budget = self.determine_resident_budget(num_blocks=num_blocks, approx_block_gb=approx_block_gb)
        n_res = min(budget, len(self.cpu_block_buffers))
        for b_idx in range(n_res):
            with torch.device("meta"):
                blk = WanAttentionBlock(
                    dim=model.dim,
                    ffn_dim=model.ffn_dim,
                    num_heads=model.num_heads,
                    has_img_attn=model.is_i2v,
                )
            blk.requires_grad_(False)
            _reset_params_to_empty_cpu(blk, self.compute_dtype)
            self.materialize_block_on_device(blk, b_idx)
            model.resident_blocks[str(b_idx)] = blk
            self.gpu_resident_indices.add(b_idx)
        return n_res

    def _release_swap_buffers(self) -> None:
        if self.use_cuda:
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        self._gpu_swap_slots = [None, None]
        self._gpu_swap_slot_params = [{}, {}]
        self._gpu_transfer_scratch.clear()
        self._pinned_staging = [{}, {}]
        self._copy_done_events = [None, None]
        self._compute_done_events = [None, None]

    def release_resident_blocks(self, model: "WanDiT3D") -> None:
        """Frees GPU-resident DiT blocks and swap buffers between stages while keeping CPU FP8 blocks intact."""
        model.resident_blocks.clear()
        self.gpu_resident_indices.clear()
        self._release_swap_buffers()
        _worker_cuda_cleanup()

    def unload_all(self) -> None:
        self._release_swap_buffers()
        self.cpu_block_buffers.clear()
        self.gpu_resident_indices.clear()
        _worker_cuda_cleanup()


# ─── Shared Building Blocks ──────────────────────────────────────────────────

class WanRMSNorm(nn.Module):
    """RMSNorm matching Wan / UMT5 weight schema (`weight: [D]`)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x_fp32.mul_(rms).mul_(self.weight.float()).to(x.dtype)


# ─── Sub-Stage 1: UMT5-XXL FP8 Text Encoder ──────────────────────────────────

def _t5_relative_position_bucket(
    relative_position: torch.Tensor,
    bidirectional: bool = True,
    num_buckets: int = 32,
    max_distance: int = 128,
) -> torch.Tensor:
    """Computes standard T5/UMT5 logarithmic relative position buckets."""
    relative_buckets = torch.zeros_like(relative_position, dtype=torch.long)
    if bidirectional:
        num_buckets //= 2
        relative_buckets = relative_buckets + (relative_position > 0).to(torch.long) * num_buckets
        relative_position = torch.abs(relative_position)
    else:
        relative_position = -torch.min(relative_position, torch.zeros_like(relative_position))

    max_exact = num_buckets // 2
    is_small = relative_position < max_exact
    relative_position_if_large = max_exact + (
        torch.log(relative_position.float() / max_exact)
        / math.log(max_distance / max_exact)
        * (num_buckets - max_exact)
    ).to(torch.long)
    relative_position_if_large = torch.min(
        relative_position_if_large,
        torch.full_like(relative_position_if_large, num_buckets - 1),
    )
    relative_buckets = relative_buckets + torch.where(is_small, relative_position, relative_position_if_large)
    return relative_buckets


class UMT5Block(nn.Module):
    """Single UMT5-XXL encoder transformer block with per-layer relative position bias."""

    def __init__(self, dim: int = 4096, ffn_dim: int = 10240, num_heads: int = 64, num_buckets: int = 32):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.norm1 = WanRMSNorm(dim, eps=1e-6)
        self.attn = nn.Module()
        self.attn.q = nn.Linear(dim, dim, bias=False)
        self.attn.k = nn.Linear(dim, dim, bias=False)
        self.attn.v = nn.Linear(dim, dim, bias=False)
        self.attn.o = nn.Linear(dim, dim, bias=False)

        self.pos_embedding = nn.Module()
        self.pos_embedding.embedding = nn.Embedding(num_buckets, num_heads)

        self.norm2 = WanRMSNorm(dim, eps=1e-6)
        self.ffn = nn.Module()
        self.ffn.gate = nn.ModuleList([nn.Linear(dim, ffn_dim, bias=False)])
        self.ffn.fc1 = nn.Linear(dim, ffn_dim, bias=False)
        self.ffn.fc2 = nn.Linear(ffn_dim, dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        buckets: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, seq_len, _ = x.shape
        h = self.norm1(x)
        q = self.attn.q(h).view(b, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.attn.k(h).view(b, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.attn.v(h).view(b, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # UMT5 does NOT scale Q/K by 1/sqrt(d)
        scores = torch.matmul(q, k.transpose(-2, -1))
        rel_bias = self.pos_embedding.embedding(buckets).permute(2, 0, 1).unsqueeze(0)  # [1, H, L, L]
        scores = scores + rel_bias.to(scores.dtype)
        if attn_mask is not None:
            scores = scores + attn_mask.to(scores.dtype)

        probs = F.softmax(scores.float(), dim=-1).to(v.dtype)
        attn_out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(b, seq_len, -1)
        x = x + self.attn.o(attn_out)

        h2 = self.norm2(x)
        gate_act = F.gelu(self.ffn.gate[0](h2), approximate="tanh")
        x = x + self.ffn.fc2(gate_act * self.ffn.fc1(h2))
        return x


class UMT5TokenizerAdapter:
    """
    Loads the cached UMT5 SentencePiece tokenizer from `WAN_TOKENIZER_DIR`.
    Falls back to UMT5 byte-token IDs (`7 + byte`) only when offline and `spiece.model`
    is not yet cached.
    """

    def __init__(self, tokenizer_dir: Path = Path(WAN_TOKENIZER_DIR), max_length: int = 512):
        self.tokenizer_dir = Path(tokenizer_dir)
        self.max_length = max_length
        self._sp = None
        self._hf_tok = None
        self._load()

    def _load(self) -> None:
        spiece_file = self.tokenizer_dir / "spiece.model"
        tok_json = self.tokenizer_dir / "tokenizer.json"

        if not spiece_file.exists() and not tok_json.exists():
            try:
                from wsl2_gpu.setup_wan_environment import ensure_umt5_tokenizer
                ensure_umt5_tokenizer(self.tokenizer_dir)
            except Exception as exc:
                logger.warning(f"UMT5 tokenizer not cached locally ({exc}); using byte-level fallback.")

        if spiece_file.exists() and spiece_file.stat().st_size > 1_000_000:
            try:
                import sentencepiece as spm  # type: ignore

                sp = spm.SentencePieceProcessor()
                sp.load(str(spiece_file))
                self._sp = sp
                return
            except Exception as exc:
                logger.warning(f"SentencePiece load failed: {exc}")

        if tok_json.exists() or spiece_file.exists():
            try:
                from transformers import AutoTokenizer  # type: ignore

                self._hf_tok = AutoTokenizer.from_pretrained(str(self.tokenizer_dir), local_files_only=True)
            except Exception as exc:
                logger.warning(f"Transformers UMT5 tokenizer load failed: {exc}")

    def encode(self, text: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns `(input_ids [1, L], attention_mask [1, L])` padded to `max_length`."""
        if self._hf_tok is not None:
            enc = self._hf_tok(
                text,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            return enc["input_ids"], enc["attention_mask"]

        if self._sp is not None:
            ids = self._sp.encode(text, out_type=int)[: self.max_length - 1]
            ids.append(1)  # </s>
        else:
            # Deterministic UTF-8 byte-fallback mapping matching UMT5 byte tokens
            raw_bytes = text.encode("utf-8")[: self.max_length - 1]
            ids = [7 + b for b in raw_bytes] + [1]

        valid_len = len(ids)
        pad_len = max(0, self.max_length - valid_len)
        input_ids = torch.tensor([ids + [0] * pad_len], dtype=torch.long)
        mask = torch.tensor([[1] * valid_len + [0] * pad_len], dtype=torch.long)
        return input_ids, mask


class UMT5EncoderFP8:
    """
    Sub-Stage 1: Streaming UMT5-XXL FP8 Text Encoder (`[1, L, 4096]`).
    Loads layer-by-layer inside short-lived `safe_open` handles to keep RAM & VRAM low,
    then unloads immediately after encoding positive + negative prompts.
    """

    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        tokenizer_dir: Optional[Path] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.checkpoint_path = Path(
            checkpoint_path or (Path(WAN_MODELS_DIR) / "text_encoders" / "umt5-xxl-enc-fp8_e4m3fn.safetensors")
        )
        self.tokenizer = UMT5TokenizerAdapter(Path(tokenizer_dir or WAN_TOKENIZER_DIR))
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype

    @torch.inference_mode()
    def encode_prompts(self, prompts: List[str], max_length: int = 512) -> List[torch.Tensor]:
        """
        Encodes a list of prompts sequentially through the 24 UMT5 blocks,
        returning `[1, L_valid_or_max, 4096]` tensors on CPU (to free VRAM immediately).
        """
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"UMT5 checkpoint missing: {self.checkpoint_path}")

        self.tokenizer.max_length = max_length
        tokenized = [self.tokenizer.encode(p) for p in prompts]

        hidden_states: List[torch.Tensor] = []
        masks: List[torch.Tensor] = []
        attn_masks: List[torch.Tensor] = []
        buckets = None
        block = None
        final_norm = None
        try:
            # 1. Embed tokens directly from safetensors slice (avoids keeping 2.1 GB table resident)
            with safe_open(str(self.checkpoint_path), framework="pt", device="cpu") as f:
                emb_slice = f.get_slice("token_embedding.weight")
                for input_ids, mask in tokenized:
                    seq_ids = input_ids[0].tolist()
                    rows = torch.stack([emb_slice[int(tid)].to(self.dtype) for tid in seq_ids], dim=0)
                    hidden_states.append(rows.unsqueeze(0).to(self.device))
                    masks.append(mask.to(self.device))

            # Precompute relative position buckets once for seq_len
            pos = torch.arange(max_length, device=self.device, dtype=torch.long)
            rel_pos = pos[None, :] - pos[:, None]
            buckets = _t5_relative_position_bucket(rel_pos, bidirectional=True, num_buckets=32, max_distance=128)

            attn_masks = [
                (1.0 - m[:, None, None, :].float()) * -1e4
                for m in masks
            ]

            # 2. Stream all 24 blocks sequentially from short-lived safe_open reads
            block = UMT5Block(dim=4096, ffn_dim=10240, num_heads=64, num_buckets=32).to(
                device=self.device, dtype=self.dtype
            )
            block.eval()

            for layer_idx in range(24):
                prefix = f"blocks.{layer_idx}."
                layer_sd = load_safetensors_filtered(
                    self.checkpoint_path,
                    prefix_filter=prefix,
                    cast_dtype=self.dtype,
                )
                stripped = {k[len(prefix) :]: v.to(self.device) for k, v in layer_sd.items()}
                block.load_state_dict(stripped, strict=True)
                del layer_sd, stripped

                for i in range(len(hidden_states)):
                    hidden_states[i] = block(hidden_states[i], buckets, attn_masks[i])

            del block
            block = None
            _worker_cuda_cleanup()

            # 3. Final RMSNorm
            norm_sd = load_safetensors_filtered(
                self.checkpoint_path,
                key_filter=lambda k: k == "norm.weight",
                cast_dtype=self.dtype,
            )
            final_norm = WanRMSNorm(4096, eps=1e-6).to(device=self.device, dtype=self.dtype)
            final_norm.load_state_dict({"weight": norm_sd["norm.weight"].to(self.device)})

            outputs: List[torch.Tensor] = []
            for i in range(len(hidden_states)):
                out = final_norm(hidden_states[i])
                out = out * masks[i].unsqueeze(-1).to(out.dtype)
                outputs.append(out.cpu())
            return outputs
        finally:
            del hidden_states, masks, attn_masks, buckets, block, final_norm
            _worker_cuda_cleanup()


# ─── Sub-Stage 2: CLIP-Vision H Encoder ──────────────────────────────────────

class CLIPVisionBlock(nn.Module):
    def __init__(self, dim: int = 1280, num_heads: int = 16, mlp_dim: int = 5120):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.layer_norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(dim, dim)
        self.self_attn.k_proj = nn.Linear(dim, dim)
        self.self_attn.v_proj = nn.Linear(dim, dim)
        self.self_attn.out_proj = nn.Linear(dim, dim)

        self.layer_norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(dim, mlp_dim)
        self.mlp.fc2 = nn.Linear(mlp_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        h = self.layer_norm1(x)
        q = self.self_attn.q_proj(h).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.self_attn.k_proj(h).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.self_attn.v_proj(h).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(b, n, c)
        x = x + self.self_attn.out_proj(attn)

        h2 = self.layer_norm2(x)
        x = x + self.mlp.fc2(F.gelu(self.mlp.fc1(h2)))
        return x


class CLIPVisionHEncoder:
    """
    Sub-Stage 2: ViT-H/14 CLIP-Vision encoder (`clip_vision_h.safetensors`, FP16)
    producing `[1, 257, 1280]` visual anchor embeddings for Wan 2.1 I2V.
    """

    CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
    CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float16,
    ):
        self.checkpoint_path = Path(
            checkpoint_path or (Path(WAN_MODELS_DIR) / "clip_vision" / "clip_vision_h.safetensors")
        )
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype if self.device.type == "cuda" else torch.float32

    def preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """Resizes/center-crops PIL RGB image to 224x224 and applies CLIP normalization."""
        rgb = image.convert("RGB")
        w, h = rgb.size
        scale = 224.0 / min(w, h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        rgb = rgb.resize((nw, nh), Image.Resampling.BICUBIC)
        left = (nw - 224) // 2
        top = (nh - 224) // 2
        rgb = rgb.crop((left, top, left + 224, top + 224))
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        mean = np.array(self.CLIP_MEAN, dtype=np.float32)
        std = np.array(self.CLIP_STD, dtype=np.float32)
        arr = (arr - mean) / std
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # [1, 3, 224, 224]
        return tensor.to(device=self.device, dtype=self.dtype)

    @torch.inference_mode()
    def encode_image(self, image: Image.Image) -> torch.Tensor:
        """Extracts `[1, 257, 1280]` visual conditioning embedding and unloads CLIP weights."""
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"CLIP Vision checkpoint missing: {self.checkpoint_path}")

        pixel_values = self.preprocess_image(image)
        sd = load_safetensors_filtered(self.checkpoint_path, cast_dtype=self.dtype)
        block = None
        pre_ln = None
        patch_w = class_emb = pos_emb = x = penultimate = None
        try:
            patch_w = sd["vision_model.embeddings.patch_embedding.weight"].to(self.device)
            class_emb = sd["vision_model.embeddings.class_embedding"].to(self.device)
            pos_emb = sd["vision_model.embeddings.position_embedding.weight"].to(self.device)

            x = F.conv2d(pixel_values, patch_w, stride=14, padding=0)  # [1, 1280, 16, 16]
            x = x.flatten(2).transpose(1, 2)  # [1, 256, 1280]
            cls_tok = class_emb.view(1, 1, -1).expand(x.shape[0], -1, -1)
            x = torch.cat([cls_tok, x], dim=1) + pos_emb.unsqueeze(0)

            pre_ln = nn.LayerNorm(1280, eps=1e-5).to(device=self.device, dtype=self.dtype)
            pre_ln.weight.data = sd["vision_model.pre_layrnorm.weight"].to(self.device)
            pre_ln.bias.data = sd["vision_model.pre_layrnorm.bias"].to(self.device)
            x = pre_ln(x)

            block = CLIPVisionBlock(dim=1280, num_heads=16, mlp_dim=5120).to(device=self.device, dtype=self.dtype)
            block.eval()

            penultimate = x
            for layer_idx in range(32):
                prefix = f"vision_model.encoder.layers.{layer_idx}."
                layer_sd = {k[len(prefix) :]: v.to(self.device) for k, v in sd.items() if k.startswith(prefix)}
                block.load_state_dict(layer_sd, strict=True)
                x = block(x)
                if layer_idx == 30:
                    penultimate = x

            return penultimate.to(torch.bfloat16).cpu()
        finally:
            del sd, block, pre_ln, patch_w, class_emb, pos_emb, pixel_values, x, penultimate
            _worker_cuda_cleanup()


# ─── Sub-Stage 3: Wan 2.1 Causal 3D VAE (Spatial + Temporal Tiled) ───────────

class VAERMSNorm(nn.Module):
    """Channel-wise RMSNorm (`gamma` shape `[C, 1, 1, 1]` or `[C, 1, 1]`)."""

    def __init__(self, dim: int, is_3d: bool = True):
        super().__init__()
        shape = (dim, 1, 1, 1) if is_3d else (dim, 1, 1)
        self.gamma = nn.Parameter(torch.ones(shape))
        self.scale = math.sqrt(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x.float(), dim=1).to(x.dtype) * self.scale * self.gamma


class CausalConv3d(nn.Conv3d):
    """Causal 3D convolution with asymmetric left-only temporal padding and optional feature cache."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Any,
        stride: Any = 1,
        padding: Any = 0,
    ):
        super().__init__(in_channels, out_channels, kernel_size, stride=stride, padding=0)
        if isinstance(kernel_size, int):
            kt, kh, kw = kernel_size, kernel_size, kernel_size
        else:
            kt, kh, kw = kernel_size
        if isinstance(padding, int):
            pt, ph, pw = padding, padding, padding
        else:
            pt, ph, pw = padding
        self._pad_hw = (pw, pw, ph, ph)
        self._pad_t = 2 * pt if pt > 0 else 0
        self._kernel_t = kt

    def forward(
        self,
        x: torch.Tensor,
        feat_cache: Optional[List[Any]] = None,
        cache_idx: Optional[List[int]] = None,
    ) -> torch.Tensor:
        pad_t = self._pad_t

        if pad_t > 0:
            if feat_cache is not None and cache_idx is not None:
                idx = cache_idx[0]
                cache_idx[0] += 1
                prev = feat_cache[idx]
                if prev is None or isinstance(prev, str):
                    left_pad = torch.zeros(
                        (x.shape[0], x.shape[1], pad_t, x.shape[3], x.shape[4]),
                        device=x.device,
                        dtype=x.dtype,
                    )
                    new_cache = x.detach()[:, :, -pad_t:, :, :]
                else:
                    left_pad = prev[:, :, -pad_t:, :, :]
                    if left_pad.shape[2] < pad_t:
                        need = pad_t - left_pad.shape[2]
                        zeros_need = torch.zeros(
                            (x.shape[0], x.shape[1], need, x.shape[3], x.shape[4]),
                            device=x.device,
                            dtype=x.dtype,
                        )
                        left_pad = torch.cat([zeros_need, left_pad], dim=2)
                    new_cache = torch.cat([prev, x.detach()], dim=2)[:, :, -pad_t:, :, :]
                feat_cache[idx] = new_cache
                x = torch.cat([left_pad, x], dim=2)
            else:
                left_pad = torch.zeros(
                    (x.shape[0], x.shape[1], pad_t, x.shape[3], x.shape[4]),
                    device=x.device,
                    dtype=x.dtype,
                )
                x = torch.cat([left_pad, x], dim=2)

        if any(p > 0 for p in self._pad_hw):
            x = F.pad(x, (self._pad_hw[0], self._pad_hw[1], self._pad_hw[2], self._pad_hw[3], 0, 0))
        return super().forward(x)


class VAEResidualBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.residual = nn.ModuleList(
            [
                VAERMSNorm(in_c, is_3d=True),
                nn.SiLU(),
                CausalConv3d(in_c, out_c, 3, padding=1),
                VAERMSNorm(out_c, is_3d=True),
                nn.SiLU(),
                nn.Identity(),
                CausalConv3d(out_c, out_c, 3, padding=1),
            ]
        )
        self.shortcut = CausalConv3d(in_c, out_c, 1) if in_c != out_c else None

    def forward(self, x: torch.Tensor, feat_cache=None, cache_idx=None) -> torch.Tensor:
        h = self.residual[0](x)
        h = self.residual[1](h)
        h = self.residual[2](h, feat_cache, cache_idx)
        h = self.residual[3](h)
        h = self.residual[4](h)
        h = self.residual[6](h, feat_cache, cache_idx)
        res = self.shortcut(x) if self.shortcut is not None else x
        return h + res


class VAEAttentionBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = VAERMSNorm(dim, is_3d=False)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        ident = x
        x2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x2d = self.norm(x2d)
        qkv = self.to_qkv(x2d).reshape(b * t, 3, c, h * w).permute(1, 0, 3, 2)
        q, k, v = qkv[0].unsqueeze(1), qkv[1].unsqueeze(1), qkv[2].unsqueeze(1)
        out = F.scaled_dot_product_attention(q, k, v).squeeze(1).transpose(1, 2).reshape(b * t, c, h, w)
        out = self.proj(out).reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
        return ident + out


class VAEResample(nn.Module):
    def __init__(self, in_c: int, out_c: int, mode: str):
        super().__init__()
        self.mode = mode
        if mode in ("upsample2d", "upsample3d"):
            self.resample = nn.ModuleList(
                [nn.Upsample(scale_factor=(2.0, 2.0), mode="nearest"), nn.Conv2d(in_c, out_c, 3, padding=1)]
            )
            if mode == "upsample3d":
                self.time_conv = CausalConv3d(in_c, in_c * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode in ("downsample2d", "downsample3d"):
            self.resample = nn.ModuleList(
                [nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(in_c, out_c, 3, stride=2, padding=0)]
            )
            if mode == "downsample3d":
                self.time_conv = CausalConv3d(in_c, in_c, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))

    def forward(self, x: torch.Tensor, feat_cache=None, cache_idx=None, is_first_chunk: bool = True) -> torch.Tensor:
        b, c, t, h, w = x.shape
        if self.mode == "upsample3d":
            if not is_first_chunk or t > 1:
                if is_first_chunk:
                    x_first = x[:, :, :1, :, :]
                    x_rest = self.time_conv(x[:, :, 1:, :, :], feat_cache, cache_idx)
                    b2, c2, t2, h2, w2 = x_rest.shape
                    x_rest = x_rest.view(b2, 2, c2 // 2, t2, h2, w2).permute(0, 2, 3, 1, 4, 5).reshape(b2, c2 // 2, t2 * 2, h2, w2)
                    x = torch.cat([x_first, x_rest], dim=2)
                else:
                    x = self.time_conv(x, feat_cache, cache_idx)
                    b2, c2, t2, h2, w2 = x.shape
                    x = x.view(b2, 2, c2 // 2, t2, h2, w2).permute(0, 2, 3, 1, 4, 5).reshape(b2, c2 // 2, t2 * 2, h2, w2)
            elif feat_cache is not None and cache_idx is not None:
                # Chunk 0 (t==1): mark 'Rep' sentinel so chunk 1 zero-pads cleanly and cache_idx stays aligned
                slot = cache_idx[0]
                cache_idx[0] += 1
                feat_cache[slot] = "Rep"

        t_cur = x.shape[2]
        x2d = x.permute(0, 2, 1, 3, 4).reshape(b * t_cur, c, h, w)
        x2d = self.resample[0](x2d)
        x2d = self.resample[1](x2d)
        _, c_out, h_out, w_out = x2d.shape
        x = x2d.reshape(b, t_cur, c_out, h_out, w_out).permute(0, 2, 1, 3, 4)

        if self.mode == "downsample3d":
            if not is_first_chunk:
                if feat_cache is not None and cache_idx is not None:
                    slot = cache_idx[0]
                    cache_idx[0] += 1
                    prev = feat_cache[slot]
                    feat_cache[slot] = x[:, :, -1:, :, :].detach()
                    if prev is None or isinstance(prev, str):
                        prev_frame = torch.zeros((b, c_out, 1, h_out, w_out), device=x.device, dtype=x.dtype)
                    else:
                        prev_frame = prev[:, :, -1:, :, :]
                    x_in = torch.cat([prev_frame, x], dim=2)
                else:
                    prev_frame = torch.zeros((b, c_out, 1, h_out, w_out), device=x.device, dtype=x.dtype)
                    x_in = torch.cat([prev_frame, x], dim=2)
                x = self.time_conv(x_in)
            elif t_cur > 1:
                x_first = x[:, :, :1, :, :]
                zero_prev = torch.zeros((b, c_out, 1, h_out, w_out), device=x.device, dtype=x.dtype)
                x_rest = self.time_conv(torch.cat([zero_prev, x[:, :, 1:, :, :]], dim=2))
                x = torch.cat([x_first, x_rest], dim=2)
            elif feat_cache is not None and cache_idx is not None:
                slot = cache_idx[0]
                cache_idx[0] += 1
                feat_cache[slot] = x[:, :, -1:, :, :].detach()

        return x


class _WanVAEEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = CausalConv3d(3, 96, 3, padding=1)
        self.downsamples = nn.ModuleList(
            [
                VAEResidualBlock(96, 96),
                VAEResidualBlock(96, 96),
                VAEResample(96, 96, "downsample2d"),
                VAEResidualBlock(96, 192),
                VAEResidualBlock(192, 192),
                VAEResample(192, 192, "downsample3d"),
                VAEResidualBlock(192, 384),
                VAEResidualBlock(384, 384),
                VAEResample(384, 384, "downsample3d"),
                VAEResidualBlock(384, 384),
                VAEResidualBlock(384, 384),
            ]
        )
        self.middle = nn.ModuleList(
            [VAEResidualBlock(384, 384), VAEAttentionBlock(384), VAEResidualBlock(384, 384)]
        )
        self.head = nn.ModuleList([VAERMSNorm(384, is_3d=True), nn.SiLU(), CausalConv3d(384, 32, 3, padding=1)])

    def forward(self, x: torch.Tensor, feat_cache=None, is_first_chunk: bool = True) -> torch.Tensor:
        cache_idx = [0]
        x = self.conv1(x, feat_cache, cache_idx)
        for m in self.downsamples:
            if isinstance(m, VAEResample):
                x = m(x, feat_cache, cache_idx, is_first_chunk=is_first_chunk)
            else:
                x = m(x, feat_cache, cache_idx)
        x = self.middle[0](x, feat_cache, cache_idx)
        x = self.middle[1](x)
        x = self.middle[2](x, feat_cache, cache_idx)
        x = self.head[0](x)
        x = self.head[1](x)
        x = self.head[2](x, feat_cache, cache_idx)
        return x


class _WanVAEDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = CausalConv3d(16, 384, 3, padding=1)
        self.middle = nn.ModuleList(
            [VAEResidualBlock(384, 384), VAEAttentionBlock(384), VAEResidualBlock(384, 384)]
        )
        self.upsamples = nn.ModuleList(
            [
                VAEResidualBlock(384, 384),
                VAEResidualBlock(384, 384),
                VAEResidualBlock(384, 384),
                VAEResample(384, 192, "upsample3d"),
                VAEResidualBlock(192, 384),
                VAEResidualBlock(384, 384),
                VAEResidualBlock(384, 384),
                VAEResample(384, 192, "upsample3d"),
                VAEResidualBlock(192, 192),
                VAEResidualBlock(192, 192),
                VAEResidualBlock(192, 192),
                VAEResample(192, 96, "upsample2d"),
                VAEResidualBlock(96, 96),
                VAEResidualBlock(96, 96),
                VAEResidualBlock(96, 96),
            ]
        )
        self.head = nn.ModuleList([VAERMSNorm(96, is_3d=True), nn.SiLU(), CausalConv3d(96, 3, 3, padding=1)])

    def forward(self, x: torch.Tensor, feat_cache=None, is_first_chunk: bool = True) -> torch.Tensor:
        cache_idx = [0]
        x = self.conv1(x, feat_cache, cache_idx)
        x = self.middle[0](x, feat_cache, cache_idx)
        x = self.middle[1](x)
        x = self.middle[2](x, feat_cache, cache_idx)
        for m in self.upsamples:
            if isinstance(m, VAEResample):
                x = m(x, feat_cache, cache_idx, is_first_chunk=is_first_chunk)
            else:
                x = m(x, feat_cache, cache_idx)
        x = self.head[0](x)
        x = self.head[1](x)
        x = self.head[2](x, feat_cache, cache_idx)
        return x


class WanCausal3DVAE(nn.Module):
    """
    Sub-Stage 3: Wan 2.1 Causal 3D VAE (`Wan2_1_VAE_bf16.safetensors`, `z_dim=16`).
    Implements spatial (`tile_x=272, tile_y=272`, cosine feather blend) + temporal causal
    tiled encoding and decoding so 81-97 frame latents decode with zero OOM & zero seams.
    """

    def __init__(self, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.dtype = dtype
        self.conv1 = CausalConv3d(32, 32, 1)
        self.conv2 = CausalConv3d(16, 16, 1)
        self.encoder = _WanVAEEncoder()
        self.decoder = _WanVAEDecoder()
        self.register_buffer("latents_mean", torch.tensor(WAN_VAE_MEAN).view(1, 16, 1, 1, 1), persistent=False)
        self.register_buffer("latents_std", torch.tensor(WAN_VAE_STD).view(1, 16, 1, 1, 1), persistent=False)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Optional[Path] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "WanCausal3DVAE":
        ckpt = Path(checkpoint_path or (Path(WAN_MODELS_DIR) / "vae" / "Wan2_1_VAE_bf16.safetensors"))
        if not ckpt.exists():
            raise FileNotFoundError(f"Wan VAE checkpoint missing: {ckpt}")
        vae = cls(dtype=dtype)
        sd = load_safetensors_filtered(ckpt, cast_dtype=dtype)
        vae.load_state_dict(sd, strict=True)
        target_dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        vae.to(device=target_dev, dtype=dtype)
        vae.eval()
        return vae

    def _make_cosine_weight_2d(
        self,
        h: int,
        w: int,
        overlap_h: int,
        overlap_w: int,
        device: torch.device,
        *,
        blend_top: bool = True,
        blend_bottom: bool = True,
        blend_left: bool = True,
        blend_right: bool = True,
    ) -> torch.Tensor:
        wy = torch.ones(h, device=device, dtype=torch.float32)
        wx = torch.ones(w, device=device, dtype=torch.float32)
        min_h = overlap_h * 2 if (blend_top and blend_bottom) else overlap_h
        min_w = overlap_w * 2 if (blend_left and blend_right) else overlap_w
        if overlap_h > 0 and h > min_h:
            ramp_h = 0.5 * (1.0 - torch.cos(torch.linspace(0, math.pi, overlap_h, device=device)))
            if blend_top:
                wy[:overlap_h] = ramp_h
            if blend_bottom:
                wy[-overlap_h:] = ramp_h.flip(0)
        if overlap_w > 0 and w > min_w:
            ramp_w = 0.5 * (1.0 - torch.cos(torch.linspace(0, math.pi, overlap_w, device=device)))
            if blend_left:
                wx[:overlap_w] = ramp_w
            if blend_right:
                wx[-overlap_w:] = ramp_w.flip(0)
        return (wy[:, None] * wx[None, :]).view(1, 1, 1, h, w)

    def _encode_temporal_chunked(self, video_tile: torch.Tensor) -> torch.Tensor:
        """Encodes a spatial video tile `[B, 3, T, h, w]` with causal temporal chunking (`1 + 4*k`)."""
        t = video_tile.shape[2]
        if t == 1:
            mu, _ = self.conv1(self.encoder(video_tile)).chunk(2, dim=1)
            return mu

        feat_cache: List[Any] = [None] * 32
        chunks: List[torch.Tensor] = []
        # Chunk 0: frame 0 -> 1 latent frame
        enc0 = self.encoder(video_tile[:, :, :1, :, :], feat_cache=feat_cache, is_first_chunk=True)
        mu0, _ = self.conv1(enc0).chunk(2, dim=1)
        chunks.append(mu0)
        # Subsequent chunks: 4 frames each -> 1 latent frame each
        for start in range(1, t, 4):
            end = min(t, start + 4)
            enc_k = self.encoder(video_tile[:, :, start:end, :, :], feat_cache=feat_cache, is_first_chunk=False)
            mu_k, _ = self.conv1(enc_k).chunk(2, dim=1)
            chunks.append(mu_k)
        return torch.cat(chunks, dim=2)

    @torch.inference_mode()
    def encode(self, video: torch.Tensor, tile_x: int = 272, tile_y: int = 272) -> torch.Tensor:
        """Encodes `[B, 3, T, H, W]` in `[-1, 1]` -> normalized latent `[B, 16, T_lat, H/8, W/8]`."""
        dev = next(self.parameters()).device
        b, _, t, h, w = video.shape
        t_lat = 1 + (t - 1) // 4
        h_lat, w_lat = h // 8, w // 8

        if h <= tile_y and w <= tile_x:
            mu = self._encode_temporal_chunked(video.to(device=dev, dtype=self.dtype))
        else:
            overlap_px = 64
            overlap_l = overlap_px // 8
            stride_x = max(64, tile_x - overlap_px)
            stride_y = max(64, tile_y - overlap_px)
            acc = torch.zeros((b, 16, t_lat, h_lat, w_lat), device=dev, dtype=torch.float32)
            w_acc = torch.zeros((1, 1, 1, h_lat, w_lat), device=dev, dtype=torch.float32)

            ys = list(range(0, max(1, h - tile_y + 1), stride_y))
            if ys[-1] + tile_y < h:
                ys.append(max(0, h - tile_y))
            xs = list(range(0, max(1, w - tile_x + 1), stride_x))
            if xs[-1] + tile_x < w:
                xs.append(max(0, w - tile_x))

            for y0 in ys:
                y1 = min(h, y0 + tile_y)
                for x0 in xs:
                    x1 = min(w, x0 + tile_x)
                    tile = video[:, :, :, y0:y1, x0:x1].to(device=dev, dtype=self.dtype)
                    mu_t = self._encode_temporal_chunked(tile)
                    ly0, ly1 = y0 // 8, y1 // 8
                    lx0, lx1 = x0 // 8, x1 // 8
                    tw = self._make_cosine_weight_2d(
                        ly1 - ly0,
                        lx1 - lx0,
                        overlap_l,
                        overlap_l,
                        dev,
                        blend_top=(y0 > 0),
                        blend_bottom=(y1 < h),
                        blend_left=(x0 > 0),
                        blend_right=(x1 < w),
                    )
                    acc[:, :, :, ly0:ly1, lx0:lx1] += mu_t.float() * tw
                    w_acc[:, :, :, ly0:ly1, lx0:lx1] += tw
            mu = (acc / w_acc.clamp_min(1e-6)).to(self.dtype)

        mean = self.latents_mean.to(device=dev, dtype=self.dtype)
        std = self.latents_std.to(device=dev, dtype=self.dtype)
        return (mu - mean) / std

    def _decode_temporal_chunked(self, z_tile: torch.Tensor) -> torch.Tensor:
        """Decodes a spatial latent tile `[B, 16, T_lat, h_l, w_l]` with causal temporal caching."""
        z_tile = self.conv2(z_tile)
        t_lat = z_tile.shape[2]
        feat_cache: List[Any] = [None] * 48
        chunks: List[torch.Tensor] = []
        for idx in range(t_lat):
            out = self.decoder(z_tile[:, :, idx : idx + 1, :, :], feat_cache=feat_cache, is_first_chunk=(idx == 0))
            chunks.append(out)
        return torch.cat(chunks, dim=2)

    @torch.inference_mode()
    def decode(self, latents: torch.Tensor, tile_x: int = 272, tile_y: int = 272) -> torch.Tensor:
        """
        Decodes normalized latents `[B, 16, T_lat, H_lat, W_lat]` into video `[B, 3, T, H, W]` in `[-1, 1]`
        using spatial + temporal tiling (`tile_x=272, tile_y=272`, overlapping cosine feather blend).
        """
        dev = next(self.parameters()).device
        mean = self.latents_mean.to(device=dev, dtype=self.dtype)
        std = self.latents_std.to(device=dev, dtype=self.dtype)
        z = latents.to(device=dev, dtype=self.dtype) * std + mean

        b, _, t_lat, h_lat, w_lat = z.shape
        t_px = 1 + 4 * (t_lat - 1)
        h_px, w_px = h_lat * 8, w_lat * 8
        tile_lx = max(8, tile_x // 8)
        tile_ly = max(8, tile_y // 8)

        if h_lat <= tile_ly and w_lat <= tile_lx:
            return self._decode_temporal_chunked(z).clamp(-1.0, 1.0)

        overlap_l = 8
        overlap_px = overlap_l * 8
        stride_lx = max(8, tile_lx - overlap_l)
        stride_ly = max(8, tile_ly - overlap_l)

        ys = list(range(0, max(1, h_lat - tile_ly + 1), stride_ly))
        if ys[-1] + tile_ly < h_lat:
            ys.append(max(0, h_lat - tile_ly))
        xs = list(range(0, max(1, w_lat - tile_lx + 1), stride_lx))
        if xs[-1] + tile_lx < w_lat:
            xs.append(max(0, w_lat - tile_lx))

        acc = torch.zeros((b, 3, t_px, h_px, w_px), device="cpu", dtype=torch.float32)
        w_acc = torch.zeros((1, 1, 1, h_px, w_px), device="cpu", dtype=torch.float32)

        for y0 in ys:
            y1 = min(h_lat, y0 + tile_ly)
            for x0 in xs:
                x1 = min(w_lat, x0 + tile_lx)
                dec_tile = self._decode_temporal_chunked(z[:, :, :, y0:y1, x0:x1]).float().cpu()
                py0, py1 = y0 * 8, y1 * 8
                px0, px1 = x0 * 8, x1 * 8
                tw = self._make_cosine_weight_2d(
                    py1 - py0,
                    px1 - px0,
                    overlap_px,
                    overlap_px,
                    torch.device("cpu"),
                    blend_top=(y0 > 0),
                    blend_bottom=(y1 < h_lat),
                    blend_left=(x0 > 0),
                    blend_right=(x1 < w_lat),
                )
                acc[:, :, :, py0:py1, px0:px1] += dec_tile * tw
                w_acc[:, :, :, py0:py1, px0:px1] += tw

        return (acc / w_acc.clamp_min(1e-6)).clamp(-1.0, 1.0).to(self.dtype)


# ─── Sub-Stage 4: Wan 2.1 3D DiT (16-ch T2V & 36-ch I2V) + UniPC Flow Solver ─

def _sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    half = dim // 2
    sinusoid = torch.outer(
        position.float(),
        torch.pow(10000.0, -torch.arange(half, device=position.device, dtype=torch.float32) / half),
    )
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)


def _rope_freqs_1d(max_len: int, dim: int, theta: float = 10000.0) -> torch.Tensor:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64)[: dim // 2] / dim))
    pos = torch.arange(max_len, dtype=torch.float64)
    angles = torch.outer(pos, freqs)
    return torch.polar(torch.ones_like(angles), angles)  # complex64/128 [max_len, dim//2]


def _build_rope_3d(t_p: int, h_p: int, w_p: int, head_dim: int = 128, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """Builds 3D RoPE complex multiplier `[1, t_p*h_p*w_p, 1, head_dim//2]` split (44, 42, 42)."""
    d_total = head_dim
    c_t = d_total - 2 * (d_total // 3)   # 44 for head_dim=128
    c_h = d_total // 3                   # 42
    c_w = d_total // 3                   # 42

    ft = _rope_freqs_1d(max(t_p, 64), c_t).to(device)[:t_p].view(t_p, 1, 1, -1).expand(t_p, h_p, w_p, -1)
    fh = _rope_freqs_1d(max(h_p, 128), c_h).to(device)[:h_p].view(1, h_p, 1, -1).expand(t_p, h_p, w_p, -1)
    fw = _rope_freqs_1d(max(w_p, 128), c_w).to(device)[:w_p].view(1, 1, w_p, -1).expand(t_p, h_p, w_p, -1)
    freqs = torch.cat([ft, fh, fw], dim=-1).reshape(1, t_p * h_p * w_p, 1, head_dim // 2)
    return freqs


def _apply_rope_3d(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Applies complex 3D RoPE to `x` of shape `[B, L, num_heads, head_dim]`."""
    dtype = x.dtype
    x_c = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    out = torch.view_as_real(x_c.mul_(freqs)).flatten(-2)
    return out.to(dtype)


class WanSelfAttention(nn.Module):
    def __init__(self, dim: int = 5120, num_heads: int = 40):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=1e-6)
        self.norm_k = WanRMSNorm(dim, eps=1e-6)

    def forward(self, x: torch.Tensor, rope_freqs: torch.Tensor) -> torch.Tensor:
        b, l, _ = x.shape
        q = self.norm_q(self.q(x)).view(b, l, self.num_heads, self.head_dim)
        k = self.norm_k(self.k(x)).view(b, l, self.num_heads, self.head_dim)
        v = self.v(x).view(b, l, self.num_heads, self.head_dim)

        q = _apply_rope_3d(q, rope_freqs).transpose(1, 2)
        k = _apply_rope_3d(k, rope_freqs).transpose(1, 2)
        v = v.transpose(1, 2)

        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(b, l, self.dim)
        return self.o(out)


class WanCrossAttention(nn.Module):
    def __init__(self, dim: int = 5120, num_heads: int = 40, has_img_attn: bool = False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.has_img_attn = has_img_attn

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=1e-6)
        self.norm_k = WanRMSNorm(dim, eps=1e-6)

        if has_img_attn:
            self.k_img = nn.Linear(dim, dim)
            self.v_img = nn.Linear(dim, dim)
            self.norm_k_img = WanRMSNorm(dim, eps=1e-6)

    def forward(self, x: torch.Tensor, context: torch.Tensor, img_context: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, l, _ = x.shape
        q = self.norm_q(self.q(x)).view(b, l, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.norm_k(self.k(context)).view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(context).view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)

        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(b, l, self.dim)
        if self.has_img_attn and img_context is not None:
            k_i = self.norm_k_img(self.k_img(img_context)).view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
            v_i = self.v_img(img_context).view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
            out_i = F.scaled_dot_product_attention(q, k_i, v_i).transpose(1, 2).contiguous().view(b, l, self.dim)
            out = out + out_i
        return self.o(out)


class WanAttentionBlock(nn.Module):
    def __init__(self, dim: int = 5120, ffn_dim: int = 13824, num_heads: int = 40, has_img_attn: bool = False):
        super().__init__()
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / math.sqrt(dim))
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.self_attn = WanSelfAttention(dim, num_heads)
        self.norm3 = nn.LayerNorm(dim, elementwise_affine=True, eps=1e-6)
        self.cross_attn = WanCrossAttention(dim, num_heads, has_img_attn=has_img_attn)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        t_proj: torch.Tensor,
        rope_freqs: torch.Tensor,
        context: torch.Tensor,
        img_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        e = (self.modulation + t_proj).chunk(6, dim=1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = e

        x_sa = self.norm1(x) * (1.0 + scale_msa) + shift_msa
        x = x + self.self_attn(x_sa, rope_freqs) * gate_msa

        x = x + self.cross_attn(self.norm3(x), context, img_context=img_context)

        x_ffn = self.norm2(x) * (1.0 + scale_mlp) + shift_mlp
        x = x + self.ffn(x_ffn) * gate_mlp
        return x


class WanImageProjection(nn.Module):
    """Matches `img_emb.proj.{0,1,3,4}` keys in `Wan2_1-I2V-14B-720P_fp8_e4m3fn.safetensors`."""

    def __init__(self, in_dim: int = 1280, out_dim: int = 5120):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class WanDiTHead(nn.Module):
    def __init__(self, dim: int = 5120, out_dim: int = 16, patch_size: Tuple[int, int, int] = (1, 2, 2)):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / math.sqrt(dim))

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        e = (self.modulation + t_emb.unsqueeze(1)).chunk(2, dim=1)
        shift, scale = e[0], e[1]
        return self.head(self.norm(x) * (1.0 + scale) + shift)


class WanDiT3D(nn.Module):
    """
    Wan 2.1 14B 3D DiT (both 16-ch T2V and 36-ch I2V) with block-swapping execution
    via `WanBlockSwapExecutor`.
    """

    def __init__(self, model_type: str = "t2v", dtype: torch.dtype = torch.bfloat16, empty_weights: bool = False):
        super().__init__()
        self.model_type = model_type.lower()
        self.is_i2v = self.model_type == "i2v"
        self.in_dim = 36 if self.is_i2v else 16
        self.dim = 5120
        self.ffn_dim = 13824
        self.num_heads = 40
        self.num_layers = 40
        self.out_dim = 16
        self.patch_size = (1, 2, 2)
        self.dtype = dtype

        if empty_weights:
            with torch.device("meta"):
                self._build_layers()
            self.resident_blocks = nn.ModuleDict()
            self.requires_grad_(False)
            _reset_params_to_empty_cpu(self, self.dtype)
        else:
            self._build_layers()
            self.resident_blocks = nn.ModuleDict()
            self.requires_grad_(False)
            self.to(dtype=self.dtype)

    def _build_layers(self) -> None:
        self.patch_embedding = nn.Conv3d(
            self.in_dim, self.dim, kernel_size=self.patch_size, stride=self.patch_size
        )
        self.text_embedding = nn.Sequential(
            nn.Linear(4096, self.dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.dim, self.dim),
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(256, self.dim),
            nn.SiLU(),
            nn.Linear(self.dim, self.dim),
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.dim, self.dim * 6),
        )
        if self.is_i2v:
            self.img_emb = WanImageProjection(1280, self.dim)
        self.head = WanDiTHead(self.dim, self.out_dim, self.patch_size)

        # Single reusable block template (or resident pool) populated by WanBlockSwapExecutor
        self.active_block = WanAttentionBlock(
            dim=self.dim, ffn_dim=self.ffn_dim, num_heads=self.num_heads, has_img_attn=self.is_i2v
        )

    @torch.no_grad()
    def load_non_block_weights(self, checkpoint_path: Path, device: torch.device) -> None:
        """Loads patch/text/time/img/head weights (casting FP8 -> BF16) onto `device`."""
        sd = load_safetensors_filtered(
            checkpoint_path,
            key_filter=lambda k: not k.startswith("blocks."),
            cast_dtype=self.dtype,
        )
        own = dict(self.named_parameters())
        for k, v in sd.items():
            if k in own:
                own[k].data = v.to(device=device, dtype=self.dtype)
        del sd, own
        gc.collect()

    @torch.inference_mode()
    def forward(
        self,
        x_latent: torch.Tensor,
        timestep: torch.Tensor,
        text_context: torch.Tensor,
        executor: WanBlockSwapExecutor,
        cond_i2v: Optional[torch.Tensor] = None,
        clip_fea: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dev = x_latent.device
        b_lat = x_latent.shape[0]
        if self.is_i2v and cond_i2v is not None:
            c_i2v = cond_i2v.to(device=dev, dtype=self.dtype)
            if c_i2v.shape[0] == 1 and b_lat > 1:
                c_i2v = c_i2v.expand(b_lat, -1, -1, -1, -1)
            x_in = torch.cat([x_latent, c_i2v], dim=1)
        else:
            x_in = x_latent

        # 3D patchify: [B, 5120, T_p, H_p, W_p] -> [B, L, 5120]
        x = self.patch_embedding(x_in.to(self.dtype))
        b, _, t_p, h_p, w_p = x.shape
        x = x.flatten(2).transpose(1, 2).contiguous()

        # Timestep & context embeddings
        t_in = timestep.to(dev)
        if t_in.shape[0] == 1 and b > 1:
            t_in = t_in.expand(b)
        t_sin = _sinusoidal_embedding_1d(256, t_in).to(self.dtype)
        e_time = self.time_embedding(t_sin)
        t_proj = self.time_projection(e_time).unflatten(1, (6, self.dim))

        ctx = self.text_embedding(text_context.to(device=dev, dtype=self.dtype))
        if self.is_i2v and clip_fea is not None:
            clip_in = clip_fea.to(device=dev, dtype=self.dtype)
            if clip_in.shape[0] == 1 and b > 1:
                clip_in = clip_in.expand(b, -1, -1)
            img_ctx = self.img_emb(clip_in)
        else:
            img_ctx = None

        rope_freqs = _build_rope_3d(t_p, h_p, w_p, head_dim=self.dim // self.num_heads, device=dev)

        # Execute resident blocks first, then stream non-resident blocks with double-buffered async prefetch
        non_resident_indices: List[int] = []
        for idx in range(self.num_layers):
            key = str(idx)
            if key in self.resident_blocks:
                blk = self.resident_blocks[key]
                x = blk(x, t_proj, rope_freqs, ctx, img_context=img_ctx)
            else:
                non_resident_indices.append(idx)

        if non_resident_indices:
            x = executor.execute_non_resident_blocks(
                self,
                x,
                non_resident_indices,
                t_proj,
                rope_freqs,
                ctx,
                img_context=img_ctx,
            )

        x = self.head(x, e_time)  # [B, L, 64]

        # Unpatchify [B, T_p*H_p*W_p, 1*2*2*16] -> [B, 16, T_p, H_p*2, W_p*2]
        pt, ph, pw = self.patch_size
        x = x.view(b, t_p, h_p, w_p, pt, ph, pw, self.out_dim)
        x = x.permute(0, 7, 1, 4, 2, 5, 3, 6).contiguous()
        x = x.view(b, self.out_dim, t_p * pt, h_p * ph, w_p * pw)
        return x


def _flow_match_sigmas(num_steps: int, shift: float = 5.0, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """Computes Wan 2.1 flow-matching sigma schedule from 1.0 down to 0.0."""
    u = torch.linspace(1.0, 0.0, num_steps + 1, device=device, dtype=torch.float32)[:-1]
    sigmas = shift * u / (1.0 + (shift - 1.0) * u)
    return torch.cat([sigmas, torch.zeros(1, device=device, dtype=torch.float32)])


def sample_wan_flow_unipc(
    model: WanDiT3D,
    executor: WanBlockSwapExecutor,
    shape: Tuple[int, int, int, int, int],
    pos_ctx: torch.Tensor,
    neg_ctx: torch.Tensor,
    *,
    seed: int = 42001,
    steps: int = 16,
    cfg: float = 5.0,
    shift: float = 3.0,
    cond_i2v: Optional[torch.Tensor] = None,
    clip_fea: Optional[torch.Tensor] = None,
    cfg_zero_last_frac: float = 0.15,
    step_callback: Optional[Callable[[int, int], None]] = None,
) -> torch.Tensor:
    """
    Custom Flow-Matching UniPC / 2nd-order Adams-Bashforth ODE solver (`steps >= 16`,
    `shift=3.0` for 480p / `5.0` for 720p) with batched `B=2` CFG (halving CPU->GPU block
    swaps per step when VRAM allows, falling back cleanly to `B=1` if tight).
    """
    dev = next(model.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    latents = torch.randn(shape, generator=gen, dtype=torch.float32).to(device=dev, dtype=model.dtype)
    sigmas = _flow_match_sigmas(steps, shift=shift, device=dev)

    prev_x0: Optional[torch.Tensor] = None
    prev_sigma: Optional[float] = None
    zero_tail_start = int(math.floor(steps * (1.0 - max(0.0, min(0.5, cfg_zero_last_frac)))))
    allow_batch_cfg = (
        dev.type == "cuda"
        and os.getenv("AETHER_WAN_BATCH_CFG", "1").strip().lower() not in ("0", "false", "no")
    )

    for i in range(steps):
        s_cur = float(sigmas[i].item())
        s_next = float(sigmas[i + 1].item())
        t_tensor = torch.tensor([s_cur * 1000.0], device=dev, dtype=torch.float32)

        use_cfg = cfg > 1.0 and (i < zero_tail_start or os.getenv("AETHER_WAN_CFG_ZERO_TAIL", "1") != "1")
        if use_cfg:
            ran_batched = False
            if allow_batch_cfg:
                free_b, _ = torch.cuda.mem_get_info()
                # Need ~3.5 GiB headroom for B=2 FFN/attention activations at 97f 480x832
                if free_b >= int(3.5 * (1024 ** 3)):
                    try:
                        lat_in = torch.cat([latents, latents], dim=0)
                        t_in = t_tensor.expand(2)
                        ctx_in = torch.cat([pos_ctx, neg_ctx], dim=0)
                        cond_in = cond_i2v.expand(2, -1, -1, -1, -1) if cond_i2v is not None else None
                        clip_in = clip_fea.expand(2, -1, -1) if clip_fea is not None else None
                        v_both = model(lat_in, t_in, ctx_in, executor, cond_i2v=cond_in, clip_fea=clip_in)
                        v_cond, v_uncond = v_both.chunk(2, dim=0)
                        del lat_in, ctx_in, cond_in, clip_in, v_both
                        ran_batched = True
                    except RuntimeError as exc:
                        if "out of memory" in str(exc).lower():
                            logger.warning("Batched CFG (B=2) hit VRAM limit; falling back cleanly to B=1 CFG.")
                            allow_batch_cfg = False
                            _worker_cuda_cleanup()
                        else:
                            raise
            if not ran_batched:
                v_cond = model(latents, t_tensor, pos_ctx, executor, cond_i2v=cond_i2v, clip_fea=clip_fea)
                v_uncond = model(latents, t_tensor, neg_ctx, executor, cond_i2v=cond_i2v, clip_fea=clip_fea)
            v_pred = v_uncond + cfg * (v_cond - v_uncond)
        else:
            v_pred = model(latents, t_tensor, pos_ctx, executor, cond_i2v=cond_i2v, clip_fea=clip_fea)

        # Rectified-flow data prediction: x0 = x_t - sigma * v_pred
        x0_cur = latents.float() - s_cur * v_pred.float()

        if prev_x0 is None or i == 0 or s_next == 0.0:
            # First-order Rectified-Flow Euler step: x_{t_next} = x_t + (s_next - s_cur) * v_pred
            x_next = latents.float() + (s_next - s_cur) * v_pred.float()
        else:
            # 2nd-order Rectified-Flow UniPC predictor-corrector scaled by (1 - s_next / s_cur)
            dt = s_cur - s_next
            h_prev = max(1e-5, (prev_sigma or s_cur) - s_cur)
            r_h = dt / h_prev
            x0_corr = x0_cur + (0.5 * r_h) * (x0_cur - prev_x0)
            s_ratio = s_next / max(1e-5, s_cur)
            x_next = s_ratio * latents.float() + (1.0 - s_ratio) * x0_corr

        prev_x0 = x0_cur
        prev_sigma = s_cur
        latents = x_next.to(model.dtype)

        if step_callback:
            try:
                step_callback(i + 1, steps)
            except Exception:
                pass

    return latents


# ─── Post-Processing: Trim + Upscale to 1080x1920 @ 30fps ────────────────────

def export_frames_to_1080p30_mp4(
    frames_rgb_uint8: np.ndarray,
    output_mp4_path: Path,
    native_fps: int = NATIVE_FPS,
    target_fps: int = TARGET_FPS,
    width: int = TARGET_OUT_RES[0],
    height: int = TARGET_OUT_RES[1],
    trim_tail_frames: int = 4,
    anchor_png_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Trims `trim_tail_frames` from native `4k+1` RGB frames, extracts the final clean anchor PNG,
    smoothly resamples temporally from `native_fps` to EXACT `round(post_trim_dur * target_fps)`
    frames at `target_fps` (zero dropped EOF frames, zero frozen duplicates), upscales to
    `1080x1920`, and records the actual probed MP4 duration.
    """
    import av  # type: ignore

    output_mp4_path = Path(output_mp4_path)
    output_mp4_path.parent.mkdir(parents=True, exist_ok=True)

    total_raw = int(frames_rgb_uint8.shape[0])
    keep_n = max(1, total_raw - max(0, int(trim_tail_frames)))
    clean_frames = frames_rgb_uint8[:keep_n]
    post_trim_dur = keep_n / float(native_fps)
    target_frames_30 = max(1, int(round(post_trim_dur * target_fps)))

    if anchor_png_path is not None:
        anchor_png_path = Path(anchor_png_path)
        anchor_png_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(clean_frames[-1]).resize((width, height), Image.Resampling.LANCZOS).save(str(anchor_png_path))

    # Exact linear-motion temporal resampling (16fps -> exact target_frames_30 @ 30fps)
    # + bicubic spatial upscale in PyTorch (CUDA if available)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with av.open(str(output_mp4_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=target_fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, target_fps)
        stream.options = {"crf": "16", "preset": "medium"}

        src_t = torch.from_numpy(clean_frames)  # [keep_n, H, W, 3] uint8 on CPU
        for j in range(target_frames_30):
            if keep_n == 1 or target_frames_30 == 1:
                u = 0.0
            else:
                u = j * (keep_n - 1) / float(target_frames_30 - 1)
            i0 = int(math.floor(u))
            i1 = min(keep_n - 1, i0 + 1)
            alpha = u - i0

            f0 = src_t[i0].to(device=dev, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
            if i1 != i0 and alpha > 1e-4:
                f1 = src_t[i1].to(device=dev, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
                blended = f0 * (1.0 - alpha) + f1 * alpha
            else:
                blended = f0

            if blended.shape[2] != height or blended.shape[3] != width:
                up = F.interpolate(blended, size=(height, width), mode="bicubic", align_corners=False)
            else:
                up = blended

            rgb_u8 = up[0].clamp(0.0, 255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
            vf = av.VideoFrame.from_ndarray(rgb_u8, format="rgb24")
            vf.pts = j
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)

    probed = probe_video(str(output_mp4_path))
    actual_frames = int((probed.get("video") or {}).get("nb_frames") or target_frames_30)
    actual_dur = float(probed.get("duration") or (actual_frames / float(target_fps)))

    return {
        "output_mp4": str(output_mp4_path),
        "raw_frames": total_raw,
        "post_trim_native_frames": keep_n,
        "output_frames_30fps": target_frames_30,
        "actual_frames_30fps": actual_frames,
        "post_trim_duration_sec": round(post_trim_dur, 4),
        "actual_duration_sec": round(actual_dur, 4),
        "anchor_png": str(anchor_png_path) if anchor_png_path else None,
    }


# ─── High-Level Wan 2.1 14B Engine Orchestrator ──────────────────────────────

@dataclass
class WanGenerationConfig:
    steps: int = 16
    cfg: float = 5.0
    shift: float = 3.0
    native_fps: int = NATIVE_FPS
    target_fps: int = TARGET_FPS
    trim_tail_frames: int = 4
    gen_width: int = DEFAULT_GEN_RES_480P[0]
    gen_height: int = DEFAULT_GEN_RES_480P[1]
    out_width: int = TARGET_OUT_RES[0]
    out_height: int = TARGET_OUT_RES[1]
    tile_x: int = 272
    tile_y: int = 272


class WanNarrativeEngine:
    """
    Coordinates sequential 4-sub-stage Wan 2.1 14B synthesis on 16 GB RTX 5080:
      1. Encode all shot prompts + negative prompt via UMT5-XXL FP8, then unload UMT5.
      2. Synthesize Shot 1 via `Wan2_1-T2V-14B_fp8_e4m3fn` -> VAE decode -> trim 4 tail frames -> anchor PNG.
      3. Synthesize Shots 2..K via `Wan2_1-I2V-14B-720P_fp8_e4m3fn` (CLIP-Vision H + VAE anchor latents)
         or T2V anthology cuts, strictly isolating VRAM & RAM between stages.
    """

    def __init__(self, models_dir: Optional[Path] = None, config: Optional[WanGenerationConfig] = None):
        configure_m_drive_isolation()
        self.models_dir = Path(models_dir or WAN_MODELS_DIR)
        if config is None:
            gw, gh = get_generation_resolution()
            default_shift = 5.0 if gw >= 720 else 3.0
            config = WanGenerationConfig(gen_width=gw, gen_height=gh, shift=default_shift)
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if (self.device.type == "cuda" or hasattr(torch, "bfloat16")) else torch.float32

    def verify_checkpoints(self) -> None:
        required = [
            self.models_dir / "text_encoders" / "umt5-xxl-enc-fp8_e4m3fn.safetensors",
            self.models_dir / "vae" / "Wan2_1_VAE_bf16.safetensors",
            self.models_dir / "diffusion_models" / "Wan2_1-T2V-14B_fp8_e4m3fn.safetensors",
            self.models_dir / "diffusion_models" / "Wan2_1-I2V-14B-720P_fp8_e4m3fn.safetensors",
            self.models_dir / "clip_vision" / "clip_vision_h.safetensors",
        ]
        missing = [str(p) for p in required if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Missing Wan 14B checkpoints on M:: {missing}")

    def _encode_all_prompts(self, prompts: List[str], negative_prompt: str) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """Sub-Stage 1: Encodes all prompts + negative prompt, then frees UMT5 completely."""
        check_gpu_budget(min_free_gb=2.0)
        enc = UMT5EncoderFP8(
            checkpoint_path=self.models_dir / "text_encoders" / "umt5-xxl-enc-fp8_e4m3fn.safetensors",
            device=self.device,
            dtype=self.dtype,
        )
        all_texts = list(prompts) + [negative_prompt]
        embeds = enc.encode_prompts(all_texts)
        del enc
        _worker_cuda_cleanup()
        return embeds[:-1], embeds[-1]

    def _build_i2v_condition(
        self,
        vae: WanCausal3DVAE,
        anchor_image: Image.Image,
        raw_frames: int,
        gen_w: int,
        gen_h: int,
    ) -> torch.Tensor:
        """Builds the 20-channel I2V VAE latent + temporal binary mask tensor `[1, 20, T_lat, H_lat, W_lat]`."""
        rgb = anchor_image.convert("RGB").resize((gen_w, gen_h), Image.Resampling.LANCZOS)
        arr = np.asarray(rgb, dtype=np.float32) / 127.5 - 1.0  # [-1, 1]
        img_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)  # [1, 3, 1, H, W]

        # Pad remaining raw_frames - 1 with zeros for causal VAE encoding
        zeros_tail = torch.zeros((1, 3, raw_frames - 1, gen_h, gen_w), dtype=img_t.dtype)
        vid_cond = torch.cat([img_t, zeros_tail], dim=2)
        y_lat = vae.encode(vid_cond, tile_x=self.config.tile_x, tile_y=self.config.tile_y).cpu()

        t_lat = y_lat.shape[2]
        h_lat, w_lat = y_lat.shape[3], y_lat.shape[4]
        msk = torch.zeros((1, raw_frames, h_lat, w_lat), dtype=torch.float32)
        msk[:, 0, :, :] = 1.0
        # Pack temporal mask by stride 4 (replicate frame 0 mask 3 times -> 4 * t_lat)
        msk = torch.cat([msk[:, :1, :, :].repeat(1, 3, 1, 1), msk], dim=1)
        msk = msk.view(1, t_lat, 4, h_lat, w_lat).permute(0, 2, 1, 3, 4)
        return torch.cat([msk.to(y_lat.dtype), y_lat], dim=1)  # [1, 20, T_lat, H_lat, W_lat]

    def _decode_latent_to_uint8(self, vae: WanCausal3DVAE, latent: torch.Tensor) -> np.ndarray:
        """Decodes `[1, 16, T_lat, H_lat, W_lat]` -> uint8 RGB `[T, H, W, 3]`."""
        video = vae.decode(latent, tile_x=self.config.tile_x, tile_y=self.config.tile_y)  # [1, 3, T, H, W]
        vid_np = ((video[0].float().cpu().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
        return vid_np.permute(1, 2, 3, 0).numpy()  # [T, H, W, 3]

    def _run_in_isolated_subprocess(
        self,
        shots: List[Dict[str, Any]],
        output_dir: Path,
        negative_prompt: str,
        initial_anchor_image: Optional[Path] = None,
        continuous_story: bool = True,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Executes Wan 2.1 14B synthesis in an isolated child process with
        `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128` (no `expandable_segments:True`,
        avoiding WSL2 `/dev/dxg` `Failed to create GPU mapping` errors) and guaranteeing
        100% OS-level VRAM reclamation on completion or failure.
        """
        import json
        import uuid

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        run_id = uuid.uuid4().hex[:8]
        req_file = Path(TMP_DIR) / f"wan_worker_req_{run_id}.json"
        res_file = Path(TMP_DIR) / f"wan_worker_res_{run_id}.json"
        req_file.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "models_dir": str(self.models_dir),
            "config": {
                "steps": self.config.steps,
                "cfg": self.config.cfg,
                "shift": self.config.shift,
                "native_fps": self.config.native_fps,
                "target_fps": self.config.target_fps,
                "trim_tail_frames": self.config.trim_tail_frames,
                "gen_width": self.config.gen_width,
                "gen_height": self.config.gen_height,
                "out_width": self.config.out_width,
                "out_height": self.config.out_height,
                "tile_x": self.config.tile_x,
                "tile_y": self.config.tile_y,
            },
            "shots": shots,
            "output_dir": str(output_dir),
            "negative_prompt": negative_prompt,
            "initial_anchor_image": str(initial_anchor_image) if initial_anchor_image else None,
            "continuous_story": bool(continuous_story),
            "result_path": str(res_file),
        }
        req_file.write_text(json.dumps(payload), encoding="utf-8")

        env = os.environ.copy()
        # Disable expandable_segments in worker so WSL2 WDDM never throws Failed to create GPU mapping
        env["PYTORCH_CUDA_ALLOC_CONF"] = os.getenv("AETHER_WAN_ALLOC_CONF", "max_split_size_mb:128")
        env["_AETHER_WAN_WORKER"] = "1"

        try:
            proc = subprocess.Popen(
                [sys.executable, "-m", "wsl2_gpu.wan_engine", "--worker-json", str(req_file)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                cwd=str(BASE_DIR),
                env=env,
            )
            tail_lines: List[str] = []
            assert proc.stdout is not None
            for line in proc.stdout:
                s_line = line.rstrip("\r\n")
                if s_line.startswith("__WAN_PROGRESS__ "):
                    try:
                        p = json.loads(s_line[len("__WAN_PROGRESS__ ") :])
                        if progress_callback:
                            progress_callback(int(p["shot"]), int(p["total"]), str(p["msg"]))
                    except Exception:
                        pass
                else:
                    logger.info(f"[WanWorker] {s_line}")
                    tail_lines.append(s_line)
                    if len(tail_lines) > 40:
                        tail_lines.pop(0)
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"Wan worker subprocess failed (exit={rc}):\n" + "\n".join(tail_lines[-15:]))
            if not res_file.exists():
                raise RuntimeError("Wan worker subprocess exited 0 without writing result JSON.")
            return json.loads(res_file.read_text(encoding="utf-8"))
        finally:
            for p in (req_file, res_file):
                if p.exists():
                    try:
                        p.unlink()
                    except Exception:
                        pass

    def generate_narrative_shots(
        self,
        shots: List[Dict[str, Any]],
        output_dir: Path,
        negative_prompt: str,
        initial_anchor_image: Optional[Path] = None,
        continuous_story: bool = True,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Generates all narrative shots end-to-end using native PyTorch Wan 2.1 14B weights.
        Shot 1 uses T2V-14B (or I2V-14B if a real user anchor image is explicitly supplied);
        Shots 2..K chain via I2V-14B (continuous_story=True) or T2V-14B (anthology).
        """
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA GPU is required for Wan 2.1 14B generation; CPU-only execution cannot run 14B DiT."
            )

        alloc_conf = os.getenv("PYTORCH_CUDA_ALLOC_CONF", "")
        subproc_mode = os.getenv("AETHER_WAN_SUBPROCESS", "auto").strip().lower()
        need_subproc = (
            os.getenv("_AETHER_WAN_WORKER") != "1"
            and subproc_mode != "0"
            and (subproc_mode == "1" or "expandable_segments" in alloc_conf or torch.cuda.is_initialized())
        )
        if need_subproc:
            logger.info("Spawning isolated Wan 2.1 GPU worker subprocess (expandable_segments disabled)...")
            return self._run_in_isolated_subprocess(
                shots=shots,
                output_dir=output_dir,
                negative_prompt=negative_prompt,
                initial_anchor_image=initial_anchor_image,
                continuous_story=continuous_story,
                progress_callback=progress_callback,
            )

        self.verify_checkpoints()
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        sleep_vllm_brain()
        _worker_cuda_cleanup()

        prompts = [str(s.get("prompt", "")) for s in shots]
        logger.info(f"Sub-Stage 1: Encoding {len(prompts)} prompts via UMT5-XXL FP8...")
        pos_embeds, neg_embed = self._encode_all_prompts(prompts, negative_prompt)

        gen_w, gen_h = self.config.gen_width, self.config.gen_height
        h_lat, w_lat = gen_h // 8, gen_w // 8
        steps = max(12, int(os.getenv("AETHER_WAN_STEPS", str(self.config.steps))))
        cfg = float(os.getenv("AETHER_WAN_CFG", str(self.config.cfg)))
        i2v_cfg = float(os.getenv("AETHER_WAN_I2V_CFG", "4.2"))
        default_shift = 5.0 if gen_w >= 720 else float(self.config.shift)
        shift = float(os.getenv("AETHER_WAN_SHIFT", str(default_shift)))
        t2v_cfg_zero_frac = float(os.getenv("AETHER_WAN_CFG_ZERO_TAIL_FRAC", "0.15"))

        results: List[Dict[str, Any]] = []
        latents_cache: List[Tuple[int, torch.Tensor, Dict[str, Any]]] = []

        # Decide which shots are T2V vs I2V
        use_initial_i2v = (
            initial_anchor_image is not None
            and Path(initial_anchor_image).exists()
            and os.getenv("AETHER_WAN_SHOT1_I2V", "0") == "1"
        )

        # Build ordered diffusion windows across all logical shots (supports multi-window shots for e.g. num_shots=4)
        window_tasks: List[Dict[str, Any]] = []
        for idx, shot in enumerate(shots):
            sub_windows = shot.get("sub_window_frames")
            if not sub_windows or not isinstance(sub_windows, (list, tuple)):
                sub_windows = [int(shot.get("raw_frames", 97))]
            trim_tail = int(shot.get("trim_tail_frames", self.config.trim_tail_frames))
            base_seed = int(shot.get("seed", 42001 + idx * 17))
            for w_idx, wf in enumerate(sub_windows):
                if continuous_story:
                    is_t2v = (idx == 0 and w_idx == 0 and not use_initial_i2v)
                else:
                    is_t2v = (w_idx == 0 and not use_initial_i2v)
                window_tasks.append(
                    {
                        "shot_idx": idx,
                        "win_idx": w_idx,
                        "num_windows": len(sub_windows),
                        "raw_frames": int(wf),
                        "trim_tail_frames": trim_tail,
                        "seed": base_seed + w_idx * 101,
                        "is_t2v": is_t2v,
                    }
                )

        window_clips_by_shot: Dict[int, List[Dict[str, Any]]] = {i: [] for i in range(len(shots))}
        current_anchor_pil: Optional[Image.Image] = (
            Image.open(initial_anchor_image).convert("RGB") if use_initial_i2v else None
        )

        # ── Phase A: Run all T2V windows (Shot 1 window 0, or window 0 of anthology shots) ──
        t2v_tasks = [t for t in window_tasks if t["is_t2v"]]
        t2v_latents: List[Tuple[Dict[str, Any], torch.Tensor]] = []
        if t2v_tasks:
            t2v_ckpt = self.models_dir / "diffusion_models" / "Wan2_1-T2V-14B_fp8_e4m3fn.safetensors"
            check_gpu_budget(min_free_gb=4.0)
            dit_t2v = WanDiT3D(model_type="t2v", dtype=self.dtype, empty_weights=True)
            executor_t2v = WanBlockSwapExecutor(t2v_ckpt, self.device, compute_dtype=self.dtype)
            try:
                dit_t2v.load_non_block_weights(t2v_ckpt, self.device)
                executor_t2v.preload_cpu_blocks_fp8(num_blocks=40)
                executor_t2v.populate_resident_blocks(dit_t2v, num_blocks=40)

                for task in t2v_tasks:
                    s_idx = task["shot_idx"]
                    raw_frames = task["raw_frames"]
                    t_lat = 1 + (raw_frames - 1) // 4
                    if progress_callback:
                        progress_callback(s_idx + 1, len(shots), f"wan_t2v_shot_{s_idx+1}")
                    logger.info(
                        f"Sub-Stage 4 (T2V): Shot {s_idx+1}/{len(shots)} w{task['win_idx']+1} "
                        f"({gen_w}x{gen_h}, {raw_frames}f, {steps} steps)"
                    )
                    lat = sample_wan_flow_unipc(
                        dit_t2v,
                        executor_t2v,
                        shape=(1, 16, t_lat, h_lat, w_lat),
                        pos_ctx=pos_embeds[s_idx],
                        neg_ctx=neg_embed,
                        seed=task["seed"],
                        steps=steps,
                        cfg=cfg,
                        shift=shift,
                        cfg_zero_last_frac=t2v_cfg_zero_frac,
                    )
                    t2v_latents.append((task, lat.cpu()))
                logger.info(
                    f"Phase A (T2V) peak VRAM: alloc={torch.cuda.max_memory_allocated() / (1024 ** 3):.2f} GiB, "
                    f"reserved={torch.cuda.max_memory_reserved() / (1024 ** 3):.2f} GiB"
                )
            finally:
                executor_t2v.release_resident_blocks(dit_t2v)
                executor_t2v.unload_all()
                del dit_t2v, executor_t2v
                _worker_cuda_cleanup()

        if t2v_latents:
            vae = WanCausal3DVAE.from_checkpoint(device=self.device, dtype=self.dtype)
            try:
                for task, lat in t2v_latents:
                    s_idx = task["shot_idx"]
                    w_idx = task["win_idx"]
                    frames_u8 = self._decode_latent_to_uint8(vae, lat)
                    out_mp4 = output_dir / f"scene_{s_idx+1:02d}_w{w_idx+1:02d}.mp4"
                    anchor_png = output_dir / f"scene_{s_idx+1:02d}_w{w_idx+1:02d}_anchor.png"
                    meta = export_frames_to_1080p30_mp4(
                        frames_u8,
                        out_mp4,
                        native_fps=self.config.native_fps,
                        target_fps=self.config.target_fps,
                        width=self.config.out_width,
                        height=self.config.out_height,
                        trim_tail_frames=task["trim_tail_frames"],
                        anchor_png_path=anchor_png,
                    )
                    window_clips_by_shot[s_idx].append(meta)
                    if s_idx == 0 and w_idx == 0:
                        current_anchor_pil = Image.open(anchor_png).convert("RGB")
            finally:
                del vae, t2v_latents
                _worker_cuda_cleanup()

        # ── Phase B: Sequential I2V-14B chaining (preload 16.21 GB I2V CPU blocks ONCE) ──
        i2v_tasks = [t for t in window_tasks if not t["is_t2v"]]
        if i2v_tasks:
            i2v_ckpt = self.models_dir / "diffusion_models" / "Wan2_1-I2V-14B-720P_fp8_e4m3fn.safetensors"
            dit_i2v = WanDiT3D(model_type="i2v", dtype=self.dtype, empty_weights=True)
            executor_i2v = WanBlockSwapExecutor(i2v_ckpt, self.device, compute_dtype=self.dtype)
            try:
                dit_i2v.load_non_block_weights(i2v_ckpt, torch.device("cpu"))
                executor_i2v.preload_cpu_blocks_fp8(num_blocks=40)

                for task in i2v_tasks:
                    s_idx = task["shot_idx"]
                    w_idx = task["win_idx"]
                    raw_frames = task["raw_frames"]
                    t_lat = 1 + (raw_frames - 1) // 4
                    if not continuous_story and w_idx == 0 and use_initial_i2v and initial_anchor_image is not None:
                        current_anchor_pil = Image.open(initial_anchor_image).convert("RGB")
                    if current_anchor_pil is None:
                        raise RuntimeError(f"Missing conditioning anchor image for I2V shot {s_idx + 1} w{w_idx + 1}")

                    if progress_callback:
                        progress_callback(s_idx + 1, len(shots), f"wan_i2v_shot_{s_idx+1}_w{w_idx+1}")

                    # 1. CLIP-Vision H encode anchor
                    clip_enc = CLIPVisionHEncoder(device=self.device)
                    try:
                        clip_fea = clip_enc.encode_image(current_anchor_pil)
                    finally:
                        del clip_enc
                        _worker_cuda_cleanup()

                    # 2. Causal 3D VAE encode anchor -> 20-ch condition
                    vae = WanCausal3DVAE.from_checkpoint(device=self.device, dtype=self.dtype)
                    try:
                        cond_i2v = self._build_i2v_condition(vae, current_anchor_pil, raw_frames, gen_w, gen_h)
                    finally:
                        del vae
                        _worker_cuda_cleanup()

                    # 3. I2V 14B DiT sampling (reuse cached CPU FP8 blocks + resident VRAM budget)
                    check_gpu_budget(min_free_gb=4.0)
                    dit_i2v.to(device=self.device, dtype=self.dtype)
                    executor_i2v.populate_resident_blocks(dit_i2v, num_blocks=40)

                    logger.info(
                        f"Sub-Stage 4 (I2V): Shot {s_idx+1}/{len(shots)} w{w_idx+1} "
                        f"({gen_w}x{gen_h}, {raw_frames}f, {steps} steps)"
                    )
                    try:
                        lat = sample_wan_flow_unipc(
                            dit_i2v,
                            executor_i2v,
                            shape=(1, 16, t_lat, h_lat, w_lat),
                            pos_ctx=pos_embeds[s_idx],
                            neg_ctx=neg_embed,
                            seed=task["seed"],
                            steps=steps,
                            cfg=i2v_cfg,
                            shift=shift,
                            cond_i2v=cond_i2v,
                            clip_fea=clip_fea,
                            cfg_zero_last_frac=0.0,
                        ).cpu()
                        logger.info(
                            f"Phase B (I2V Shot {s_idx+1}) peak VRAM: "
                            f"alloc={torch.cuda.max_memory_allocated() / (1024 ** 3):.2f} GiB, "
                            f"reserved={torch.cuda.max_memory_reserved() / (1024 ** 3):.2f} GiB"
                        )
                    finally:
                        executor_i2v.release_resident_blocks(dit_i2v)
                        dit_i2v.to(device="cpu")
                        del cond_i2v, clip_fea
                        _worker_cuda_cleanup()

                    # 4. Causal 3D VAE tiled decode -> trim 4 tail frames -> exact 30fps 1080p + next anchor
                    vae = WanCausal3DVAE.from_checkpoint(device=self.device, dtype=self.dtype)
                    try:
                        frames_u8 = self._decode_latent_to_uint8(vae, lat)
                    finally:
                        del vae, lat
                        _worker_cuda_cleanup()

                    out_mp4 = output_dir / f"scene_{s_idx+1:02d}_w{w_idx+1:02d}.mp4"
                    anchor_png = output_dir / f"scene_{s_idx+1:02d}_w{w_idx+1:02d}_anchor.png"
                    meta = export_frames_to_1080p30_mp4(
                        frames_u8,
                        out_mp4,
                        native_fps=self.config.native_fps,
                        target_fps=self.config.target_fps,
                        width=self.config.out_width,
                        height=self.config.out_height,
                        trim_tail_frames=task["trim_tail_frames"],
                        anchor_png_path=anchor_png,
                    )
                    window_clips_by_shot[s_idx].append(meta)
                    current_anchor_pil = Image.open(anchor_png).convert("RGB")
            finally:
                executor_i2v.release_resident_blocks(dit_i2v)
                executor_i2v.unload_all()
                del dit_i2v, executor_i2v
                _worker_cuda_cleanup()

        # Consolidate sub-windows into 1 clean MP4 per logical shot with probed actual duration
        for s_idx in range(len(shots)):
            win_metas = window_clips_by_shot[s_idx]
            final_shot_mp4 = output_dir / f"scene_{s_idx+1:02d}_clean.mp4"
            if len(win_metas) == 1:
                Path(win_metas[0]["output_mp4"]).replace(final_shot_mp4)
                meta = dict(win_metas[0])
                meta["output_mp4"] = str(final_shot_mp4)
            else:
                from wsl2_gpu.generative_spoke import concat_video_clips_pts_safe

                sub_paths = [Path(m["output_mp4"]) for m in win_metas]
                concat_video_clips_pts_safe(sub_paths, final_shot_mp4, fps=self.config.target_fps)
                for sp in sub_paths:
                    try:
                        sp.unlink()
                    except Exception:
                        pass
                probed = probe_video(str(final_shot_mp4))
                actual_frames = int((probed.get("video") or {}).get("nb_frames") or sum(m["actual_frames_30fps"] for m in win_metas))
                actual_dur = float(probed.get("duration") or (actual_frames / float(self.config.target_fps)))
                meta = {
                    "output_mp4": str(final_shot_mp4),
                    "raw_frames": sum(m["raw_frames"] for m in win_metas),
                    "post_trim_native_frames": sum(m["post_trim_native_frames"] for m in win_metas),
                    "output_frames_30fps": sum(m["output_frames_30fps"] for m in win_metas),
                    "actual_frames_30fps": actual_frames,
                    "post_trim_duration_sec": round(sum(m["post_trim_duration_sec"] for m in win_metas), 4),
                    "actual_duration_sec": round(actual_dur, 4),
                    "anchor_png": win_metas[-1].get("anchor_png"),
                }
            meta["shot_id"] = s_idx + 1
            results.append(meta)

        results.sort(key=lambda r: int(r["shot_id"]))
        return results


def _worker_main() -> None:
    import argparse
    import json

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Wan 2.1 14B Isolated GPU Worker")
    parser.add_argument("--worker-json", required=True, help="Path to worker request JSON")
    args = parser.parse_args()

    os.environ["_AETHER_WAN_WORKER"] = "1"
    req = json.loads(Path(args.worker_json).read_text(encoding="utf-8"))
    cfg = WanGenerationConfig(**req["config"])
    engine = WanNarrativeEngine(models_dir=Path(req["models_dir"]), config=cfg)

    def _emit_progress(shot_idx: int, total: int, msg: str) -> None:
        print(f"__WAN_PROGRESS__ {json.dumps({'shot': shot_idx, 'total': total, 'msg': msg})}", flush=True)

    metas = engine.generate_narrative_shots(
        shots=req["shots"],
        output_dir=Path(req["output_dir"]),
        negative_prompt=req["negative_prompt"],
        initial_anchor_image=Path(req["initial_anchor_image"]) if req.get("initial_anchor_image") else None,
        continuous_story=bool(req.get("continuous_story", True)),
        progress_callback=_emit_progress,
    )
    Path(req["result_path"]).write_text(json.dumps(metas), encoding="utf-8")


if __name__ == "__main__":
    _worker_main()
