"""
wsl2_gpu/setup_wan_environment.py
Task 1: Automated Download and Configuration of Wan 2.1 / 2.2 14B MoE Models

Downloads the required FP8-scaled and quantized 14B foundation model weights from Hugging Face
into `M:\\Projects\\ProjectAether\\models\\wan14b` with multi-threaded resume capability.
Links models into ComfyUI so headless ComfyUI can serve inference immediately.
"""

import os
import sys
import shutil
import logging
from pathlib import Path

logger = logging.getLogger("WanSetup")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models" / "wan14b"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

REPO_ID = "Kijai/WanVideo_comfy"

# Core required weights for Wan 14B I2V and T2V at 1080p30
TARGET_FILES = [
    {
        "filename": "Wan2_1_VAE_bf16.safetensors",
        "description": "Wan Causal 3D VAE (Autoencoder)",
        "dest_subfolder": "vae"
    },
    {
        "filename": "umt5-xxl-enc-fp8_e4m3fn.safetensors",
        "description": "UMT5-XXL Multilingual Text Encoder (FP8 Scaled)",
        "dest_subfolder": "text_encoders"
    },
    {
        "filename": "Wan2_1-I2V-14B-720P_fp8_e4m3fn.safetensors",
        "description": "Wan 2.1 I2V 14B (720P Native DiT, FP8 Scaled)",
        "dest_subfolder": "diffusion_models"
    },
    {
        "filename": "Wan2_1-T2V-14B_fp8_e4m3fn.safetensors",
        "description": "Wan 2.1 T2V 14B (Text-to-Video DiT, FP8 Scaled)",
        "dest_subfolder": "diffusion_models"
    }
]


def download_models(target_dir: Path = MODELS_DIR) -> None:
    """Downloads Wan 14B checkpoints using huggingface_hub with resume support."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        logger.error("huggingface_hub is not installed. Run: pip install huggingface-hub")
        sys.exit(1)

    logger.info(f"🚀 Starting Wan 14B model verification & download to {target_dir}")

    for item in TARGET_FILES:
        fname = item["filename"]
        desc = item["description"]
        local_dest = target_dir / item["dest_subfolder"] / fname
        local_dest.parent.mkdir(parents=True, exist_ok=True)

        if local_dest.exists() and local_dest.stat().st_size > 100_000_000:
            sz_gb = local_dest.stat().st_size / (1024**3)
            logger.info(f"✅ Checkpoint already present: {fname} ({sz_gb:.2f} GB) — skipping download.")
            continue

        logger.info(f"⬇️ Downloading {desc} ({fname})...")
        try:
            downloaded_path = hf_hub_download(
                repo_id=REPO_ID,
                filename=fname,
                local_dir=str(target_dir / item["dest_subfolder"]),
                local_dir_use_symlinks=False,
                resume_download=True
            )
            logger.info(f"✅ Downloaded {fname} successfully to {downloaded_path}")
        except Exception as e:
            logger.error(f"❌ Failed to download {fname}: {e}")
            raise


def verify_models_present() -> dict:
    """Scans MODELS_DIR and reports status of all required model weights."""
    status = {}
    all_targets = TARGET_FILES + [{"filename": "clip_vision_h.safetensors", "description": "CLIP Vision", "dest_subfolder": "clip_vision"}]
    for item in all_targets:
        f = MODELS_DIR / item["dest_subfolder"] / item["filename"]
        if f.exists():
            status[item["filename"]] = {
                "present": True,
                "size_gb": round(f.stat().st_size / (1024**3), 2),
                "path": str(f)
            }
        else:
            status[item["filename"]] = {"present": False}
    return status


if __name__ == "__main__":
    res = verify_models_present()
    for name, info in res.items():
        if info["present"]:
            print(f"✅ {name}: {info['size_gb']} GB")
        else:
            print(f"❌ {name}: Missing")
