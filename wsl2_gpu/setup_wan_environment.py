"""
wsl2_gpu/setup_wan_environment.py
Automated Verification and Lightweight Asset Setup for Wan 2.1 14B on M: Drive.

Uses `shared.paths` (`WAN_MODELS_DIR`, `WAN_TOKENIZER_DIR`, `TTS_MODELS_DIR`) and
`configure_m_drive_isolation()` so all weights, tokenizers, and caches stay
strictly inside `M:\\Projects\\ProjectAether`.
"""

import logging
import sys
from pathlib import Path
from typing import Dict, Any, List

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from shared.paths import (  # noqa: E402
    WAN_MODELS_DIR,
    WAN_TOKENIZER_DIR,
    TTS_MODELS_DIR,
    configure_m_drive_isolation,
)

logger = logging.getLogger("WanSetup")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

MODELS_DIR = Path(WAN_MODELS_DIR)
TOKENIZER_DIR = Path(WAN_TOKENIZER_DIR)

REPO_ID = "Kijai/WanVideo_comfy"
TOKENIZER_REPO_CANDIDATES = [
    ("Wan-AI/Wan2.1-T2V-14B", "google/umt5-xxl/"),
    ("google/umt5-xxl", ""),
    ("city96/umt5-xxl-encoder-gguf", ""),
]

# Core required weights for Wan 2.1 14B I2V & T2V
TARGET_FILES: List[Dict[str, str]] = [
    {
        "filename": "Wan2_1_VAE_bf16.safetensors",
        "description": "Wan Causal 3D VAE (Autoencoder)",
        "dest_subfolder": "vae",
    },
    {
        "filename": "umt5-xxl-enc-fp8_e4m3fn.safetensors",
        "description": "UMT5-XXL Multilingual Text Encoder (FP8 E4M3FN)",
        "dest_subfolder": "text_encoders",
    },
    {
        "filename": "Wan2_1-I2V-14B-720P_fp8_e4m3fn.safetensors",
        "description": "Wan 2.1 I2V 14B (720P Native DiT, FP8 E4M3FN)",
        "dest_subfolder": "diffusion_models",
    },
    {
        "filename": "Wan2_1-T2V-14B_fp8_e4m3fn.safetensors",
        "description": "Wan 2.1 T2V 14B (Text-to-Video DiT, FP8 E4M3FN)",
        "dest_subfolder": "diffusion_models",
    },
    {
        "filename": "clip_vision_h.safetensors",
        "description": "CLIP Vision ViT-H/14 Encoder (FP16)",
        "dest_subfolder": "clip_vision",
    },
]

TOKENIZER_FILES = [
    "spiece.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
]


def ensure_umt5_tokenizer(tokenizer_dir: Path = TOKENIZER_DIR) -> Path:
    """
    Ensures the ~17 MB UMT5 SentencePiece tokenizer (`spiece.model` + config)
    is cached locally under `models/wan14b/tokenizer/` on M:.
    """
    configure_m_drive_isolation()
    tokenizer_dir = Path(tokenizer_dir)
    tokenizer_dir.mkdir(parents=True, exist_ok=True)

    spiece_path = tokenizer_dir / "spiece.model"
    tok_cfg_path = tokenizer_dir / "tokenizer_config.json"
    if spiece_path.exists() and spiece_path.stat().st_size > 1_000_000 and tok_cfg_path.exists():
        logger.info(f"✅ UMT5 tokenizer already cached in {tokenizer_dir}")
        return tokenizer_dir

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required to fetch the 17 MB UMT5 tokenizer onto M:."
        ) from exc

    last_err: Exception | None = None
    for repo_id, prefix in TOKENIZER_REPO_CANDIDATES:
        try:
            logger.info(f"⬇️ Caching UMT5 tokenizer from {repo_id} -> {tokenizer_dir}")
            for fname in TOKENIZER_FILES:
                remote_name = f"{prefix}{fname}" if prefix else fname
                try:
                    downloaded = hf_hub_download(
                        repo_id=repo_id,
                        filename=remote_name,
                        local_dir=str(tokenizer_dir),
                    )
                    # Flatten subfolder if prefix was used
                    dl_path = Path(downloaded)
                    target_path = tokenizer_dir / fname
                    if dl_path.resolve() != target_path.resolve() and dl_path.exists():
                        import shutil
                        shutil.copy2(dl_path, target_path)
                except Exception as inner_exc:
                    if fname == "special_tokens_map.json":
                        continue
                    raise inner_exc

            # Remove any nested prefix directory created by hf_hub_download
            nested_dir = tokenizer_dir / "google"
            if nested_dir.exists():
                import shutil
                shutil.rmtree(nested_dir, ignore_errors=True)

            if spiece_path.exists() and spiece_path.stat().st_size > 1_000_000:
                if not tok_cfg_path.exists():
                    tok_cfg_path.write_text(
                        '{"tokenizer_class": "T5Tokenizer", "model_max_length": 512, "clean_up_tokenization_spaces": true}',
                        encoding="utf-8",
                    )
                logger.info(
                    f"✅ Cached UMT5 tokenizer ({spiece_path.stat().st_size / (1024*1024):.2f} MB) -> {tokenizer_dir}"
                )
                return tokenizer_dir
        except Exception as exc:
            last_err = exc
            logger.warning(f"Tokenizer fetch from {repo_id} failed: {exc}")

    raise RuntimeError(f"Failed to cache UMT5 tokenizer into {tokenizer_dir}: {last_err}")


def download_models(target_dir: Path = MODELS_DIR) -> None:
    """Downloads missing Wan 14B checkpoints & tokenizer onto M: with resume support."""
    configure_m_drive_isolation()
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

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
            sz_gb = local_dest.stat().st_size / (1024 ** 3)
            logger.info(f"✅ Checkpoint already present: {fname} ({sz_gb:.2f} GB) — skipping download.")
            continue

        logger.info(f"⬇️ Downloading {desc} ({fname})...")
        downloaded_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=fname,
            local_dir=str(target_dir / item["dest_subfolder"]),
        )
        logger.info(f"✅ Downloaded {fname} successfully to {downloaded_path}")

    ensure_umt5_tokenizer(target_dir / "tokenizer")


def verify_models_present(target_dir: Path = MODELS_DIR) -> Dict[str, Any]:
    """Scans WAN_MODELS_DIR and reports status of all required weights and tokenizer."""
    configure_m_drive_isolation()
    target_dir = Path(target_dir)
    status: Dict[str, Any] = {}

    for item in TARGET_FILES:
        f = target_dir / item["dest_subfolder"] / item["filename"]
        if f.exists():
            status[item["filename"]] = {
                "present": True,
                "size_gb": round(f.stat().st_size / (1024 ** 3), 2),
                "path": str(f),
            }
        else:
            status[item["filename"]] = {"present": False, "path": str(f)}

    spiece_file = target_dir / "tokenizer" / "spiece.model"
    tok_cfg = target_dir / "tokenizer" / "tokenizer_config.json"
    if spiece_file.exists() and spiece_file.stat().st_size > 1_000_000:
        status["umt5_tokenizer"] = {
            "present": True,
            "size_mb": round(spiece_file.stat().st_size / (1024 ** 2), 2),
            "has_config": tok_cfg.exists(),
            "path": str(spiece_file.parent),
        }
    else:
        status["umt5_tokenizer"] = {"present": False, "path": str(spiece_file.parent)}

    tts_dir = Path(TTS_MODELS_DIR)
    status["tts_models_dir"] = {
        "present": tts_dir.exists(),
        "files": [p.name for p in tts_dir.iterdir()] if tts_dir.exists() else [],
        "path": str(tts_dir),
    }
    return status


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Verify & setup Wan 2.1 14B assets on M:")
    parser.add_argument("--ensure-tokenizer", action="store_true", help="Download ~17MB UMT5 tokenizer if missing")
    parser.add_argument("--download-all", action="store_true", help="Download any missing Wan 14B weights + tokenizer")
    args = parser.parse_args()

    if args.download_all:
        download_models()
    elif args.ensure_tokenizer:
        ensure_umt5_tokenizer()

    res = verify_models_present()
    for name, info in res.items():
        if info.get("present"):
            size_str = f"{info['size_gb']} GB" if "size_gb" in info else (f"{info['size_mb']} MB" if "size_mb" in info else "ready")
            print(f"✅ {name}: {size_str} ({info.get('path', '')})")
        else:
            print(f"❌ {name}: Missing ({info.get('path', '')})")
