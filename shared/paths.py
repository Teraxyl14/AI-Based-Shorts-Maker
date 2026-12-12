"""
Project Aether — Unified M:-Isolated Path Resolution & Cache Governance.

Ensures all model weights, HuggingFace/Torch/XDG/pip caches, temporary files,
and generated outputs stay strictly inside `m:\\Projects\\ProjectAether` on the
Windows host or `/data` & `/app/models` bind mounts inside the Docker container,
preventing unexpected C: drive or Docker VM disk growth.
"""

import os
import sys
import tempfile
from typing import Dict

# Repository root (`m:\Projects\ProjectAether` on host, `/app` in container)
REPO_ROOT: str = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _ensure_container_py_deps_on_path() -> None:
    """Appends `/data/py_deps` to sys.path inside Linux containers when present."""
    if os.name != "nt":
        py_deps = "/data/py_deps"
        if os.path.isdir(py_deps) and py_deps not in sys.path:
            sys.path.append(py_deps)


_ensure_container_py_deps_on_path()


def get_repo_root() -> str:
    """Returns the absolute repository root directory."""
    return REPO_ROOT


def get_data_dir() -> str:
    """Resolves DATA_DIR strictly within M: repo or container /data bind mount."""
    env_dir = os.environ.get("AETHER_DATA_DIR")
    if env_dir:
        return os.path.abspath(env_dir)
    if os.name != "nt" and os.path.isdir("/data"):
        return "/data"
    return os.path.join(REPO_ROOT, "data")


def get_models_dir() -> str:
    """Resolves MODELS_DIR strictly within M: repo or container /app/models bind mount."""
    env_dir = os.environ.get("AETHER_MODELS_DIR")
    if env_dir:
        return os.path.abspath(env_dir)
    if os.name != "nt" and os.path.isdir("/app/models"):
        return "/app/models"
    return os.path.join(REPO_ROOT, "models")


def get_model_cache_dir() -> str:
    """Resolves MODEL_CACHE_DIR (HF/Torch/CT2/TTS caches) inside DATA_DIR."""
    env_dir = os.environ.get("AETHER_MODEL_CACHE_DIR")
    if env_dir:
        return os.path.abspath(env_dir)
    return os.path.join(get_data_dir(), "models")


DATA_DIR: str = get_data_dir()
MODELS_DIR: str = get_models_dir()
MODEL_CACHE_DIR: str = get_model_cache_dir()

INPUT_VIDEOS_DIR: str = os.path.join(DATA_DIR, "input_videos")
OUTPUT_SHORTS_DIR: str = os.path.join(DATA_DIR, "output_shorts")
NARRATIVE_RENDERS_DIR: str = os.path.join(DATA_DIR, "narrative_renders")
TMP_DIR: str = os.path.join(DATA_DIR, "_tmp")
STAGING_DIR: str = os.path.join(DATA_DIR, "_staging")
AUTH_DIR: str = os.path.join(DATA_DIR, "auth")

WAN_MODELS_DIR: str = os.path.join(MODELS_DIR, "wan14b")
WAN_TOKENIZER_DIR: str = os.path.join(WAN_MODELS_DIR, "tokenizer")
TTS_MODELS_DIR: str = os.path.join(MODEL_CACHE_DIR, "tts")

PUBLICATION_HISTORY_PATH: str = os.path.join(DATA_DIR, "publication_history.json")
EXTRACTION_LEDGER_PATH: str = os.path.join(DATA_DIR, "extracted_ranges.json")
GENERATIVE_STATUS_PATH: str = os.path.join(DATA_DIR, "generative_status.json")
PIPELINE_STATUS_PATH: str = os.path.join(DATA_DIR, "pipeline_status.json")
LEARNING_MEMORY_PATH: str = os.path.join(DATA_DIR, "learning_memory.json")
ANALYTICS_LEDGER_PATH: str = os.path.join(DATA_DIR, "analytics_ledger.json")
DAEMON_CONFIG_PATH: str = os.path.join(DATA_DIR, "daemon_config.json")
DAEMON_STATE_PATH: str = os.path.join(DATA_DIR, "daemon_state.json")
REVIEW_QUEUE_PATH: str = os.path.join(DATA_DIR, "review_queue.json")
STUDIO_CONFIG_PATH: str = os.path.join(DATA_DIR, "studio_config.json")


def _is_within_allowed_roots(path: str, allow_posix_tmp: bool = False) -> bool:
    """Checks whether `path` resides strictly inside REPO_ROOT (host) or container mounts."""
    if not path:
        return False
    norm = os.path.normcase(os.path.abspath(path))
    allowed = [REPO_ROOT]
    if os.name != "nt":
        allowed.extend(["/data", "/app/models", "/models", get_data_dir(), get_models_dir(), get_model_cache_dir()])
        if allow_posix_tmp:
            allowed.append("/tmp")
    for root in allowed:
        root_norm = os.path.normcase(os.path.abspath(root))
        try:
            if os.path.commonpath([norm, root_norm]) == root_norm:
                return True
        except ValueError:
            # Different drive letters (e.g., C: vs M:)
            continue
    return False


def ensure_aether_dirs() -> Dict[str, str]:
    """Creates required runtime directories inside DATA_DIR / MODELS_DIR without touching JSON ledgers."""
    data_dir = get_data_dir()
    model_cache_dir = get_model_cache_dir()
    tmp_dir = os.path.join(data_dir, "_tmp")
    dirs = {
        "data": data_dir,
        "models": get_models_dir(),
        "model_cache": model_cache_dir,
        "input_videos": os.path.join(data_dir, "input_videos"),
        "output_shorts": os.path.join(data_dir, "output_shorts"),
        "narrative_renders": os.path.join(data_dir, "narrative_renders"),
        "tmp": tmp_dir,
        "hf_home": os.path.join(model_cache_dir, "huggingface"),
        "torch_home": os.path.join(model_cache_dir, "torch"),
        "xdg_cache": os.path.join(model_cache_dir, "cache"),
        "pip_cache": os.path.join(tmp_dir, "pip"),
        "tts_models": os.path.join(model_cache_dir, "tts"),
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    return dirs


def configure_m_drive_isolation(force: bool = False) -> Dict[str, str]:
    """
    Pins HuggingFace, PyTorch, XDG, pip, Ultralytics, and OS temp directories strictly
    inside REPO_ROOT / DATA_DIR (M: drive on host, /data in container).

    Any pre-existing environment variable pointing outside allowed roots (such as
    Windows default TEMP/TMP on C:) is overridden to keep C: drive clean.
    """
    dirs = ensure_aether_dirs()
    desired: Dict[str, str] = {
        "HF_HOME": dirs["hf_home"],
        "HUGGINGFACE_HUB_CACHE": os.path.join(dirs["hf_home"], "hub"),
        "TORCH_HOME": dirs["torch_home"],
        "XDG_CACHE_HOME": dirs["xdg_cache"],
        "PIP_CACHE_DIR": dirs["pip_cache"],
        "TMPDIR": dirs["tmp"],
        "TEMP": dirs["tmp"],
        "TMP": dirs["tmp"],
        "ULTRALYTICS_CONFIG_DIR": os.path.join(dirs["xdg_cache"], "ultralytics"),
    }

    applied: Dict[str, str] = {}
    for key, target_val in desired.items():
        current = os.environ.get(key)
        allow_posix_tmp = os.name != "nt" and key in ("TMPDIR", "TEMP", "TMP")
        if force or not current or not _is_within_allowed_roots(current, allow_posix_tmp=allow_posix_tmp):
            os.environ[key] = target_val
            os.makedirs(target_val, exist_ok=True)
            applied[key] = target_val
        else:
            os.makedirs(current, exist_ok=True)
            applied[key] = current

    _ensure_container_py_deps_on_path()
    tempfile.tempdir = applied["TMPDIR"]
    return applied


# Enforce M: / container isolation immediately on module import so downstream
# libraries (huggingface_hub, torch, ultralytics, tempfile) never cache to C: or external paths.
configure_m_drive_isolation()
