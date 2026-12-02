"""Filesystem layout. Override the root with ZOE_VOICE_HOME."""
from __future__ import annotations

import os
from pathlib import Path

HOME = Path(os.environ.get("ZOE_VOICE_HOME", Path(__file__).resolve().parent.parent))
MODELS = HOME / "models"
VOICES_DIR = HOME / "voices"      # user voice specs (*.json) + reference-voice folders
SAMPLES_DIR = HOME / "samples"    # vocal "soundfonts": samples/<voice>/{laugh,sigh,...}_NN.wav
CONSENT_DIR = HOME / "consent"
DEMOS_DIR = HOME / "demos"

KOKORO_MODEL = MODELS / "kokoro-v1.0.int8.onnx"
KOKORO_VOICES = MODELS / "voices-v1.0.bin"

# Folders of publicly scraped recordings of real people. Audio from here (or any
# byte-identical copy of it) can never be used as a cloning reference unless the
# speaker's own signed consent record explicitly allows it.
PROTECTED_DIRS = [Path.home() / "Downloads" / "Amanda_Askell_Audio"]


def resolve_contained_subdir(root: Path, raw, label: str = "directory") -> Path:
    """Resolve a relative subdirectory strictly inside `root` without escaping via traversal or symlinks."""
    if not isinstance(raw, (str, Path)):
        raise ValueError(f"Invalid {label}: {raw!r}")
    raw_str = str(raw).strip()
    if not raw_str or "\x00" in raw_str or "\\" in raw_str or raw_str.startswith("~"):
        raise ValueError(f"Invalid {label}: {raw!r}")
    rel = Path(raw_str)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Invalid {label}: {raw!r}")
    root_res = Path(root).resolve(strict=False)
    target = (root_res / rel).resolve(strict=False)
    if target == root_res or root_res not in target.parents:
        raise ValueError(f"Invalid {label}: {raw!r} escapes {root_res}")
    return target
