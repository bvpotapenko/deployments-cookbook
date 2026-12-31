"""Checkpoint identity and image decoding shared by the server and native loader."""

import re
from pathlib import Path

from PIL import Image, ImageOps

COMMIT_HASH = re.compile(r"[0-9a-f]{40}")


def snapshot_identity(dir) -> tuple[str, str]:
    """(repo id, revision): a hub snapshot's path names both, and its directory
    is named by its commit. Both are empty for any other directory."""
    path = Path(dir).resolve()
    repo = path.parent.parent.name
    if path.parent.name == "snapshots" and repo.startswith("models--") and COMMIT_HASH.fullmatch(path.name):
        return repo.removeprefix("models--").replace("--", "/"), path.name
    return "", ""


def load_image(path):
    """The checkpoint's own decode: EXIF rotation, then RGB (its load_image and load_pil_images)."""
    with Image.open(path) as opened:
        return ImageOps.exif_transpose(opened).convert("RGB")
