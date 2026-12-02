import os
from pathlib import Path
from uuid import uuid4

from lexisgraph.core.config import get_settings


def _safe_path(relative_path: str, root: Path | None) -> Path:
    if "\\" in relative_path or ":" in relative_path:
        raise ValueError("Unsafe path")
    parts = relative_path.split("/")
    if any(part in ["", ".", ".."] for part in parts):
        raise ValueError("Unsafe path")

    base = root if root is not None else Path(get_settings().storage_root)
    base = base.resolve()

    target = (base / relative_path).resolve()
    if not target.is_relative_to(base):
        raise ValueError("Path leaves the storage folder")
    return target


def save_file(relative_path: str, data: bytes, root: Path | None = None) -> str:
    target = _safe_path(relative_path, root)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{uuid4().hex}.tmp")
    try:
        temp.write_bytes(data)
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)
    return relative_path


def load_file(relative_path: str, root: Path | None = None) -> bytes:
    target = _safe_path(relative_path, root)
    return target.read_bytes()