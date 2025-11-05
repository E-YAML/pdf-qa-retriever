"""Path utilities for ensuring project directories exist."""

from __future__ import annotations

from pathlib import Path


def ensure_directory(path: Path) -> Path:
    """Ensure that the given path exists as a directory."""

    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_file_parent(path: Path) -> Path:
    """Ensure that the parent directory of a file path exists."""

    path.parent.mkdir(parents=True, exist_ok=True)
    return path

