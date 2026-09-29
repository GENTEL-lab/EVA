"""Portable defaults for training and evaluation paths."""

from __future__ import annotations

import os
from pathlib import Path


def repository_root() -> Path:
    return Path(__file__).resolve().parent.parent


def workspace_root() -> Path:
    """Root for large data, checkpoints, and run logs (override with EVA_WORKSPACE)."""
    raw = os.environ.get("EVA_WORKSPACE")
    if raw:
        return Path(raw).expanduser().resolve()
    return (repository_root() / "workspace").resolve()


def workspace_path(*parts: str) -> str:
    return str(workspace_root().joinpath(*parts))
