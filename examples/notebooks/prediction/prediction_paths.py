from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def notebook_dir() -> Path:
    return Path(__file__).resolve().parent


def data_dir() -> Path:
    return notebook_dir() / "data"


def figures_dir() -> Path:
    path = notebook_dir() / "figures"
    path.mkdir(parents=True, exist_ok=True)
    return path


def font_path() -> Optional[Path]:
    extra = os.environ.get("ARIAL_FONT_PATH")
    if extra:
        path = Path(extra).expanduser()
        if path.is_file():
            return path.resolve()
    bundled = project_root() / "examples" / "notebooks" / "design" / "fonts" / "arial.ttf"
    if bundled.is_file():
        return bundled.resolve()
    return None
