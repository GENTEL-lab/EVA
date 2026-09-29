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
    path = notebook_dir() / "pic"
    path.mkdir(parents=True, exist_ok=True)
    return path


def font_path() -> Optional[Path]:
    """Optional Arial path from ARIAL_FONT_PATH or a local fonts/arial.ttf (not shipped)."""
    extra = os.environ.get("ARIAL_FONT_PATH")
    if extra:
        path = Path(extra).expanduser()
        if path.is_file():
            return path.resolve()
    bundled = notebook_dir() / "fonts" / "arial.ttf"
    if bundled.is_file():
        return bundled.resolve()
    return None


def apply_plot_font() -> str:
    """Register Arial when available; otherwise use matplotlib's default sans-serif."""
    import matplotlib.pyplot as plt

    path = font_path()
    if path is not None:
        import matplotlib.font_manager as fm

        fm.fontManager.addfont(str(path))
        family = "Arial"
    else:
        family = "DejaVu Sans"
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [family, "DejaVu Sans", "sans-serif"]
    return family


def resolve_path(*parts: str | Path) -> Path:
    if len(parts) == 1:
        path = Path(parts[0])
    else:
        path = Path(*parts)
    if not path.is_absolute():
        path = notebook_dir() / path
    return path.resolve()
