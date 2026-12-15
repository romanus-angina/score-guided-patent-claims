"""IEEE single-column figures. No titles; captions belong in LaTeX."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def apply_style(config: dict) -> tuple[float, float]:
    style = config["analysis"]
    width = float(style["figure_width_in"])
    height = float(style["figure_height_in"])
    size = float(style["font_pt"])
    plt.rcParams.update(
        {
            "font.size": size,
            "axes.labelsize": size,
            "xtick.labelsize": size,
            "ytick.labelsize": size,
            "legend.fontsize": size,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    return width, height


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.3)
    fig.savefig(path, format="pdf")
    plt.close(fig)
