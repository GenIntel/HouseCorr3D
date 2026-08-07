#!/usr/bin/env python3
"""Visualise expected GPU hours per training configuration.

Grouped bar chart (backbone size x grid resolution) plus a table view of the
same numbers.  Light and dark themes are both rendered.

    python scripts/plot_gpu_hours.py                     # -> tables/gpu_hours*.png
    python scripts/plot_gpu_hours.py --show
    python scripts/plot_gpu_hours.py --out-dir /tmp --format pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch

# --------------------------------------------------------------------------- #
# The table                                                                    #
# --------------------------------------------------------------------------- #

COL_LABELS = ["ViT-S", "ViT-B", "ViT-L", "ViT-G"]

# NOTE: the source table listed "Grid Res. 16^3" for all three rows, which is
# presumably a copy/paste slip -- edit these labels to the real resolutions.
ROW_LABELS = ["Grid Res. 16³", "Grid Res. 32³", "Grid Res. 64³"]

# rows = grid resolution, cols = backbone.  Values are GPU hours.
GPU_HOURS = np.array(
    [
        [380, 627, 1456, 3058],
        [418, 690, 1602, 3363],
        [459, 759, 1762, 3700],
    ],
    dtype=float,
)

TITLE = "Expected GPU hours per configuration"
SUBTITLE = "Backbone size x voxel grid resolution"

# --------------------------------------------------------------------------- #
# Theme                                                                        #
# --------------------------------------------------------------------------- #

# Grid resolution is an ordered dimension, so the series use one hue stepped
# light -> dark (validated as an ordinal ramp against both surfaces).
THEMES = {
    "light": {
        "surface": "#fcfcfb",
        "text_primary": "#0b0b0b",
        "text_secondary": "#52514e",
        "text_muted": "#77756f",
        "grid": "#e3e2de",
        "band": "#f2f1ee",
        "series": ["#86b6ef", "#3987e5", "#184f95"],
    },
    "dark": {
        "surface": "#1a1a19",
        "text_primary": "#ffffff",
        "text_secondary": "#c3c2b7",
        "text_muted": "#95948b",
        "grid": "#33332f",
        "band": "#232322",
        "series": ["#cde2fb", "#5598e7", "#184f95"],
    },
}


def _rounded_bar(ax, x, width, height, radius_pt=4.0, **kwargs):
    """A bar with rounded top corners, square where it meets the baseline."""
    radius_px = radius_pt * ax.figure.dpi / 72.0
    inv = ax.transData.inverted()
    (x0, y0), (x1, y1) = inv.transform([(0.0, 0.0), (radius_px, radius_px)])
    rx = min(abs(x1 - x0), width / 2.0)
    ry = min(abs(y1 - y0), height / 2.0)

    left, right, top = x, x + width, height
    verts = [
        (left, 0.0),
        (left, top - ry),
        (left, top),
        (left + rx, top),
        (right - rx, top),
        (right, top),
        (right, top - ry),
        (right, 0.0),
        (left, 0.0),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.LINETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.CLOSEPOLY,
    ]
    patch = PathPatch(MplPath(verts, codes), **kwargs)
    ax.add_patch(patch)
    return patch


def _draw_bars(ax, theme):
    n_rows, n_cols = GPU_HOURS.shape
    group_w = 0.78
    gap = 0.02  # surface gap between adjacent bars
    bar_w = (group_w - gap * (n_rows - 1)) / n_rows

    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(0, GPU_HOURS.max() * 1.14)

    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=theme["grid"], linewidth=1.0)
    ax.xaxis.grid(False)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(theme["grid"])
    ax.tick_params(colors=theme["text_secondary"], length=0, labelsize=10)

    for r in range(n_rows):
        offset = -group_w / 2 + r * (bar_w + gap)
        for c in range(n_cols):
            value = GPU_HOURS[r, c]
            _rounded_bar(
                ax,
                c + offset,
                bar_w,
                value,
                facecolor=theme["series"][r],
                edgecolor="none",
                zorder=3,
            )
            ax.text(
                c + offset + bar_w / 2,
                value + GPU_HOURS.max() * 0.018,
                f"{value:,.0f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=theme["text_secondary"],
                zorder=4,
            )

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(COL_LABELS, fontsize=11, color=theme["text_primary"])
    ax.set_ylabel("GPU hours", fontsize=10, color=theme["text_secondary"], labelpad=8)
    for label in ax.get_yticklabels():
        label.set_color(theme["text_muted"])

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=theme["series"][r], edgecolor="none")
        for r in range(n_rows)
    ]
    legend = ax.legend(
        handles,
        ROW_LABELS,
        loc="upper left",
        frameon=False,
        fontsize=10,
        handlelength=0.9,
        handleheight=0.9,
        labelcolor=theme["text_secondary"],
    )
    legend.set_zorder(5)


def _draw_table(ax, theme):
    n_rows, n_cols = GPU_HOURS.shape
    ax.set_xlim(0, n_cols + 1)
    ax.set_ylim(n_rows + 1, -0.2)
    ax.axis("off")

    col_x = [1.5 + c for c in range(n_cols)]

    ax.text(
        0.05, 0.35, "Configuration",
        ha="left", va="center", fontsize=9.5, color=theme["text_muted"],
    )
    for c, label in enumerate(COL_LABELS):
        ax.text(
            col_x[c], 0.35, label,
            ha="right", va="center", fontsize=9.5, color=theme["text_muted"],
        )
    ax.plot([0.02, n_cols + 0.55], [0.72, 0.72], color=theme["grid"], linewidth=1.0)

    for r in range(n_rows):
        y = 1.35 + r
        if r % 2 == 0:
            ax.add_patch(
                plt.Rectangle(
                    (0.02, y - 0.42), n_cols + 0.53, 0.84,
                    facecolor=theme["band"], edgecolor="none", zorder=0,
                )
            )
        ax.add_patch(
            plt.Rectangle(
                (0.06, y - 0.13), 0.16, 0.26,
                facecolor=theme["series"][r], edgecolor="none", zorder=2,
            )
        )
        ax.text(
            0.32, y, ROW_LABELS[r],
            ha="left", va="center", fontsize=9.5, color=theme["text_primary"], zorder=2,
        )
        for c in range(n_cols):
            ax.text(
                col_x[c], y, f"{GPU_HOURS[r, c]:,.0f}",
                ha="right", va="center", fontsize=9.5,
                color=theme["text_primary"], zorder=2,
            )


def make_figure(theme_name="light"):
    theme = THEMES[theme_name]
    fig = plt.figure(figsize=(9.5, 6.4), dpi=200, facecolor=theme["surface"])
    gs = fig.add_gridspec(
        2, 1, height_ratios=[3.1, 1.0], hspace=0.32,
        left=0.09, right=0.97, top=0.84, bottom=0.06,
    )

    fig.text(
        0.09, 0.945, TITLE,
        ha="left", va="center", fontsize=15, color=theme["text_primary"],
    )
    fig.text(
        0.09, 0.895, SUBTITLE,
        ha="left", va="center", fontsize=10.5, color=theme["text_secondary"],
    )

    ax_bars = fig.add_subplot(gs[0], facecolor=theme["surface"])
    _draw_bars(ax_bars, theme)

    ax_table = fig.add_subplot(gs[1], facecolor=theme["surface"])
    _draw_table(ax_table, theme)

    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("tables"))
    parser.add_argument("--format", default="png", choices=["png", "pdf", "svg"])
    parser.add_argument("--theme", default="both", choices=["light", "dark", "both"])
    parser.add_argument("--show", action="store_true", help="open an interactive window")
    args = parser.parse_args()

    themes = ["light", "dark"] if args.theme == "both" else [args.theme]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for name in themes:
        fig = make_figure(name)
        path = args.out_dir / f"gpu_hours_{name}.{args.format}"
        fig.savefig(path, facecolor=fig.get_facecolor())
        print(f"wrote {path}")
        if args.show and name == themes[0]:
            plt.show()
        plt.close(fig)


if __name__ == "__main__":
    main()
