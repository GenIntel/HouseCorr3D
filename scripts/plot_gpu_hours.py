#!/usr/bin/env python3
"""Visualise expected training cost per configuration.

Two metrics -- GPU hours and peak GPU memory -- each a grouped bar chart
(backbone size x grid resolution), rendered in a light and a dark theme.

    python scripts/plot_gpu_hours.py                       # both metrics -> tables/
    python scripts/plot_gpu_hours.py --metric memory
    python scripts/plot_gpu_hours.py --metric hours --show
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
# The tables                                                                   #
# --------------------------------------------------------------------------- #

COL_LABELS = ["ViT-S", "ViT-B", "ViT-L", "ViT-G"]

# NOTE: the source tables listed "Grid Res. 16^3" for all three rows, which is
# presumably a copy/paste slip -- edit these labels to the real resolutions.
ROW_LABELS = ["Grid Res. 16³", "Grid Res. 32³", "Grid Res. 64³"]

# rows = grid resolution, cols = backbone.
GPU_HOURS = np.array(
    [
        [380, 627, 1456, 3058],
        [418, 690, 1602, 3363],
        [459, 759, 1762, 3700],
    ],
    dtype=float,
)

GPU_MEMORY_GB = np.array(
    [
        [4.4, 8.5, 22.5, 90.4],
        [4.5, 8.7, 22.6, 90.7],
        [4.8, 9.0, 23.0, 92.4],
    ],
    dtype=float,
)

SUBTITLE = "Backbone size x voxel grid resolution"

METRICS = {
    "hours": {
        "values": GPU_HOURS,
        "title": "Expected GPU hours per configuration",
        "ylabel": "GPU hours",
        "fmt": "{:,.0f}",
        "stem": "gpu_hours",
    },
    "memory": {
        "values": GPU_MEMORY_GB,
        "title": "Peak GPU memory per configuration",
        "ylabel": "Peak GPU memory (GB)",
        "fmt": "{:,.1f}",
        "stem": "gpu_memory",
    },
}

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
        "series": ["#86b6ef", "#3987e5", "#184f95"],
    },
    "dark": {
        "surface": "#1a1a19",
        "text_primary": "#ffffff",
        "text_secondary": "#c3c2b7",
        "text_muted": "#95948b",
        "grid": "#33332f",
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


def _draw_bars(ax, theme, metric):
    values = metric["values"]
    n_rows, n_cols = values.shape
    group_w = 0.78
    gap = 0.02  # surface gap between adjacent bars
    bar_w = (group_w - gap * (n_rows - 1)) / n_rows

    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(0, values.max() * 1.14)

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
            value = values[r, c]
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
                value + values.max() * 0.018,
                metric["fmt"].format(value),
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=theme["text_secondary"],
                zorder=4,
            )

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(COL_LABELS, fontsize=11, color=theme["text_primary"])
    ax.set_ylabel(
        metric["ylabel"], fontsize=10, color=theme["text_secondary"], labelpad=8
    )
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


def make_figure(metric_name="hours", theme_name="light"):
    theme = THEMES[theme_name]
    metric = METRICS[metric_name]
    fig = plt.figure(figsize=(9.5, 5.6), dpi=200, facecolor=theme["surface"])
    gs = fig.add_gridspec(
        1, 1, left=0.09, right=0.97, top=0.80, bottom=0.10,
    )

    fig.text(
        0.09, 0.935, metric["title"],
        ha="left", va="center", fontsize=15, color=theme["text_primary"],
    )
    fig.text(
        0.09, 0.875, SUBTITLE,
        ha="left", va="center", fontsize=10.5, color=theme["text_secondary"],
    )

    ax_bars = fig.add_subplot(gs[0], facecolor=theme["surface"])
    _draw_bars(ax_bars, theme, metric)

    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metric",
        default="both",
        choices=["hours", "memory", "both"],
        help="which table to plot (default: both)",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("tables"))
    parser.add_argument("--format", default="png", choices=["png", "pdf", "svg"])
    parser.add_argument("--theme", default="both", choices=["light", "dark", "both"])
    parser.add_argument("--show", action="store_true", help="open an interactive window")
    args = parser.parse_args()

    metrics = ["hours", "memory"] if args.metric == "both" else [args.metric]
    themes = ["light", "dark"] if args.theme == "both" else [args.theme]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for metric in metrics:
        for theme in themes:
            fig = make_figure(metric, theme)
            path = args.out_dir / f"{METRICS[metric]['stem']}_{theme}.{args.format}"
            fig.savefig(path, facecolor=fig.get_facecolor())
            print(f"wrote {path}")
            if args.show and (metric, theme) == (metrics[0], themes[0]):
                plt.show()
            plt.close(fig)


if __name__ == "__main__":
    main()
