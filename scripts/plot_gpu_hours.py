#!/usr/bin/env python3
"""Visualise expected training cost per configuration.

Three tables, one chart each, in a light and a dark theme:
  hours   -- GPU hours, backbone size x grid resolution (grouped bars)
  memory  -- peak GPU memory, same grid (grouped bars)
  scaling -- wall-clock hours + speed-up by GPU count (horizontal bars)

    python scripts/plot_gpu_hours.py                       # all three -> tables/
    python scripts/plot_gpu_hours.py --metric scaling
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

# Wall-clock scaling of the largest configuration across GPU counts:
# (label, GPU hours, measured speed-up vs 1 GPU).
SCALING = [
    ("1 GPU (H200, 1 Node)", 3700, 1.0),
    ("4 GPU (H200, 1 Node)", 930, 4.0),
    ("8 GPU (H200, 2 Nodes)", 455, 8.1),
    ("16 GPU (H200, 4 Nodes)", 233, 15.9),
    ("64 GPU (H200, 16 Nodes)", 59, 62.7),
]

METRICS = {
    "hours": {
        "kind": "grouped",
        "values": GPU_HOURS,
        "title": "Expected GPU hours per configuration",
        "subtitle": SUBTITLE,
        "ylabel": "GPU hours",
        "fmt": "{:,.0f}",
        "stem": "gpu_hours",
    },
    "memory": {
        "kind": "grouped",
        "values": GPU_MEMORY_GB,
        "title": "Peak GPU memory per configuration",
        "subtitle": SUBTITLE,
        "ylabel": "Peak GPU memory (GB)",
        "fmt": "{:,.1f}",
        "stem": "gpu_memory",
    },
    "scaling": {
        "kind": "scaling",
        "values": SCALING,
        "title": "Wall-clock hours by GPU count",
        "subtitle": "Speed-up measured against the single-GPU run",
        "ylabel": "Wall-clock hours",
        "fmt": "{:,.0f}",
        "stem": "gpu_scaling",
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


def _rounded_bar(ax, x, width, height, radius_pt=4.0, horizontal=False, **kwargs):
    """A bar with a rounded data-end, square where it meets the baseline.

    `x`/`width` span the category axis and `height` is the value, whichever way
    the bar points; `horizontal=True` swaps the two before drawing.
    """
    radius_px = radius_pt * ax.figure.dpi / 72.0
    inv = ax.transData.inverted()
    (x0, y0), (x1, y1) = inv.transform([(0.0, 0.0), (radius_px, radius_px)])
    rx, ry = abs(x1 - x0), abs(y1 - y0)
    if horizontal:
        rx, ry = ry, rx
    rx = min(rx, width / 2.0)
    ry = min(ry, height / 2.0)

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
    if horizontal:
        verts = [(v, u) for u, v in verts]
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


def _draw_scaling(ax, theme, metric):
    labels = [row[0] for row in metric["values"]]
    hours = [float(row[1]) for row in metric["values"]]
    speedup = [float(row[2]) for row in metric["values"]]
    n = len(labels)
    bar_h = 0.6

    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xlim(0, max(hours) * 1.36)

    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=theme["grid"], linewidth=1.0)
    ax.yaxis.grid(False)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(theme["grid"])
    ax.tick_params(colors=theme["text_secondary"], length=0, labelsize=10)

    # One series -- the title names it, so no legend.
    color = theme["series"][1]
    for i, (value, factor) in enumerate(zip(hours, speedup)):
        _rounded_bar(
            ax, i - bar_h / 2, bar_h, value,
            horizontal=True, facecolor=color, edgecolor="none", zorder=3,
        )
        # The speed-up is the headline; the hours the bar encodes sit under it.
        ax.text(
            value + max(hours) * 0.018, i - 0.09,
            f"{factor:.1f}×",
            ha="left", va="center", fontsize=15, fontweight="medium",
            color=theme["text_primary"], zorder=4,
        )
        ax.text(
            value + max(hours) * 0.018, i + 0.21,
            f"{metric['fmt'].format(value)} h",
            ha="left", va="center", fontsize=9,
            color=theme["text_muted"], zorder=4,
        )

    ax.set_yticks(range(n))
    ax.set_yticklabels(labels, fontsize=10.5, color=theme["text_primary"])
    ax.set_xlabel(
        metric["ylabel"], fontsize=10, color=theme["text_secondary"], labelpad=8
    )
    for label in ax.get_xticklabels():
        label.set_color(theme["text_muted"])


def make_figure(metric_name="hours", theme_name="light"):
    theme = THEMES[theme_name]
    metric = METRICS[metric_name]
    scaling = metric["kind"] == "scaling"
    fig = plt.figure(
        figsize=(9.5, 4.6) if scaling else (9.5, 5.6),
        dpi=200,
        facecolor=theme["surface"],
    )
    gs = fig.add_gridspec(
        1, 1,
        left=0.23 if scaling else 0.09,
        right=0.97,
        top=0.76 if scaling else 0.80,
        bottom=0.14 if scaling else 0.10,
    )

    fig.text(
        0.09, 0.935, metric["title"],
        ha="left", va="center", fontsize=15, color=theme["text_primary"],
    )
    fig.text(
        0.09, 0.875 if not scaling else 0.855, metric["subtitle"],
        ha="left", va="center", fontsize=10.5, color=theme["text_secondary"],
    )

    ax = fig.add_subplot(gs[0], facecolor=theme["surface"])
    if scaling:
        _draw_scaling(ax, theme, metric)
    else:
        _draw_bars(ax, theme, metric)

    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metric",
        default="all",
        choices=["hours", "memory", "scaling", "all"],
        help="which table to plot (default: all)",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("tables"))
    parser.add_argument("--format", default="png", choices=["png", "pdf", "svg"])
    parser.add_argument("--theme", default="both", choices=["light", "dark", "both"])
    parser.add_argument("--show", action="store_true", help="open an interactive window")
    args = parser.parse_args()

    metrics = list(METRICS) if args.metric == "all" else [args.metric]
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
