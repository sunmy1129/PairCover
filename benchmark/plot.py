"""Render the internal evaluation record directly from the study export."""

import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

folder = Path(os.environ.get("PC_OUT", Path(__file__).parent / "results"))
table = (
    pd.read_csv(folder / "summary.csv")
    .query("group=='holdout' and n==20")
    .set_index(["method", "shifted"])
)
purple, jade, gray, ink = "#654399", "#007563", "#8B93A6", "#222538"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#A9AFBD",
        "text.color": ink,
        "ytick.color": ink,
        "xtick.color": ink,
    }
)
fig, axes = plt.subplots(
    1, 2, figsize=(7.15, 2.64), gridspec_kw={"width_ratios": [1.12, 1]}
)
fig.subplots_adjust(left=0.065, right=0.99, wspace=0.21, bottom=0.16, top=0.73)
for ax in axes:
    ax.tick_params(length=0, pad=4)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e3e4eb", lw=0.6)
    ax.set_xticks(range(3), ["Aligned", "150 genes", "300 genes"])
    ax.set_xlim(-0.52, 2.52)


def bars(ax, metric, items, w):
    for j, (key, color, pattern) in enumerate(items):
        vals = [table.loc[(key, s), metric] for s in (0, 150, 300)]
        xx = np.arange(3) + (j - (len(items) - 1) / 2) * w
        ax.bar(
            xx,
            vals,
            width=w * 0.91,
            edgecolor="white",
            linewidth=0.45,
            color=color,
            hatch=pattern,
        )
        if metric == "loss":
            for x, v in zip(xx, vals):
                ax.text(
                    x,
                    v + 0.35,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.1,
                    color=ink,
                )


items = [
    ("local", gray, ""),
    ("transfer", purple, ""),
    ("cap50", jade, "///"),
    ("ridge", "#373953", ".."),
]
bars(axes[0], "hits", items, 0.205)
bars(axes[1], "loss", items[1:3], 0.34)
for ax, lim, ticks, title in zip(
    axes,
    [62, 16.9],
    [[0, 15, 30, 45, 60], [0, 4, 8, 12, 16]],
    ["A   Hits per 100 nominations", "B   Mean shortfall vs local"],
):
    ax.set_ylim(0, lim)
    ax.set_yticks(ticks)
    ax.set_title(title, loc="left", fontsize=9.2, pad=9, fontweight="bold")
fig.legend(
    handles=[
        Patch(facecolor=c, edgecolor="white", hatch=h, label=t)
        for (_, c, h), t in zip(
            items,
            [
                "Local ranker",
                "Transfer without guards",
                "Guarded list",
                "Matched ridge",
            ],
        )
    ],
    ncol=4,
    loc="upper center",
    frameon=False,
    handlelength=1.6,
    columnspacing=2.1,
    bbox_to_anchor=(0.5, 1.01),
)
fig.savefig(folder / "risk.pdf", metadata={"CreationDate": None, "ModDate": None})
fig.savefig(folder / "risk.png", dpi=360)
