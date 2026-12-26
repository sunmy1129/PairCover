"""Two vector figures. Study order follows the pre-scoring manifest."""

from pathlib import Path
import os
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = Path(os.getenv("BUDGET_OUT", HERE / "results"))
INK = "#2C2040"
V = "#65418E"
J = "#007362"
G = "#5E586B"
LIGHT = "#E5E2EA"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "pdf.fonttype": 42,
        "text.color": INK,
        "axes.labelcolor": G,
        "xtick.color": G,
        "ytick.color": G,
        "axes.edgecolor": LIGHT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "axes.linewidth": 0.7,
    }
)


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUT / (name + ".png"), dpi=420)
    plt.close(fig)


def development():
    d = pd.read_csv(HERE / "results/development.csv")
    best = d.loc[d.utility.idxmax()]
    fixed = d.query("retain==1 and recruit==1 and radius==0").iloc[0]
    fig = plt.figure(figsize=(7.04, 3.18))
    a = fig.add_axes([0.085, 0.205, 0.312, 0.654])
    b = fig.add_axes([0.603, 0.205, 0.362, 0.654])
    fig.text(0.014, 0.925, "A   Weight selection", fontsize=9.7, weight="bold")
    fig.text(0.521, 0.925, "B   Development trade-off", fontsize=9.7, weight="bold")
    h = (
        d[d.radius == best.radius].pivot(
            index="retain", columns="recruit", values="utility"
        )
        - fixed.utility
    )
    im = a.imshow(
        h,
        origin="lower",
        cmap=LinearSegmentedColormap.from_list(
            "violet", ["#FAF9FD", "#DED4EA", "#A08AC0", "#563483"]
        ),
        aspect="auto",
        vmin=0,
        vmax=0.7,
    )
    a.scatter(
        [best.recruit * 8],
        [best.retain * 8],
        s=56,
        marker="D",
        facecolor=J,
        edgecolor="white",
        lw=1,
    )
    for ax in [a.xaxis, a.yaxis]:
        ax.set_ticks([0, 2, 4, 6, 8], ["0", "0.25", "0.5", "0.75", "1"])
    a.set_xlabel("Fixed weight for new pairs")
    a.set_ylabel("Fixed weight for retained pairs")
    cb = fig.colorbar(
        im, cax=fig.add_axes([0.41, 0.205, 0.012, 0.654]), ticks=[0, 0.2, 0.4, 0.6]
    )
    cb.ax.tick_params(labelsize=7)
    b.grid(color=LIGHT, lw=0.5)
    b.set_axisbelow(True)
    b.scatter(d.shortfall, d.hits, s=8, c="#BEB2D1", alpha=0.72, edgecolors="none")
    for label, row, off, col, mark in [
        ("Selected", best, (13, 0), J, "D"),
        (
            "No radius",
            d.query(
                "retain==@best.retain and recruit==@best.recruit and radius==0"
            ).iloc[0],
            (12, 6),
            V,
            "o",
        ),
        ("Fixed", fixed, (-36, -3), INK, "s"),
    ]:
        b.scatter(
            [row.shortfall],
            [row.hits],
            c=col,
            s=38,
            edgecolor="white",
            lw=0.8,
            zorder=4,
            marker=mark,
        )
        b.annotate(
            label,
            (row.shortfall, row.hits),
            xytext=off,
            textcoords="offset points",
            va="center",
            color=col,
            weight="bold",
            fontsize=7.4,
        )
    b.set_xlabel("Mean shortfall from ridge")
    b.set_ylabel("Hits per 100 nominations")
    b.set_ylim(79.49, 80.2)
    b.set_xlim(0.39, 0.61)
    b.set_yticks([79.5, 79.7, 79.9, 80.1])
    b.xaxis.set_major_locator(MaxNLocator(5))
    save(fig, "development")


def external():
    projects = pd.read_csv(HERE / "results/studies.csv").project
    e = pd.read_csv(OUT / "effects.csv").set_index("project").loc[projects].copy()
    e["quota"] = (
        pd.read_csv(OUT / "performance.csv")
        .query("budget=='natural' and model=='proposed'")
        .set_index("project")
        .quota
    )
    e.loc["Study mean"] = e.mean()
    fig = plt.figure(figsize=(7.04, 3.78))
    y = np.arange(len(e))
    last = y[-1]
    for i, (k, label, pos, w, col, mark) in enumerate(
        [
            ("quota", "A   Replacements", 0.181, 0.186, G, "s"),
            ("hits", "B   Additional hits", 0.422, 0.25, V, "o"),
            ("shortfall", "C   Shortfall avoided", 0.729, 0.249, J, "D"),
        ]
    ):
        a = fig.add_axes([pos, 0.126, w, 0.757])
        a.set_ylim(last + 0.62, -0.68)
        a.set_yticks(y, e.index if i == 0 else [""] * len(e))
        a.tick_params(axis="y", length=0, pad=5, labelsize=7.7)
        if i == 0:
            a.get_yticklabels()[-1].set_weight("bold")
        a.set_title(label, loc="left", fontsize=8.9, weight="bold", color=col, pad=9)
        a.axhspan(last - 0.5, last + 0.52, color="#F0EDF6", zorder=0)
        for j in range(1, last, 2):
            a.axhspan(j - 0.5, j + 0.5, color="#F9F8FB", zorder=0)
        a.axvline(0, color="#867F91", lw=0.8, zorder=2)
        vals = e[k].to_numpy()
        a.hlines(y, 0, vals, color=col, alpha=0.6, lw=1.1, zorder=3)
        a.scatter(
            vals[:-1],
            y[:-1],
            c=col,
            s=17,
            marker=mark,
            edgecolors="white",
            linewidths=0.4,
            zorder=4,
        )
        a.scatter(
            vals[-1],
            last,
            c=INK,
            s=27,
            marker=mark,
            edgecolors="white",
            linewidths=0.45,
            zorder=4,
        )
        span = np.ptp(np.r_[0, vals])
        a.set_xlim(min(0, vals.min()) - 0.07 * span, max(0, vals.max()) + 0.07 * span)
        for spine in a.spines.values():
            spine.set_visible(False)
        a.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        a.grid(axis="x", color=LIGHT, lw=0.6)
        a.tick_params(axis="x", labelsize=7.5)
        a.set_xlabel(
            ["Mean count", "Proposed − fixed", "Fixed − proposed"][i],
            fontsize=7.9,
            labelpad=2,
        )
    save(fig, "external")


if __name__ == "__main__":
    development()
    if (OUT / "effects.csv").exists():
        external()
