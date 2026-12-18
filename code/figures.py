"""Deterministic, offline plots and numeric inputs for the private layout proof."""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from data import out, spec

folder = Path("figures")
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 9,
        "axes.labelcolor": "#26434b",
        "text.color": "#152e37",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#c4d1d0",
        "xtick.color": "#324e53",
        "ytick.color": "#324e53",
        "xtick.labelsize": 8,
        "ytick.labelsize": 9,
        "ytick.major.size": 0,
    }
)
navy = "#1d4760"
teal = "#087b70"
rust = "#ae4d2a"
gold = "#b37a23"
order = [r[0] for r in spec["pairs"]]
labels = ["Thyroid", "Prostate", "Ovary", "Melanoma", "Gastric*", "Kidney*"]


def csv(k):
    return pd.read_csv(out / (k + ".csv"))


def save(fig, name):
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(folder / f"{name}.{ext}", dpi=360, facecolor="white")
    plt.close(fig)


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=10, fontweight=700, pad=10)
    ax.grid(axis="x", color="#e4ebed", linewidth=0.8)
    ax.set_axisbelow(True)


def transfer():
    frame = csv("contrasts")
    ci = csv("intervals")
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.97))
    fig.subplots_adjust(left=0.123, right=0.969, bottom=0.25, top=0.84, wspace=0.22)
    for j, (ax, ref, title) in enumerate(
        zip(
            axes,
            ["best3", "Mean", "bestAll"],
            ["A   WGCNA (best of 3)", "B   Mean", "C   WGCNA (expanded)"],
        )
    ):
        rows = (
            frame.loc[(frame["size"] == 300) & (frame.comparison == ref)]
            .set_index("organ")
            .loc[order]
        )
        limits = ci[ci.comparison == ref].set_index("organ").loc[order]
        style(ax, title)
        ax.axvline(0, color="#708589", lw=1)
        ax.axhline(3.5, color="#b8c7c7", ls="--", lw=0.75)
        for i, (v, l, h) in enumerate(zip(rows.delta, limits.lo, limits.hi)):
            color = teal if v >= 0 else rust
            ax.hlines(i, l, h, color=color, lw=1.6)
            ax.plot(v, i, "o", color=color, ms=6, mec="white", mew=0.65)
        ax.set_yticks(range(6), labels if not j else [""] * 6)
        ax.set_ylim(5.5, -0.5)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        ax.set_xlabel("Learn minus baseline")
    fig.text(
        0.12,
        0.026,
        "300 genes    /    95% target bootstrap intervals    /    * Previously used source",
        fontsize=8,
        color="#47656b",
    )
    save(fig, "transfer")


def molecular():
    p = csv("precision")
    p = p[(p.subset == "excluded") & (p.rate == 0.01)].set_index("organ").loc[order]
    r = csv("simulation")
    f, (a, b) = plt.subplots(1, 2, figsize=(7.1, 3.6))
    f.subplots_adjust(left=0.123, right=0.966, bottom=0.282, top=0.86, wspace=0.38)
    style(a, "A    hu.MAP 3.0   /   top 1%")
    for i, (k, c, m) in enumerate(
        [
            ("Learn", teal, "o"),
            ("best3", rust, "^"),
            ("Local", navy, "s"),
            ("Mutual", "#764c91", "D"),
            ("Signed", "#936217", "X"),
        ]
    ):
        a.scatter(
            p[k],
            np.arange(6) + (i - 2) * 0.15,
            marker=m,
            label={
                "Learn": "Learn",
                "Mutual": "Mutual",
                "Local": "Adjusted",
                "Signed": "Signed mean",
                "best3": "WGCNA",
            }[k],
            c=c,
            s=20,
            edgecolor="white",
            linewidth=0.45,
        )
    a.set_ylim(5.5, -0.5)
    a.set_yticks(range(6), labels)
    a.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    a.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    a.legend(
        ncol=3,
        loc="upper left",
        bbox_to_anchor=(-0.37, -0.195),
        frameon=False,
        fontsize=7.3,
        handletextpad=0.15,
        columnspacing=0.6,
    )
    a.set_xlabel("Known-pair precision")
    style(b, "B    Simulation   /   pair recovery")
    for i, (m, c) in enumerate([("Learn", teal), ("Mean", navy), ("signed", rust)]):
        v = r[r.method == m].groupby("mismatch").f1.mean()
        for j, y in enumerate([0, 1]):
            level = y + 0.22 * (i - 1)
            b.barh(level, v.loc[j], height=0.18, color=c)
            b.text(v.loc[j] + 0.022, level, f"{v.loc[j]:.2f}", va="center", fontsize=8)
    b.set_xlim(0, 1.06)
    b.set_ylim(1.42, -0.42)
    b.set_yticks([0, 1], ["Aligned", "Shifted"])
    b.set_xlabel("Mean pair F1")
    b.legend(
        labels=["Learn", "Mean", "signed"],
        handles=[mpl.patches.Patch(color=c) for c in [teal, navy, rust]],
        ncol=3,
        loc="upper left",
        bbox_to_anchor=(-0.22, -0.195),
        frameon=False,
        fontsize=7.3,
        handlelength=1,
        columnspacing=0.7,
    )
    save(f, "molecular")


if __name__ == "__main__":
    transfer()
    molecular()
