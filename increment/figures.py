"""Component contrast and independent study-block effects."""

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter
import os
from pathlib import Path
import pandas as pd, numpy as np

OUT = Path(os.getenv("INCREMENT_OUT", Path(__file__).resolve().parent / "results"))
V = "#674292"
J = "#006F60"
INK = "#282039"
G = "#645D71"
L = "#E2DFEB"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "font.size": 8,
        "text.color": INK,
        "axes.labelcolor": G,
        "xtick.color": G,
        "ytick.color": G,
        "axes.linewidth": 0.65,
        "axes.edgecolor": L,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
    }
)


def save(fig, n):
    fig.savefig(OUT / (n + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUT / (n + ".png"), dpi=420)
    plt.close(fig)


def development():
    table = pd.read_csv(OUT / "development_means.csv")
    vals = table.query("budget=='natural'").set_index("model")
    fig = plt.figure(figsize=(7.04, 2.94))
    a = fig.add_axes([0.01, 0.1, 0.373, 0.78])
    a.set_xlim(-1, 21)
    a.set_ylim(-1, 17)
    a.axis("off")
    fig.text(0.017, 0.925, "A   Matched decisions", weight="bold", fontsize=9.4)
    fig.text(
        0.415, 0.925, "B   Change from the simple ranking", weight="bold", fontsize=9.4
    )
    for name, y, col, marker in [("Simple", 14.6, V, "s"), ("PairCover", 6.9, J, "D")]:
        a.text(0, y + 1.05, name, color=col, weight="bold", size=8.1)
        for i in range(100):
            a.scatter(
                i % 20,
                y - i // 20,
                s=10 if i < 90 else 14,
                c="#AAA5B9" if i < 90 else col,
                marker="o" if i < 90 else marker,
                edgecolor="none",
            )
    a.text(0, 0.59, "90 identical retained pairs", size=7.7, color=G)
    a.text(0, -0.65, "10 positions for incoming pairs", weight="bold", size=7.7)
    keys = ["retain_only", "source", "admission", "both"]
    labels = ["Retention only", "Source only", "Admission only", "Both decisions"]
    for j, (c, col, label, sgn, mark) in enumerate(
        [
            ("hits", V, "Additional hits", 1, "o"),
            ("shortfall", J, "Loss avoided", -1, "D"),
        ]
    ):
        ax = fig.add_axes([0.584 + 0.222 * j, 0.206, 0.172, 0.56])
        y = np.arange(len(labels))
        ax.set_ylim(3.55, -0.55)
        ax.axhspan(1.53, 2.47, color="#F0EDF6", zorder=0)
        ax.set_yticks(y, labels if j == 0 else [""] * len(labels))
        ax.tick_params(axis="y", length=0, pad=4, labelsize=7.5)
        ax.set_xlim(-0.03, 0.265 if j == 0 else 0.159)
        ax.axvline(0, color="#9691A3", lw=0.7, zorder=1)
        ax.set_xticks([0, 0.10, 0.20] if j == 0 else [0, 0.05, 0.1])
        ax.tick_params(axis="x", labelsize=7)
        ax.spines["left"].set_visible(False)
        ax.set_title(label, fontsize=8.1, color=col, pad=6, weight="bold")
        v = (vals.loc[keys, c].to_numpy() - vals.loc["simple", c]) * sgn
        ax.hlines(y, 0, v, color=col, alpha=0.55, lw=1.3)
        ax.scatter(v, y, marker=mark, s=21, c=col, zorder=3)
        for i, d in enumerate(v):
            ax.annotate(
                f"{d:.3f}".replace("-", "−"),
                (d, i),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=7.1,
                weight="bold" if i == 2 else "normal",
                color=col,
            )
    fig.text(
        0.505,
        0.04,
        "Per 100 nominations across 59 development studies",
        fontsize=7.4,
        color=G,
    )
    save(fig, "development")


def external():
    t = pd.read_csv(OUT / "external_effects.csv").set_index("block")
    t = t.rename(index={"HeadNeck": "Head and neck", "Muscle": "Muscle (2 pairs)"})
    t.loc["Block mean"] = t.mean()
    fig = plt.figure(figsize=(7.04, 3.3))
    for j, (name, label, col, mark, sub) in enumerate(
        [
            ("hits", "A   Admission effect", V, "o", "Hits vs simple refit"),
            ("hits_vs_matched31", "B   Earlier model", G, "s", "Hits vs 31-study fit"),
            ("shortfall", "C   Loss avoided", J, "D", "Shortfall vs simple refit"),
        ]
    ):
        a = fig.add_axes([0.193 + 0.274 * j, 0.16, 0.23, 0.71])
        y = np.arange(len(t))
        m = y[-1]
        a.set_ylim(m + 0.65, -0.65)
        a.set_yticks(y, list(t.index) if j == 0 else [""] * len(y))
        a.tick_params(axis="y", length=0, pad=6, labelsize=7.6)
        if j == 0:
            a.get_yticklabels()[-1].set_weight("bold")
        for i in range(1, m, 2):
            a.axhspan(i - 0.5, i + 0.5, color="#F9F8FB", zorder=0)
        a.axhspan(m - 0.5, m + 0.5, color="#EDEAF4", zorder=0)
        for sp in a.spines.values():
            sp.set_visible(False)
        a.grid(axis="x", color=L, lw=0.55)
        a.axvline(0, color="#8C869C", lw=0.85, zorder=2)
        v = t[name].to_numpy()
        h = max(0.01, np.max(np.abs(v))) * 1.12
        a.set_xlim(-h, h)
        a.hlines(y, 0, v, color=col, alpha=0.62, lw=1.2, zorder=3)
        a.scatter(
            v[:-1],
            y[:-1],
            color=col,
            marker=mark,
            s=19,
            edgecolor="white",
            lw=0.4,
            zorder=4,
        )
        a.scatter(
            v[-1], m, color=INK, marker=mark, s=30, edgecolor="white", lw=0.4, zorder=4
        )
        a.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        a.tick_params(axis="x", labelsize=7.4)
        a.set_title(label, loc="left", fontsize=8.8, pad=8, weight="bold", color=col)
        a.set_xlabel(sub, fontsize=7.6, labelpad=3)
    save(fig, "external")


if __name__ == "__main__":
    development()
    if (OUT / "external_effects.csv").exists():
        external()


def follow():
    data = pd.read_csv(OUT / "follow_effects.csv").set_index("block")
    data.loc["Block mean"] = data.mean()
    fig = plt.figure(figsize=(7.04, 3.06))
    for j, (name, label, col, mark, title) in enumerate(
        [
            ("hits", "A   Fixed weights", V, "o", "Additional hits"),
            ("ridge_in", "B   Ridge order", G, "s", "Additional hits"),
            ("loss", "C   Fixed weights", J, "D", "Shortfall avoided"),
        ]
    ):
        a = fig.add_axes([0.158 + 0.282 * j, 0.16, 0.238, 0.694])
        y = np.arange(len(data))
        m = y[-1]
        a.set_ylim(m + 0.65, -0.65)
        a.set_yticks(y, list(data.index) if j == 0 else [""] * len(y))
        a.tick_params(axis="y", length=0, pad=5, labelsize=7.4)
        if not j:
            a.get_yticklabels()[-1].set_weight("bold")
        for i in range(1, m, 2):
            a.axhspan(i - 0.5, i + 0.5, color="#F9F8FB", zorder=0)
        a.axhspan(m - 0.5, m + 0.5, color="#EDEAF4", zorder=0)
        for sp in a.spines.values():
            sp.set_visible(False)
        a.grid(axis="x", color=L, lw=0.55)
        a.axvline(0, color="#8C869C", lw=0.85, zorder=2)
        v = data[name].to_numpy()
        a.set_xlim([(-0.16, 0.91), (-0.65, 2.18), (-0.095, 0.49)][j])
        a.set_xticks(
            [
                [0, 0.2, 0.4, 0.6, 0.8],
                [-0.5, 0, 0.5, 1, 1.5, 2],
                [0, 0.1, 0.2, 0.3, 0.4],
            ][j]
        )
        a.xaxis.set_major_formatter(
            FuncFormatter(lambda x, p: ("%g" % x).replace("-", "−"))
        )
        a.hlines(y, 0, v, color=col, alpha=0.62, lw=1.1, zorder=3)
        a.scatter(
            v[:-1],
            y[:-1],
            color=col,
            marker=mark,
            s=19,
            edgecolor="white",
            lw=0.4,
            zorder=4,
        )
        a.scatter(
            v[-1], m, color=INK, marker=mark, s=30, edgecolor="white", lw=0.4, zorder=4
        )
        a.annotate(
            f"{v[-1]:+.3f}",
            (v[-1], m),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=7.2,
            color=INK,
            weight="bold",
        )
        a.tick_params(axis="x", labelsize=7.1)
        a.set_title(label, loc="left", fontsize=8.8, pad=8, weight="bold", color=col)
        a.set_xlabel(title, fontsize=7.6, labelpad=3)
    save(fig, "recruitment")


if __name__ == "__main__" and (OUT / "follow_effects.csv").exists():
    follow()
