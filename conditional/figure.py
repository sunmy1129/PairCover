"""Plot study-level effects. The last row is an unweighted study mean."""

from pathlib import Path
import os
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

OUT = Path(os.getenv("COND_OUT", Path(__file__).resolve().parent / "results"))
INK = "#2C2040"
VIOLET = "#65418E"
JADE = "#007362"
GRAY = "#60566D"


def draw():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "text.color": INK,
            "axes.labelcolor": GRAY,
            "xtick.color": GRAY,
            "ytick.color": INK,
        }
    )
    studies = pd.read_csv(OUT / "studies.csv").project
    effects = pd.read_csv(OUT / "effects.csv").set_index("project").loc[studies]
    obs = (
        pd.read_csv(OUT / "risk.csv")
        .query('subset=="all" and model=="joint"')
        .set_index("project")
        .loc[studies]
    )
    pooled = (
        pd.read_csv(OUT / "risk.csv")
        .query('subset=="all" and model=="pooled"')
        .set_index("project")
        .loc[studies]
    )
    labels = {
        "Metastasis": "Melanoma",
        "Carotid": "Carotid plaque",
        "Cardiac": "Cardiomyopathy",
        "Nigra": "Substantia nigra",
        "Urothelial": "Bladder cancer",
        "Renal": "Renal cancer",
        "Gastric": "Gastric cancer",
        "Islets": "Pancreatic islets",
    }
    names = [labels.get(t, t) for t in studies] + ["Study mean"]
    n = len(studies)
    y = np.r_[np.arange(n), n + 0.32]
    fig, axs = plt.subplots(
        1, 3, figsize=(7.04, 3.17), gridspec_kw={"width_ratios": [1.05, 1, 1]}
    )
    fig.subplots_adjust(left=0.185, bottom=0.17, top=0.81, right=0.972, wspace=0.22)
    for j, (ax, title) in enumerate(
        zip(axs, ["Loss probability", "Risk prediction", "Retrieval"])
    ):
        ax.text(
            0,
            1.18,
            "ABC"[j] + "   " + title,
            transform=ax.transAxes,
            fontsize=8.6,
            weight="bold",
        )
        ax.set_ylim(n + 0.97, -0.63)
        ax.set_yticks(y, names if j == 0 else [""] * (n + 1))
        if j == 0:
            ax.get_yticklabels()[-1].set_weight("bold")
        ax.tick_params(axis="both", length=0, pad=4, labelsize=7.5)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        for k in range(1, n, 2):
            ax.axhspan(k - 0.49, k + 0.49, color="#F6F4F8", lw=0, zorder=-3)
        ax.axhspan(n - 0.27, n + 0.92, color="#E9F5F1", lw=0, zorder=-3)
        ax.grid(axis="x", color="#E6E0EB", lw=0.52)
    ax = axs[0]

    def incl(x):
        return np.r_[x, x.mean()]

    for k, (v, lab, col, shape, offset) in enumerate(
        [
            (pooled.forecast, "Pooled", VIOLET, "o", -0.13),
            (obs.forecast, "Joint", JADE, "D", 0.13),
            (obs.observed, "Observed", INK, "|", 0),
        ]
    ):
        ax.plot(
            100 * incl(v),
            y + offset,
            linestyle="none",
            marker=shape,
            color=col,
            ms=6.6 if k == 2 else 3.45,
            mew=1.1 if k == 2 else 0.8,
            mfc="white" if k == 0 else col,
            label=lab,
            clip_on=False,
        )
    ax.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(-0.065, 1.006),
        ncol=3,
        handlelength=0.8,
        handletextpad=0.13,
        columnspacing=0.62,
        borderaxespad=0,
        fontsize=6.8,
    )
    ax.set_xlim(
        0,
        max(
            5,
            5
            * np.ceil(
                21 * max(obs.observed.max(), obs.forecast.max(), pooled.forecast.max())
            ),
        ),
    )
    ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
    ax.set_xlabel("Harmful exchanges (%)", fontsize=7.6, labelpad=5)
    for j, (data, label, subtitle, minimum) in enumerate(
        [
            (
                1000 * effects.brier,
                "Brier difference × 1,000",
                "Pooled minus joint",
                0.5,
            ),
            (effects.versus_pool, "Hit difference per 100", "Joint minus pooled", 0.10),
        ],
        1,
    ):
        a = axs[j]
        lo = min(data.min(), -minimum)
        hi = max(data.max(), minimum)
        pad = (hi - lo) * 0.28
        a.set_xlim(lo - pad, hi + pad)
        a.axvline(0, color="#81768F", lw=0.8)
        a.text(0, 1.04, subtitle, transform=a.transAxes, color=GRAY, fontsize=7.3)
        a.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
        a.set_xlabel(label, fontsize=7.6, labelpad=5)
        for row, x in zip(y, incl(data)):
            col = JADE if x > 0 else VIOLET
            a.barh(row, x, height=0.38, color=col, lw=0)
            sign = 1 if x >= 0 else -1
            a.text(
                x + sign * pad * 0.13,
                row,
                (
                    format(x, "+.1f" if j == 1 else "+.2f").replace("-", "−")
                    if abs(x) > 1.0e-9
                    else "0"
                ),
                ha="left" if x >= 0 else "right",
                va="center",
                fontsize=6.8,
                weight="bold" if row > n else "normal",
            )
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(
            OUT / ("joint." + ext), dpi=420, bbox_inches="tight", pad_inches=0.045
        )
    svg = OUT / "joint.svg"
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
    )
    plt.close(fig)


if __name__ == "__main__":
    draw()
