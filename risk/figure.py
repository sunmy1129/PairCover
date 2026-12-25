"""Vector manuscript figure. Dots denote project averages over the same twenty panels."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from fit import OUT, np, pd


def figure():
    dark = "#32234C"
    purple = "#693F99"
    jade = "#007764"
    gray = "#54506B"
    line = "#AAA7BD"
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.9,
            "text.color": dark,
            "pdf.fonttype": 42,
            "axes.unicode_minus": True,
        }
    )
    study = pd.read_csv(OUT / "study.csv")
    audit = pd.read_csv(OUT / "audit.csv")
    order = [
        "CHOL",
        "KIRP",
        "LGG",
        "MESO",
        "PCPG",
        "READ",
        "SARC",
        "TGCT",
        "THYM",
        "UVM",
        "GEO_LUAD",
        "GEO_HCC",
        "GEO_SCLC",
    ]
    study = study[study.panel.isin(["later", "external"])]
    t = study.pivot(index="project", columns="method", values="delta").loc[order]
    b = audit[audit.panel.isin(["later", "external"])].set_index("project").loc[order]
    fig, (a, c) = plt.subplots(
        ncols=2, figsize=(7.12, 3.87), gridspec_kw={"width_ratios": [1.37, 1]}
    )
    fig.subplots_adjust(left=0.121, right=0.974, top=0.826, bottom=0.144, wspace=0.27)
    y = np.r_[np.arange(10), np.arange(11.65, 14.65)]

    def plot(ax, name, x, z, heading, left, right):
        lo = np.floor(min(0, x.min(), z.min()))
        hi = np.ceil(max(x.max(), z.max()))
        pad = (hi - lo) * 0.045
        ax.set(xlim=(lo - pad, hi + pad), ylim=(14.35, -1.69))
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", zorder=0, color="#E4E2EB", lw=0.48)
        ax.set_axisbelow(True)
        ax.axvline(0, lw=0.65, color="#827E95")
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=7.2, colors=gray, length=0, pad=2)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
        for j, (pos, row) in enumerate(zip(y, order)):
            if row == "PCPG" or j % 2 == 0:
                ax.axhspan(
                    pos - 0.455,
                    pos + 0.455,
                    color="#E0F2ED" if row == "PCPG" else "#F6F5FA",
                    lw=0,
                    zorder=-3,
                )
        ax.hlines(y, np.minimum(x, z), np.maximum(x, z), lw=1, color=line)
        ax.scatter(x, y, s=13, facecolor="white", edgecolor=purple, lw=0.95, zorder=3)
        ax.scatter(
            z, y, s=12, marker="D", facecolor=jade, edgecolor="white", lw=0.35, zorder=4
        )
        ax.text(
            0,
            1.126,
            name + "   " + heading,
            transform=ax.transAxes,
            weight="bold",
            fontsize=9,
            ha="left",
        )
        keys = [
            Line2D(
                [], [], marker="o", linestyle="none", color=purple, mfc="white", ms=4
            ),
            Line2D([], [], marker="D", linestyle="none", color=jade, ms=3.6),
        ]
        ax.legend(
            keys,
            [left, right],
            loc="lower left",
            bbox_to_anchor=(-0.025, 1.004),
            handletextpad=0.22,
            handlelength=1.1,
            ncols=2,
            columnspacing=1.0,
            frameon=False,
            fontsize=7.6,
            borderaxespad=0,
        )
        ax.axhline(9.7, color=line, lw=0.5)

    plot(
        a, "A", t.adaptive, t.risk, "Hits relative to ridge", "Adaptive", "Constrained"
    )
    plot(c, "B", b.pred_loss, b.lost, "Harmful exchanges", "Predicted", "Observed")
    for pos, label in zip(y, order):
        a.text(
            -0.033,
            pos,
            label.removeprefix("GEO_"),
            va="center",
            ha="right",
            transform=a.get_yaxis_transform(),
            weight="bold" if label == "PCPG" else "normal",
            color=jade if label == "PCPG" else dark,
        )
    for yp, txt in [(-0.99, "Retrospective"), (10.57, "External GEO")]:
        a.text(
            -0.236,
            yp,
            txt,
            ha="left",
            va="center",
            fontsize=7.1,
            color=gray,
            weight="bold",
            transform=a.get_yaxis_transform(),
            bbox=dict(facecolor="white", pad=0.4, edgecolor="none"),
        )
    a.set_xlabel("H100 difference", labelpad=3, color=gray)
    c.set_xlabel("Count per shortlist", labelpad=3, color=gray)
    for ext in ["pdf", "png"]:
        fig.savefig(
            OUT / ("risk." + ext),
            dpi=420,
            metadata={"CreationDate": None} if ext == "pdf" else {},
        )
    plt.close(fig)


if __name__ == "__main__":
    figure()
