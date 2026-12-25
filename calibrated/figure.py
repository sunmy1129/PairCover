"""Original study-level figure, drawn from the released CSV tables."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from fit_calibration import OUT, pd


def plot():
    ink = "#2B213F"
    purple = "#6B4597"
    jade = "#006F60"
    gray = "#615970"
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "pdf.fonttype": 42,
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": gray,
            "ytick.color": ink,
            "svg.fonttype": "none",
        }
    )
    scores = pd.read_csv(OUT / "scores.csv").query("endpoint=='exchange'")
    order = list(pd.read_csv(OUT / "studies.csv").project)
    prob = scores.pivot(index="project", columns="model", values="forecast").loc[order]
    prob["observed"] = scores[scores.model == "raw"].set_index("project").observed
    diff = (
        pd.read_csv(OUT / "differences.csv")
        .set_index("project")
        .loc[order, "difference"]
        * 1000
    )
    cost = (
        pd.read_csv(OUT / "policy.csv")
        .pivot(index="project", columns="model", values="shortfall")
        .loc[order]
    )
    fig, ax = plt.subplots(
        1, 3, figsize=(7.12, 3.36), gridspec_kw={"width_ratios": [1.3, 1, 1]}
    )
    fig.subplots_adjust(left=0.108, right=0.973, bottom=0.163, top=0.78, wspace=0.25)
    ys = [0, 1, 2, 3, 4.95, 5.95, 6.95, 7.95]
    for i, (a, title) in enumerate(
        zip(ax, ["Harmful replacements", "Brier improvement", "Shortfall vs ridge"])
    ):
        a.set_ylim(8.6, -0.65)
        a.set_yticks(ys, order if not i else [""] * 8)
        a.tick_params(length=0, labelsize=7.5, pad=3)
        for j, y in enumerate(ys):
            if j % 2 == 0:
                a.axhspan(y - 0.49, y + 0.49, color="#F5F3F9", zorder=-2)
        a.set_axisbelow(True)
        a.grid(axis="x", color="#DFDCE8", lw=0.5)
        for sp in a.spines.values():
            sp.set_visible(False)
        a.text(
            0,
            1.27,
            "ABC"[i] + "   " + title,
            transform=a.transAxes,
            ha="left",
            va="center",
            fontsize=8.55,
            fontweight="bold",
        )
        a.axhline(3.96, color="#BEB9CB", lw=0.65)
    for y, label in [(-0.88, "Array to RNA-seq"), (4.08, "Array to array")]:
        ax[0].text(
            -0.316,
            y,
            label,
            transform=ax[0].get_yaxis_transform(),
            fontsize=7.7,
            weight="bold",
            color=gray,
            va="center",
            bbox=dict(fc="white", ec="none", pad=0.5),
        )
    for j, y in enumerate(ys):
        row = prob.iloc[j]
        val = diff.iloc[j]
        c = cost.iloc[j]
        for a, u, v in [
            (ax[0], 100 * row.raw, 100 * row.selected),
            (ax[2], c.original, c.revised),
        ]:
            a.plot([u, v], [y - 0.095, y + 0.095], lw=0.85, color="#93879E")
            a.plot(
                u, y - 0.095, "o", ms=4.25, color=purple, mfc="white", mew=1, zorder=4
            )
            a.plot(v, y + 0.095, "D", ms=3.5, color=jade, mew=0.35, zorder=5)
        ax[0].plot(100 * row.observed, y, "|", color=ink, mew=1.45, ms=9, zorder=6)
        ax[1].barh(y, val, height=0.39, color=jade if val > 0 else purple)
        ax[1].text(
            val + (1 if val >= 0 else -1),
            y,
            ("%+.1f" % val).replace("-", "−"),
            ha="left" if val >= 0 else "right",
            va="center",
            fontsize=7.0,
        )
    ax[1].axvline(0, color=gray, lw=0.7)
    for a, lim, ticks, xlabel in zip(
        ax,
        [
            (-0.5, 25),
            (-18, 36),
            (-0.02, max(0.8, cost[["original", "revised"]].max().max() + 0.1)),
        ],
        [[0, 5, 10, 15, 20, 25], [-10, 0, 10, 20, 30], None],
        [
            "Predicted or observed (%)",
            "Raw − revised (× 1,000)",
            "Mean hits lost per list",
        ],
    ):
        a.set_xlim(*lim)
        if ticks is not None:
            a.set_xticks(ticks)
        else:
            a.xaxis.set_major_locator(
                mpl.ticker.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10], prune=None)
            )
        a.set_xlabel(xlabel, fontsize=7.7, labelpad=5)
    marks = [
        Line2D(
            [],
            [],
            marker=m,
            ms=ms,
            color=c,
            linestyle="none",
            mfc=f,
            mew=1.2 if k != 1 else 0.3,
            label=s,
        )
        for k, (m, c, f, s, ms) in enumerate(
            [
                ("o", purple, "white", "Original", 4.2),
                ("D", jade, jade, "Revised", 3.8),
                ("|", ink, ink, "Observed", 8),
            ]
        )
    ]
    for a, h in [(ax[0], marks), (ax[2], marks[:2])]:
        a.legend(
            handles=h,
            loc="lower left",
            bbox_to_anchor=(-0.02, 1.095),
            borderaxespad=0,
            frameon=False,
            ncol=len(h),
            fontsize=7.0,
            handletextpad=0.28,
            handlelength=0.68,
            columnspacing=0.8,
            borderpad=0,
        )
    ax[1].text(
        0,
        1.114,
        "Positive values favour revision",
        transform=ax[1].transAxes,
        fontsize=7.05,
        color=gray,
    )
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(
            OUT / ("calibration." + ext),
            dpi=410,
            facecolor="white",
            metadata={"Creator": "PairCover"},
        )
    path = OUT / "calibration.svg"
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
    )
    plt.close(fig)


if __name__ == "__main__":
    plot()
