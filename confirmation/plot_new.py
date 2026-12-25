"""Plot the two prelocked contrasts, with an explicit numerical column and no panel-level error bars."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
from matplotlib.ticker import MaxNLocator
from locked import OUT, pd


def value(n, prec=2):
    return (f"{n:+.{prec}f}" if abs(n) > 1.0e-9 else f"{0:.{prec}f}").replace("-", "−")


def draw():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.unicode_minus": True,
            "text.color": "#28273E",
        }
    )
    d = pd.read_csv(OUT / "projects.csv").sort_values("project")
    tests = pd.read_csv(OUT / "contrasts.csv").set_index("contrast")
    fig, axes = plt.subplots(1, 2, figsize=(7.12, 3.23))
    fig.subplots_adjust(left=0.09, right=0.923, top=0.835, bottom=0.17, wspace=0.39)
    for k, (ax, field, title) in enumerate(
        zip(
            axes,
            ["increment", "weight"],
            ["A    Adaptive minus ridge", "B    Adaptive minus constant weight"],
        )
    ):
        x = d[field].to_numpy()
        sens = d[field + "_100"].to_numpy()
        lo = min(0.0, x.min(), sens.min())
        hi = max(0.0, x.max(), sens.max())
        gap = max(0.5, (hi - lo) * 0.10)
        ax.set_xlim(lo - gap, hi + gap)
        ax.set_ylim(10.6, -0.65)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.set_yticks([])
        ax.tick_params(axis="x", length=0, labelsize=7.5, pad=4, colors="#46455E")
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#E1DFEB", lw=0.48, zorder=0)
        ax.axvline(0, color="#625F76", lw=0.9, zorder=1)
        ax.text(
            0,
            1.121,
            title,
            transform=ax.transAxes,
            fontsize=9.1,
            fontweight="bold",
            color="#392951",
        )
        ax.text(
            0,
            1.034,
            "H100 difference     ·     Holm-adjusted P = "
            + f"{tests.loc[field, 'holm']:.4f}",
            transform=ax.transAxes,
            color="#504E68",
            fontsize=7.5,
        )
        tr = blended_transform_factory(ax.transAxes, ax.transData)
        for i, (p, u, v) in enumerate(zip(d.project, x, sens)):
            if not k:
                ax.text(
                    -0.04, i, p, transform=tr, va="center", ha="right", fontsize=7.9
                )
            if i % 2 == 0:
                ax.fill_between(
                    [-0.01, 1.17],
                    i - 0.49,
                    i + 0.49,
                    color="#F5F5FA",
                    lw=0,
                    transform=tr,
                    clip_on=False,
                    zorder=-1,
                )
            ax.hlines(i - 0.095, 0, u, color="#67449B", lw=1.1, zorder=2)
            ax.scatter([u], [i - 0.095], s=17, color="#67449B", linewidths=0, zorder=4)
            ax.scatter(
                [v],
                [i + 0.135],
                marker="D",
                s=12,
                facecolor="white",
                edgecolor="#007966",
                linewidths=0.95,
                zorder=3,
            )
            ax.text(
                1.156, i, value(u), transform=tr, ha="right", va="center", fontsize=7.7
            )
        ax.fill_between(
            [-0.01, 1.17],
            9.54,
            10.5,
            color="#EDE9F5",
            lw=0,
            zorder=-1,
            transform=tr,
            clip_on=False,
        )
        if not k:
            ax.text(
                -0.04,
                10,
                "Mean",
                transform=tr,
                ha="right",
                va="center",
                color="#433166",
                fontweight="bold",
            )
        ax.text(
            1.156,
            10,
            value(x.mean(), 3),
            transform=tr,
            ha="right",
            va="center",
            color="#433166",
            fontweight="bold",
            fontsize=7.7,
        )
        ax.scatter([x.mean()], [9.90], s=23, color="#67449B", linewidths=0, zorder=3)
        ax.scatter(
            [sens.mean()],
            [10.14],
            marker="D",
            s=15,
            facecolor="white",
            edgecolor="#007966",
            linewidths=1,
            zorder=4,
        )
    artists = [
        mpl.lines.Line2D([], [], marker="o", color="#67449B", ms=4.4, lw=0),
        mpl.lines.Line2D([], [], marker="D", mec="#007966", mfc="white", ms=3.7, lw=0),
    ]
    fig.legend(
        artists,
        ["Primary mean over 20 draws", "Sensitivity mean over 100 draws"],
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.51, 0.008),
        frameon=False,
        handletextpad=0.15,
        fontsize=7.7,
    )
    fig.savefig(
        OUT / "confirmation.pdf", metadata={"CreationDate": None, "ModDate": None}
    )
    fig.savefig(OUT / "confirmation.png", dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    draw()
