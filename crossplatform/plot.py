"""Project-level contrasts in hits per 100. No pseudo-replication of panels."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from shared import OUT, pd
from matplotlib.transforms import blended_transform_factory


def draw():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.unicode_minus": True,
            "text.color": "#25233C",
        }
    )
    data = pd.read_csv(OUT / "extra_projects.csv")
    idx = ["group", "project"]
    h = data.pivot(index=idx, columns="method", values="hits")
    loss = data.pivot(index=idx, columns="method", values="local_loss")
    local = pd.read_csv(OUT / "component_projects.csv").set_index(idx)
    assert h.index.equals(local.index)
    groups = [
        ("new", "Primary"),
        ("replay", "Retrospective"),
        ("extension", "Exploratory"),
    ]
    fig, axs = plt.subplots(
        1, 3, figsize=(7.08, 4.45), gridspec_kw={"width_ratios": [1.12, 1, 1]}
    )
    fig.subplots_adjust(left=0.088, right=0.933, bottom=0.083, top=0.89, wspace=0.38)
    for k, (ax, delta, title, sub, xlim, xticks) in enumerate(
        zip(
            axs,
            (
                h.protected - h.ridge,
                loss["rank"] - loss.protected,
                local.local - local.local_base,
            ),
            ("A   Retrieval", "B   Shortfall avoided", "C   Local features"),
            (
                "Protected − matched ridge",
                "Unguarded loss − protected loss",
                "Eight added terms − base",
            ),
            [(-20, 15), (-1.05, 7.6), (-1.5, 21)],
            [(-20, -10, 0, 10), (0, 2, 4, 6), (0, 5, 10, 15)],
        )
    ):
        ax.set_xlim(*xlim)
        ax.set_ylim(20.65, -0.8)
        ax.set_xticks(xticks)
        ax.set_yticks([])
        ax.tick_params(axis="x", length=0, labelsize=7.5, pad=3, colors="#4B4B63")
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#E6E6EF", lw=0.52)
        ax.axvline(0, color="#686781", lw=0.72, zorder=1)
        ax.text(
            0, 1.087, title, transform=ax.transAxes, fontweight="bold", fontsize=9.1
        )
        ax.text(0, 1.032, sub, transform=ax.transAxes, fontsize=7.4, color="#4A4A63")
        tr = blended_transform_factory(ax.transAxes, ax.transData)
        for j, (group, label) in enumerate(groups):
            start = j * 7
            ax.fill_between(
                [-0.02, 1.22],
                start - 0.49,
                start + 0.49,
                transform=tr,
                color="#EFEEF6",
                linewidth=0,
                zorder=2,
                clip_on=False,
            )
            part = delta.loc[group]
            ax.text(
                0.02,
                start,
                label if not k else "Mean",
                transform=tr,
                va="center",
                color="#453366",
                fontsize=7.6,
                fontweight="bold",
            )

            def number(v):
                return f"{v:+.2f}".replace("-", "−") if abs(v) > 1e-8 else "0.00"

            ax.text(
                1.2,
                start,
                f"{part.mean():+.3f}".replace("-", "−"),
                transform=tr,
                ha="right",
                va="center",
                fontsize=7.6,
                color="#453366",
                fontweight="bold",
            )
            for row, (project, value) in enumerate(part.items(), start + 1):
                if not k:
                    ax.text(
                        -0.034,
                        row,
                        project,
                        ha="right",
                        va="center",
                        transform=tr,
                        fontsize=7.65,
                    )
                shade = (
                    "#67469B"
                    if value > 1e-8
                    else "#007567"
                    if value < -1e-8
                    else "#87869C"
                )
                ax.hlines(row, 0, value, lw=1.25, color=shade)
                ax.plot(
                    value,
                    row,
                    "o" if value > 1e-8 else "D" if value < -1e-8 else "|",
                    color=shade,
                    ms=3.95 if abs(value) > 1e-8 else 3.1,
                )
                ax.text(
                    1.2,
                    row,
                    number(value),
                    color=shade,
                    ha="right",
                    va="center",
                    transform=tr,
                    fontsize=7.35,
                )
    fig.savefig(OUT / "effects.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUT / "effects.png", dpi=360)
    plt.close(fig)


if __name__ == "__main__":
    draw()
