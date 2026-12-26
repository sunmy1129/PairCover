"""Generate vector publication figures and exact-size PNGs from released summaries."""

import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

OUT = Path(os.environ.get("ROBUST_OUT", Path(__file__).resolve().parent / "results"))
V = "#633B8D"
J = "#007260"
G = "#5E566F"
INK = "#231D32"
LIGHT = "#E3DFE9"
BG = "#F5F2F8"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "font.size": 8,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "xtick.color": G,
        "ytick.color": INK,
        "axes.edgecolor": LIGHT,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.unicode_minus": True,
    }
)


def read(n):
    return pd.read_csv(OUT / (n + ".csv"))


def save(f, n):
    f.savefig(OUT / (n + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    f.savefig(OUT / (n + ".png"), dpi=400)
    plt.close(f)


def panel(f, x, tag, title, y=0.93):
    f.text(x, y, tag, color=J, weight="bold", size=10)
    f.text(x + 0.037, y, title, weight="bold", size=9)


def pretty(s):
    return dict(
        CA1="Hippocampus",
        Uveal="Uveal melanoma",
        Peritumour="Adjacent liver",
        Adenocarcinoma="Lung adenocarcinoma",
        Mammary="Breast",
        FattyLiver="Fatty liver",
        Cortex="Cortex",
        Psoriasis="Psoriasis",
        Glial="Glioma",
        Melanoma="Melanoma",
        Lung="Pulmonary disease",
        Endometrium="Endometrium",
        Graft="Kidney graft",
        Mucosa="Colonic mucosa",
        Liver="Liver",
    ).get(s, s)


def cv():
    f = plt.figure(figsize=(7, 2.86))
    panel(f, 0.012, "a", "Two decisions at a fixed budget")
    panel(f, 0.52, "b", "Historical utility by decision")
    a = f.add_axes([0.013, 0.06, 0.45, 0.81])
    a.axis("off")

    def label(y, text, c=INK, b=False, size=8.0):
        a.text(
            0.01,
            y,
            text,
            color=c,
            weight="bold" if b else "normal",
            fontsize=size,
            va="center",
        )

    label(0.94, "Ridge shortlist  ·  100 gene pairs", b=True)
    a.add_patch(Rectangle((0.01, 0.765), 0.845, 0.10, fc=V))
    a.add_patch(
        Rectangle((0.855, 0.765), 0.095, 0.10, fc="white", ec=G, hatch="////", lw=0.5)
    )
    label(0.68, "90 retained", V, True)
    a.text(0.95, 0.68, "10 removed", ha="right", va="center", fontsize=8, color=G)
    label(0.53, "Retention uses 66 features", V, True)
    label(0.44, "Include both genes’ neighbourhoods.")
    label(0.30, "Admission uses 54 features", J, True)
    label(0.21, "Use unweighted study summaries.")
    a.add_patch(Rectangle((0.01, 0.035), 0.845, 0.10, fc=V))
    a.add_patch(Rectangle((0.855, 0.035), 0.095, 0.10, fc=J))
    a.text(0.04, 0.084, "90 retained", va="center", color="white", weight="bold")
    a.text(0.903, 0.084, "+10", ha="center", va="center", color="white", weight="bold")
    a = f.add_axes([0.64, 0.205, 0.335, 0.60])
    cols = ["core", "gene", "average", "mean", "full"]
    labels = ["25", "45", "46", "54", "66"]
    table = (
        read("cv_factorial")
        .pivot(index="retain", columns="admit", values="utility")
        .loc[cols, cols]
        .values
    )
    cmap = LinearSegmentedColormap.from_list(
        "jade", ["#f5f4f9", "#d3eae4", "#a5dacc", "#006659", "#00473d"]
    )
    a.imshow(table, cmap=cmap, aspect="auto")
    for i, j in np.ndindex(table.shape):
        a.text(
            j,
            i,
            f"{table[i,j]:.2f}",
            va="center",
            ha="center",
            fontsize=7.8,
            color=(
                "white" if (table[i, j] - table.min()) / np.ptp(table) > 0.644 else INK
            ),
        )
    i, j = np.unravel_index(table.argmax(), table.shape)
    a.add_patch(Rectangle((j - 0.475, i - 0.465), 0.95, 0.93, fc="none", ec=V, lw=2))
    a.set(xticks=range(5), xticklabels=labels, yticks=range(5), yticklabels=labels)
    a.set_ylabel("Retention features", labelpad=4)
    a.set_xlabel("Admission features", labelpad=4)
    a.spines["bottom"].set_visible(False)
    save(f, "roles")


def blocks():
    d = read("blocks").query("budget=='natural'")
    h = d.pivot(index="block", columns="method", values="hits")
    l = d.pivot(index="block", columns="method", values="loss")
    matrix = pd.DataFrame(
        {
            "45 features": h.split - h.gene,
            "46 features": h.split - h.average,
            "54 features": h.split - h["mean"],
            "Deficit reduction": l.gene - l.split,
        }
    ).sort_values("45 features", ascending=False)
    n = len(matrix)
    tab = pd.concat([matrix, pd.DataFrame([matrix.mean()], index=["Mean"])])
    f = plt.figure(figsize=(7, 1.16 + 0.207 * (n + 1)))
    panel(f, 0.008, "a", "Additional hits per 100 by comparator", 0.95)
    panel(f, 0.786, "b", "Against 45", 0.95)
    for j, key in enumerate(tab.columns):
        ax = f.add_axes([0.225 + 0.192 * j, 0.13, 0.169, 0.69])
        x = tab[key].values
        color = J if j == 3 else V
        ax.set_title(key, color=color, size=8, pad=6, weight="bold")
        y = np.arange(n + 1)
        lim = max(abs(x)) if j == 3 else abs(tab.iloc[:, :3].values).max()
        bound = max(0.1, np.ceil(lim * 10) / 10)
        ax.set_xlim(-bound * 1.12, bound * 1.12)
        ax.set_xticks(
            [-bound, 0, bound], labels=[f"−{bound:.1f}", "0", f"+{bound:.1f}"]
        )
        for i in range(n):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color=BG, zorder=-5, lw=0)
        ax.axvline(0, lw=0.75, color="#797083", zorder=-1)
        ax.axhline(n - 0.5, color="#A9A0B8", lw=0.7)
        ax.hlines(y, 0, x, color=color, lw=1.4)
        ax.scatter(
            x[:-1],
            y[:-1],
            facecolors=[color if u > 0 else "white" for u in x[:-1]],
            s=18,
            edgecolors=color,
            lw=1,
            zorder=5,
        )
        ax.scatter(x[-1], y[-1], marker="D", s=23, color=INK, zorder=5)
        ax.set_yticks(
            y, labels=[pretty(k) for k in tab.index] if j == 0 else [""] * (n + 1)
        )
        if j == 0:
            ax.get_yticklabels()[-1].set_weight("bold")
        ax.tick_params(axis="y", labelsize=7.7)
        ax.set_ylim(n + 0.55, -0.55)
    f.text(
        0.59,
        0.018,
        "Positive values favour the split rule",
        ha="center",
        color=G,
        size=7.7,
    )
    save(f, "blocks")


def sensitivity():
    s = read("sensitivity")
    f = plt.figure(figsize=(7, 2.97))
    panel(f, 0.009, "a", "Fixed replacement counts")
    panel(f, 0.475, "b", "Sensitivity to evaluation choices")
    ax = f.add_axes([0.075, 0.23, 0.33, 0.6])
    cols = [("gene", "45", V, "o"), ("average", "46", J, "s"), ("mean", "54", G, "^")]
    ax.axhline(0, lw=0.8, color=G)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=LIGHT, lw=0.52)
    for n, t, c, mk in cols:
        u = s[(s.group == "all") & (s.ref == n) & (s.metric == "hits")].set_index(
            "budget"
        )
        ax.plot(
            [5, 10, 20],
            u.loc[["k5", "k10", "k20"], "mean"],
            c=c,
            marker=mk,
            lw=1.35,
            ms=4.7,
            label=t,
        )
    ax.set_xticks([5, 10, 20])
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel("Replacements from ridge")
    f.text(0.075, 0.848, "Additional hits per 100", size=7.6, color=G)
    ax = f.add_axes([0.683, 0.23, 0.29, 0.62])
    conditions = [
        ("cross", "hits", "Cross-platform"),
        ("same", "hits", "Same platform"),
        ("forward", "hits", "Forward"),
        ("reverse", "hits", "Reverse"),
        ("all", "strict", "Top 1%"),
        ("all", "spearman", "Spearman"),
        ("all", "signed", "Sign agreement"),
        ("coarse", "hits", "Coarser groups"),
    ]
    q = s[s.budget == "natural"].set_index(["group", "metric", "ref"])
    conditions = [v for v in conditions if (v[0], v[1], "gene") in q.index]
    ax.axvline(0, color=G, lw=0.8)
    y = np.arange(len(conditions))
    for i in range(0, len(y), 2):
        ax.axhspan(i - 0.5, i + 0.5, color=BG, lw=0, zorder=-5)
    for idx, (n, t, c, mk) in enumerate(cols):
        v = [q.loc[(g, k, n), "mean"] for g, k, _ in conditions]
        ax.scatter(
            v,
            y + (idx - 1) * 0.21,
            s=16,
            facecolor=c if idx != 2 else "white",
            edgecolor=c,
            marker=mk,
            lw=0.85,
            label=t,
            zorder=4,
        )
    ax.set_yticks(y, labels=[label for _, _, label in conditions])
    ax.set_ylim(len(y) - 0.45, -0.55)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.set_xlabel("Additional hits per 100")
    leg = ax.legend(
        ncol=3,
        frameon=False,
        loc="center",
        bbox_to_anchor=(0.525, 0.042),
        bbox_transform=f.transFigure,
        handletextpad=0.15,
        columnspacing=1,
        title=None,
    )
    f.text(
        0.36, 0.042, "Comparator features", ha="right", va="center", size=7.8, color=G
    )
    save(f, "sensitivity")


if __name__ == "__main__":
    cv()
    if "--cv" not in sys.argv:
        blocks()
        sensitivity()
