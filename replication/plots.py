"""Recreate the PairCover artwork from saved scores. Coordinates are in points."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
TARGETS = pd.read_csv(ROOT / "results" / "targets.csv").set_index("organ")
TISSUES = dict(
    thyroid="Thyroid",
    prostate="Prostate",
    ovary="Ovarian",
    melanoma="Melanoma",
    gastric="Gastric",
    kidney="Kidney",
)
assert list(TARGETS.index) == list(TISSUES)
W = 504
INK = "#28213F"
SLATE = "#5C5571"
GRID = "#DCD9E7"
IRIS = "#5D3D9D"
JADE = "#17685E"
SLATE_BLUE = "#4C6A90"
MIST = "#F6F4FA"
HAIRLINE = "#A299B6"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": INK,
        "svg.fonttype": "none",
        "svg.hashsalt": "paircover",
        "pdf.fonttype": 42,
        "pdf.compression": 9,
        "savefig.facecolor": "white",
        "axes.unicode_minus": True,
    }
)


def read(stem):
    df = pd.read_csv(ROOT / "results" / (stem + ".csv")).set_index("organ")
    assert df.index.is_unique and set(df.index) == set(TARGETS.index)
    return df.loc[TARGETS.index]


def surface(h):
    f = plt.figure(figsize=(W / 72, h / 72))
    ax = f.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(h, 0))
    ax.set_axis_off()
    return f, ax


def luminance(colour):
    rgb = np.array(colors.to_rgb(colour))
    return np.dot(
        np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4),
        [0.2126, 0.7152, 0.0722],
    )


def contrast(a, b):
    u, v = sorted([luminance(a), luminance(b)])
    return (v + 0.05) / (u + 0.05)


def legible(bg):
    for fg in (INK, "#120D22", "white", "#000000"):
        if contrast(fg, bg) >= 4.5:
            return fg
    raise ValueError("No readable text colour for this cell")


def label(a, x, y, t, size=9, bold=False, colour=INK, align="left"):
    a.text(
        x,
        y,
        t,
        ha=align,
        va="center",
        fontsize=size,
        weight="bold" if bold else "normal",
        color=colour,
        zorder=6,
    )


def rule(a, x1, x2, y, c=GRID, w=0.58):
    a.plot([x1, x2], [y, y], color=c, linewidth=w, solid_capstyle="butt", zorder=2)


def box(a, x, y, w, h, c):
    a.add_patch(Rectangle((x, y), w, h, lw=0, fc=c))


def panel(a, x, letter, title, unit=None, span=193):
    box(a, x, 2, 15, 15, IRIS)
    label(a, x + 7.5, 9.5, letter, 10.3, True, "white", "center")
    label(a, x + 20, 9.5, title, 10.3, True)
    if unit:
        label(a, x + span - 1, 10, unit, 8.3, True, SLATE, "right")


def names(a, y, hy):
    label(a, 2, hy, "Tumour", 8.4, True, SLATE)
    label(a, 90, hy, "TCGA", 8.4, True, SLATE, "right")
    for (organ, code), pt in zip(TARGETS.target.items(), y):
        label(a, 2, pt, TISSUES[organ], 8.9)
        label(a, 90, pt, code, 8.5, True, SLATE, "right")


def export(f, name):
    f.canvas.draw()
    frame = f.bbox
    for a in f.axes:
        for t in a.texts:
            b = t.get_window_extent()
            assert b.x0 >= 0 and b.x1 <= frame.x1 and b.y0 >= 0 and b.y1 <= frame.y1, (
                t.get_text()
            )
    for suffix in ["svg", "pdf", "png"]:
        metadata = (
            {"Date": None}
            if suffix == "svg"
            else {"CreationDate": None}
            if suffix == "pdf"
            else {}
        )
        f.savefig(OUT / (name + "." + suffix), dpi=600, metadata=metadata)
    plt.close(f)


def signed(v, dec=4):
    return f"{v:+.{dec}f}".replace("-", "−")


def differences():
    """Equal intervals around zero for both endpoints; labels use unrounded scores."""
    f, a = surface(201)
    cmap = colors.LinearSegmentedColormap.from_list(
        "delta",
        ["#175D53", "#74B9A8", "#CDE9DE", "#F9F8FA", "#D7CBEF", "#A78AD7", "#492779"],
        N=1001,
    )
    norm = colors.Normalize(-0.21, 0.21)
    contrasts = []
    y = np.arange(6) * 18 + 44.5
    names(a, y, 28)
    rule(a, 1, 91, 35.8, HAIRLINE, 0.62)
    label(a, 2, 155.5, "Average", 9, True)
    label(a, 90, 155.5, "n = 6", 8.25, False, SLATE, "right")
    rule(a, 1, 502, 144.8, HAIRLINE, 0.68)
    ends = [
        (101, "A", "Frozen transfer", "Δ correlation", "transfer_300"),
        (309, "B", "Separate fits", "Δ pair MCC", "refit_mcc"),
    ]
    for x, letter, title, unit, stem in ends:
        panel(a, x, letter, title, unit, 192)
        d = read(stem)
        np.testing.assert_allclose(
            d.best3, d[["signed", "unsigned", "bicor"]].max(axis=1), atol=1e-12, rtol=0
        )
        for j, (col, head) in enumerate(
            [("Hard", "Hard"), ("Mean", "Mean"), ("best3", "WGCNA (W3)")]
        ):
            delta = (d.Learn - d[col]).to_numpy()
            assert np.all(np.isfinite(delta)) and max(abs(delta)) <= 0.21
            cx = x + 64 * j + 32
            label(a, cx, 28, head, 8.35, True, SLATE, "center")
            for i, (v, cy) in enumerate(zip([*delta, delta.mean()], [*y, 155.5])):
                rgb = np.array(cmap(norm(v))[:3])
                fg = legible(rgb)
                contrasts.append(contrast(fg, rgb))
                box(a, cx - 31.25, cy - 8.25, 62.5, 16.5, rgb)
                label(a, cx, cy, signed(v), 9, i == 6, fg, "center")
    # A single, linear scale. Vector rectangles keep the legend editable in the PDF.
    x1, x2 = 173, 367
    for i in range(210):
        box(
            a,
            x1 + i * (x2 - x1) / 210,
            175,
            (x2 - x1) / 210 + 0.68,
            6.7,
            cmap((i + 0.5) / 210),
        )
    for v in (-0.2, -0.1, 0, 0.1, 0.2):
        x = x1 + norm(v) * (x2 - x1)
        a.plot([x, x], [182, 184.2], color=SLATE, lw=0.62)
        label(a, x, 191.4, signed(v, 1) if v else "0", 8.3, False, SLATE, "center")
    label(a, x1 - 10, 178.6, "Comparator higher", 8.8, True, JADE, "right")
    label(a, x2 + 10, 178.6, "PairCover higher", 8.8, True, IRIS)
    print(
        "Minimum contrast in %d heatmap cells: %.2f:1"
        % (len(contrasts), min(contrasts))
    )
    export(f, "transfer_and_recovery")


def dot(a, x, y, shape, colour, sz=6.4):
    a.plot(
        x,
        y,
        marker=shape,
        color=colour,
        markersize=sz,
        markeredgecolor="white",
        markeredgewidth=0.72,
        linestyle="none",
        zorder=5,
    )


def interval(a, left, right, y, centre):
    rule(a, left, right, y, HAIRLINE, 2.2)
    for x in (left, right):
        a.plot([x, x], [y - 2.2, y + 2.2], color=SLATE, lw=0.78, zorder=3)
    dot(a, centre, y, "o", INK, 4.8)


def axis(a, x0, x1, low, high, ticks, description):
    def remap(x):
        return x0 + (x - low) / (high - low) * (x1 - x0)

    for k in ticks:
        x = remap(k)
        a.plot(
            [x, x],
            [37, 159],
            zorder=1.5,
            color=GRID if k else "#817996",
            lw=0.45 if k else 0.96,
        )
        label(
            a,
            x,
            167.5,
            f"{k:.1f}".replace("-", "−") if k else "0",
            8.5,
            False,
            SLATE,
            "center",
        )
    rule(a, x0, x1, 159, HAIRLINE, 0.68)
    label(a, (x0 + x1) / 2, 181.3, description, 9, True, INK, "center")
    return remap


def secondary():
    """Separate the exchange null vertically to keep near-coincident values visible."""
    f, a = surface(190)
    values = read("rewired")
    dual = read("refit_dual_mcc")
    np.testing.assert_allclose(
        values.learn, read("transfer_300").Learn, atol=1e-12, rtol=0
    )
    assert (values.lo <= values.rewired).all() and (values.rewired <= values.hi).all()
    assert np.round(dual.loc["ovary", "Mean"], 4) == 0.3422
    y = np.arange(6) * 20 + 48
    for i, pt in enumerate(y):
        if i % 2 == 0:
            box(a, 0, pt - 10, 503, 20, MIST)
    rule(a, 0, 503, 37, HAIRLINE, 0.68)
    rule(a, 0, 91, 159, HAIRLINE, 0.68)
    names(a, y, 27.2)
    for col in (JADE, IRIS, INK, SLATE):
        for bg in ("white", MIST):
            assert contrast(col, bg) > 4.5
    for col in (JADE, IRIS, SLATE_BLUE):
        assert contrast(col, MIST) > 3
    panel(a, 101, "A", "Secondary label controls")
    panel(a, 309, "B", "Genes with two labels")
    for cx in (106, 315):
        dot(a, cx, 27.2, "D", IRIS, 6.3)
        label(a, cx + 6.4, 27.2, "Learn", 8.4, False, INK)
    dot(a, 150, 27.2, "^", JADE, 7.1)
    label(a, 157, 27.2, "Pruned", 8.4)
    interval(a, 195, 209, 27.2, 202)
    label(a, 214, 27.2, "Rewired (95%)", 8.4)
    dot(a, 363, 27.2, "s", SLATE_BLUE)
    label(a, 370, 27.2, "Mean", 8.4)
    xa = axis(
        a, 101, 293, 0.15, 0.90, [0.2, 0.4, 0.6, 0.8], "Transfer correlation in TCGA"
    )
    xb = axis(
        a, 309, 452, -0.1, 0.65, [-0.1, 0, 0.2, 0.4, 0.6], "Agreement across fits (MCC)"
    )
    label(a, 480, 27.2, "Δ MCC", 8.5, True, SLATE, "center")
    rule(a, 457, 503, 159, HAIRLINE, 0.68)
    for i, cy in enumerate(y):
        rec = values.iloc[i]
        dx = dual.iloc[i]
        assert (
            0.15 < min(rec.lo, rec.pruned, rec.learn)
            and max(rec.hi, rec.learn, rec.pruned) < 0.90
        )
        assert -0.10 < min(dx.Learn, dx.Mean) and max(dx.Learn, dx.Mean) < 0.65
        rule(a, xa(rec.pruned), xa(rec.learn), cy - 3.15, "#ABA4BD", 1.3)
        dot(a, xa(rec.learn), cy - 3.15, "D", IRIS, 6.8)
        dot(a, xa(rec.pruned), cy - 3.15, "^", JADE, 7.3)
        interval(a, xa(rec.lo), xa(rec.hi), cy + 4, xa(rec.rewired))
        # Separate only colliding markers, preserving each x coordinate.
        gap = 3.6 if abs(xb(dx.Learn) - xb(dx.Mean)) < 8 else 0
        a.plot(
            [xb(dx.Learn), xb(dx.Mean)],
            [cy - gap, cy + gap],
            color="#ACA4C0",
            lw=1.6,
            zorder=2,
        )
        dot(a, xb(dx.Learn), cy - gap, "D", IRIS, 6.8)
        dot(a, xb(dx.Mean), cy + gap, "s", SLATE_BLUE, 6.2)
        delta = dx.Learn - dx.Mean
        shade = "#EEE8F8" if delta > 0 else "#E1F3ED"
        assert contrast(IRIS if delta > 0 else JADE, shade) >= 4.5
        box(a, 457.4, cy - 8.9, 45.1, 17.8, shade)
        label(
            a, 480, cy, signed(delta), 8.7, True, IRIS if delta > 0 else JADE, "center"
        )
    export(f, "second_labels")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    differences()
    secondary()
