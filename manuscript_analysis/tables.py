"""Rebuild manuscript tables from frozen result exports in data/ (standard library only)."""

from pathlib import Path
from statistics import mean
import csv, json, math
from itertools import product

root = Path(__file__).resolve().parent
data = root / "data"


def read(name):
    with (data / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def index(name):
    return {r["organ"]: r for r in read(name)}


def value(x):
    return ("$-" + f"{-x:.4f}" + "$") if x < 0 else f"{x:.4f}"


def rows(name, items):
    (root / ("tab-" + name + ".tex")).write_text(
        "".join(
            (
                r"\midrule" + "\n"
                if row == []
                else " & ".join(map(str, row)) + r"\\" + "\n"
            )
            for row in items
        )
    )


def acc(g):
    return (
        r"\href{https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc="
        + g
        + "}{"
        + g
        + "}"
    )


def cite(g):
    return r"\citealp{" + g.lower() + "}"


t = index("targets")
a = index("additional")
sources = json.loads((data / "design.json").read_text())["pairs"]
assert sum(int(r["participants"]) for r in t.values()) == 2724
assert sum(int(r["participants"]) for r in a.values()) == 835


def source_line(g, s, n, r):
    assert int(r["participants"]) == int(r["primary"]) + int(r["metastatic"])
    return (
        acc(s),
        n,
        r["target"],
        r["primary"],
        r["metastatic"],
        r["mapped_300"],
        cite(s),
    )


rows(
    "cohorts",
    [source_line(g, s, n, t[g]) for g, s, _, n, _ in sources]
    + [[]]
    + [source_line(g, r["source"], r["source_n"], r) for g, r in a.items()],
)
x = index("transfer_300")
y = index("refit_mcc")
z = index("transfer_1000")
controls = ["Hard", "Mean", "best3"]


du = index("refit_dual_mcc")
sums = read("transfer_summary") + read("refit_summary")
cis = {r["comparison"]: r for r in read("conditional") if r["organ"] == "macro6"}
summary = []
names = dict(Hard="Hard", Mean="Mean", best3="W3", bestAll="W+")
for k, d, desc in [
    ("300", x, "Transfer, 300"),
    ("mcc", y, "Pair MCC, 300"),
    ("1000", z, "Transfer, 1000"),
]:
    if summary:
        summary.append([])
    for c in controls + ([] if k == "mcc" else ["bestAll"]):
        r = next(r for r in sums if r["endpoint"] == k and r["against"] == c)
        diff = [float(d[g]["Learn"]) - float(d[g][c]) for g in t]
        assert math.isclose(mean(diff), float(r["delta"]), abs_tol=1e-12)
        assert int(r["wins"]) == sum(v > 0 for v in diff)
        p = (
            sum(
                abs(sum(b * v for b, v in zip(bits, diff))) >= abs(sum(diff)) - 1e-12
                for bits in product([-1, 1], repeat=6)
            )
            / 64
        )
        assert math.isclose(p, float(r["sign_flip"]))
        ci = (
            "[" + ", ".join(value(float(cis[c][u])) for u in ("lo", "hi")) + "]"
            if k == "300"
            else "---"
        )
        summary.append(
            (
                desc if c == "Hard" else "",
                names[c],
                value(float(r["learn"])),
                value(float(r["control"])),
                value(mean(diff)),
                r["wins"] + "/6",
                f"{p:.5f}",
                ci,
            )
        )
rows("summary", summary)
extra = read("followup_scores")


def later(g, k, c):
    if c == "best3":
        return max(later(g, k, u) for u in ("signed", "unsigned", "bicor"))
    return float(next(r for r in extra if r["organ"] == g and r["method"] == c)[k])


q = [
    ("transfer", "Learn"),
    ("transfer", "best3"),
    ("mcc", "Learn"),
    ("mcc", "Bag"),
    ("mcc", "best3"),
]
rows(
    "later",
    [(r["target"], *(value(later(g, k, c)) for k, c in q)) for g, r in a.items()]
    + [[], ("Avg.", *(value(mean(later(g, k, c) for g in a)) for k, c in q))],
)
for r in read("families"):
    if r["method"] == "bestAll":
        assert int(r["total"]) == (15 if r["size"] == "300" else 11)
        assert (int(r["valid"]) < int(r["total"])) == (
            r["organ"] == "gastric" and r["size"] == "300"
        )
print(
    "Checked participant counts, all 11 contrasts, sign flips and valid family sizes."
)


def balanced(block):
    v = [tuple([k] + [value(float(v)) for v in row]) for k, row in block]
    v.extend(
        [
            [],
            (
                "Avg.",
                *(
                    value(mean(float(row[j]) for _, row in block))
                    for j in range(len(block[0][1]))
                ),
            ),
        ]
    )
    return v


rows(
    "primary",
    balanced(
        [
            (
                r["target"],
                [x[g][k] for k in ["Learn", "Hard", "Mean", "best3", "bestAll"]]
                + [y[g][k] for k in ["Learn", "Hard", "Mean", "best3"]]
                + [du[g]["Learn"]],
            )
            for g, r in t.items()
        ]
    ),
)
coverage = []
for label, k in [("Mapped", "all"), ("Three fits", "core"), ("Six fits", "six")]:
    pop = [i for i in read("common") if i["subset"] == k]
    assert len(pop) == 6

    def avg(q):
        return mean(float(r[q]) for r in pop)

    assert math.isclose(
        avg("Learn") - avg("Hard"),
        avg("Hard_density") + avg("Hard_contrast"),
        abs_tol=1e-10,
    )
    counts = [int(r["genes"]) for r in pop]
    coverage.append(
        [
            label,
            f"{min(counts)}--{max(counts)}",
            *(value(avg(q)) for q in ["Learn", "Hard", "Mean", "W3"]),
            *(
                str(sum(float(r["Learn"]) > float(r[q]) for r in pop)) + "/6"
                for q in ["Hard", "Mean", "W3"]
            ),
            value(avg("Hard_density")),
            value(avg("Hard_contrast")),
        ]
    )
rows("covered", coverage)
filter_rows = read("filter_effects")


def fm(q):
    return mean(float(r[q]) for r in filter_rows)


for k in ["Learn", "signed"]:
    assert math.isclose(
        fm(k + "_top") - fm(k + "_random"), fm("selection_" + k.lower())
    )
assert math.isclose(fm("method_top") - fm("method_random"), fm("interaction"))
assert all(float(r["hard"]) == float(r["continued"]) for r in read("release"))
print("Validated coverage split, GEO panel contrasts and Hard continuation.")
