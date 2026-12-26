"""Matched comparisons on identical retained sets. Only observed labels enter measure()."""

from common8 import *
from paircover import admission as adm
from export8 import KEYS
from functools import lru_cache
from itertools import product
from scipy.stats import binomtest, t

SEED = 2712398
BUDGETS = [None, 5, 10, 20]
PRIMARY = ["hits", "hits_vs_matched31", "shortfall", "shortfall_vs_matched31"]
SHADOWS = [n for n in KEYS if n.startswith("shadow")]


@lru_cache(maxsize=1)
def models():
    return {**adm.load(), **json.loads((HERE / "ablations.json").read_text())}


def predict(F, E, seed):
    fits = models()
    r, c = [F[:, m.NAMES.index(s)] for s in ("ridge", "constant")]
    top = np.argsort(-r, kind="stable")[:100]
    old = np.isin(np.arange(len(r)), top)
    q = {}
    for name, fit in fits.items():
        e = E
        if name in SHADOWS:
            rng = np.random.default_rng(int(name[6:]) + seed)
            e = E.copy()
            for subset in [np.flatnonzero(old), np.flatnonzero(~old)]:
                e[subset] = E[rng.permutation(subset)]
        q[name] = adm.estimates(F, e, fit)
    legacy = m.heads(F, m.load()["support"])
    prev = m.heads(F, budget.load())
    q["matched31"] = np.mean(legacy, axis=0)
    q["matched45"] = np.mean(prev, axis=0)
    return r, c, q, prev


def variants(r, c, q, prev, k=None):
    core = adm.decide(r, c, q["original"], q["extended"], k)
    z = core["old"]
    ridge = core["ridge"]
    k = core["k"]

    def order(inside, outside, mix=False):
        a = m.order(q[inside], c)
        b = m.order(q[outside], c) if mix else q[outside]
        return matched.constrained_order(np.where(z, a, b), ridge, k)

    modes = {
        "simple": (core["simple"], "original"),
        "admission": (core["idx"], "extended"),
        "fixed": (core["anchor"], None),
        "retain_only": (order("extended", "original"), "original"),
        "both": (order("extended", "extended"), "extended"),
    }
    modes["matched59"] = (order("original", "original", True), "original")
    modes["augmented_mix"] = (order("original", "extended", True), "extended")
    for key in KEYS:
        if key in q:
            modes[key] = (order("original", key), key)
    if prev is not None:
        for key in ("matched31", "matched45"):
            modes[key] = (order(key, key, True), key)
        modes["previous"] = (budget.scores(r, c, *prev, k)["idx"], "matched45")
        modes["ridge_order"] = (matched.constrained_order(r, ridge, k), None)
        modes["old_keep_base"] = (order("matched31", "original"), "original")
        modes["old_keep_new"] = (order("matched31", "extended"), "extended")
    return core, modes


def measure(context, ranks, n, r, c, q, prev, k):
    core, modes = variants(r, c, q, prev, k)
    z = core["old"]
    top = core["ridge"]
    a = core["simple"]
    count = core["k"]
    y = ranks <= n // 20
    strict = ranks <= n // 100
    h0 = int(y[top].sum())
    ref = np.isin(np.arange(len(z)), a)
    rows = []
    for model, (idx, key) in modes.items():
        assert len(set(idx)) == 100 and (~z[idx]).sum() == count
        if model in ["admission", *KEYS]:
            assert set(idx[z[idx]]) == set(a[z[a]])
        h = int(y[idx].sum())
        assert abs(h0 - h) <= count
        lost = ref.copy()
        lost[idx] = False
        gained = idx[~ref[idx]]
        assert h - y[a].sum() == y[gained].sum() - y[lost].sum()
        row = dict(
            **context,
            budget="natural" if k is None else str(k),
            model=model,
            quota=count,
            eligible=n,
            candidates=len(r),
            ridge_hits=h0,
            hits=h,
            strict=int(strict[idx].sum()),
            shortfall=max(0, h0 - h),
            below=int(h < h0),
            retained=int(y[idx[z[idx]]].sum()),
            new_hits=int(y[idx[~z[idx]]].sum()),
            changed=len(gained),
            added_hits=int(y[gained].sum()),
            lost_hits=int(y[lost].sum()),
            brier=np.mean((q[key][~z] - y[~z]) ** 2) if key else np.nan,
        )
        rows.append(row)
    assert rows[0]["hits"] + rows[4]["hits"] == rows[1]["hits"] + rows[3]["hits"]
    return rows, core, modes


def grouped(d):
    def agg(frame, group):
        cols = [
            n
            for n in frame.columns
            if n not in ("draw", "project", "direction", "block", "model", "budget")
        ]
        return frame.groupby(group + ["budget", "model"], sort=True, as_index=False)[
            cols
        ].mean()

    directions = agg(d, ["block", "project", "direction"])
    studies = agg(directions, ["block", "project"])
    blocks = agg(studies, ["block"])
    means = agg(blocks, [])
    tab = blocks[blocks.budget == "natural"]

    def pivot(k):
        return tab.pivot(index="block", columns="model", values=k)

    h = pivot("hits")
    s = pivot("shortfall")
    b = pivot("brier")
    vals = dict(
        hits=h.admission - h.simple,
        shortfall=s.simple - s.admission,
        brier=b.simple - b.admission,
    )
    for name in [
        "matched31",
        "matched45",
        "matched59",
        "augmented_mix",
        "previous",
        "fixed",
        "both",
        "source",
        "bank",
        "level",
        "spread",
        "marginal",
    ]:
        if name not in h:
            continue
        vals["hits_vs_" + name] = h.admission - h[name]
        vals["shortfall_vs_" + name] = s[name] - s.admission
    if "matched31" in h:
        vals["shadow"] = h.admission - h[SHADOWS].mean(axis=1)
        vals["old_keep"] = h.old_keep_new - h.old_keep_base
        np.testing.assert_allclose(vals["hits"], vals["old_keep"], atol=1e-10)
    v = pd.DataFrame(vals)
    return dict(
        directions=directions,
        studies=studies,
        blocks=blocks,
        means=means,
        effects=v.reset_index(),
    )


def stat(v, confirm=False):
    v = np.asarray(v)
    n = len(v)
    eps = 1e-10
    half = t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
    pos = int(np.sum(v > eps))
    neg = int(np.sum(v < -eps))
    fields = dict(
        n=n,
        mean=v.mean(),
        lower=v.mean() - half,
        upper=v.mean() + half,
        positive=pos,
        tied=n - pos - neg,
        negative=neg,
        omit_min=(v.sum() - v.max()) / (n - 1),
        omit_max=(v.sum() - v.min()) / (n - 1),
    )
    if confirm:
        flips = np.array(list(product([1, -1], repeat=n))) @ v
        right = int(np.sum(flips >= v.sum() - eps))
        fields.update(
            right=right,
            total=len(flips),
            one_sided=right / len(flips),
            two_sided=np.mean(abs(flips) >= abs(v.sum()) - eps),
            sign_only=(
                binomtest(pos, pos + neg, 0.5, alternative="greater").pvalue
                if pos + neg
                else 1.0
            ),
        )
    return fields


def tests(effects, external=True):
    rows = []
    keys = [k for k in effects.columns if k != "block"]
    gate = True
    running = 0.0
    for name in [k for k in PRIMARY if k in keys] + [
        k for k in keys if k not in PRIMARY
    ]:
        v = stat(effects[name], external)
        if external:
            if name in PRIMARY:
                running = max(running, v["one_sided"])
                v["stage"] = PRIMARY.index(name) + 1
                v["adjusted"] = running
                v["status"] = (
                    ("passed" if v["one_sided"] <= 0.025 else "failed")
                    if gate
                    else "not reached"
                )
                gate = gate and v["one_sided"] <= 0.025
            else:
                v["status"] = "descriptive"
        rows.append(dict(endpoint=name, **v))
    return pd.DataFrame(rows)


def write_tables(name, tables):
    for key, d in tables.items():
        tag = key in ["panels", "lists"]
        file = OUT / (name + key + (".csv.gz" if tag else ".csv"))
        d.to_csv(
            file,
            index=False,
            float_format="%.14g",
            compression=dict(method="gzip", mtime=0) if tag else None,
        )
