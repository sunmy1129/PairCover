"""Pair-wise memory-bounded intake. The panel cache contains no target correlations."""

from common9 import *
import gzip, hashlib, subprocess
from screen8 import history, cohorts, refs, maps_for_inputs
from screen_follow import PAIRS as used_repl
import screen8, screen_follow

SITES = [
    ("CA1", "CA1", "28146", "570", "29378", "6947"),
    ("Uveal", "Uveal", "27831", "570", "84976", "10558"),
    ("Peritumour", "Liver", "40873", "570", "39791", "10558"),
    ("Adenocarcinoma", "Adenocarcinoma", "27716", "570", "32665", "6102"),
    ("Mammary", "Mammary", "29431", "570", "43365", "570"),
    ("FattyLiver", "Liver", "49541", "570", "66676", "6244"),
    ("Cortex", "Cortex", "21138", "570", "21935", "570"),
    ("Psoriasis", "Psoriasis", "30999", "570", "13355", "570"),
    ("Glial", "Glial", "15824", "570", "52009", "6480"),
    ("Melanoma", "Melanoma", "53118", "6884", "65904", "10558"),
    ("Lung", "Lung", "15197", "6480", "113439", "6244"),
    ("Endometrium", "Endometrium", "4888", "570", "120103", "6480"),
    ("Graft", "Graft", "30718", "570", "22459", "570"),
    ("Mucosa", "Mucosa", "4183", "570", "47908", "570"),
]
DATA = WORK / "data"
DATA.mkdir(exist_ok=True)
SEED = 947621
DRAWS = 20


def keep(n, source, attrs):
    return {
        "29378": source == "hippocampus - CA1",
        "39791": source == "HCC non-tumor",
        "32665": source == "adenocarcinoma",
        "29431": source.startswith("Tumor tissue"),
        "30999": source == "skin biopsy, LS",
        "13355": "involved skin from cases" in attrs,
        "15824": source == "brain tumor tissue",
        "65904": "tissue: Lymph node" in attrs,
        "30718": source != "nephrectomy",
    }.get(n, True)


def url(n):
    z = "GSE" + n
    return f"https://ftp.ncbi.nlm.nih.gov/geo/series/{z[:-3]}nnn/{z}/matrix/{z}_series_matrix.txt.gz"


def signature(f):
    with f.open("rb") as h:
        return dict(
            sha256=hashlib.file_digest(h, "sha256").hexdigest(), size=f.stat().st_size
        )


@lru_cache(maxsize=1)
def maps():
    return maps_for_inputs()


def matrix(n, p):
    path = DATA / (n + ".gz")
    raw, label, sources, attr = cohorts.read(path)
    assert label == "GPL" + p, (n, label, p)
    ids = set(map(history.code, raw.columns))
    assert len(ids) == len(raw.columns)
    sub = raw.loc[
        :, [keep(n, v, [a[i] for a in attr]) for i, v in enumerate(sources)]
    ].astype(float)
    fp = set(history.raw_profiles(sub.copy()))
    if sub.shape[1] < 20 or sub.dropna().empty:
        raise ValueError("insufficient usable expression profiles")
    if len(fp) != sub.shape[1]:
        raise ValueError("duplicate raw expression")
    x, kind = history.clean(sub, p, maps())
    x = x.loc[x.index.isin(refs()[0].index)].sort_index()
    if len(set(cohorts.profiles(x))) != sub.shape[1]:
        raise ValueError("duplicate mapped expression")
    return x, kind, ids, fp


def prepare(i, past):
    site, block, a, pa, b, pb = SITES[i]
    series, gsm, hashes = past
    row = dict(
        site=site,
        block=block,
        first="GSE" + a,
        second="GSE" + b,
        platform_a="GPL" + pa,
        platform_b="GPL" + pb,
        seed=SEED + 2 * i,
    )
    xx = []
    seen = set()
    fp = set()
    for side, n, p in [("a", a, pa), ("b", b, pb)]:
        if "GSE" + n in series:
            raise ValueError("accession overlap")
        x, tr, ids, hash0 = matrix(n, p)
        if ids & (gsm | seen):
            raise ValueError("sample ID overlap")
        if hash0 & (hashes | fp):
            raise ValueError("raw profile overlap")
        row["n_" + side] = x.shape[1]
        row["genes_" + side] = len(x)
        row["pre_" + side] = tr
        seen.update(ids)
        fp.update(hash0)
        xx.append(x)
    row["shared"] = len(xx[0].index.intersection(xx[1].index))
    if row["shared"] <= 1000:
        raise ValueError("insufficient shared genes")
    # Cache the union of all selected genes from both directions, preserving original row order.
    keep_genes = set()
    draws = []
    for d, x in enumerate(xx):
        rng = np.random.default_rng(row["seed"] + d)
        samples = np.array([rng.permutation(x.shape[1])[:20] for j in range(DRAWS)])
        draws.append(samples)
        for ix in samples:
            genes = x.index[np.argsort(-x.values[:, ix].var(1), kind="stable")[:300]]
            keep_genes.update(genes)
            if genes.isin(xx[1 - d].index).sum() < 64:
                raise ValueError("fewer than 2000 measurable pairs")
    for d, x in enumerate(xx):
        s = x.loc[x.index.isin(keep_genes)]
        np.savez_compressed(
            WORK / (site + "_" + str(d) + ".npz"),
            genes=np.array(s.index.tolist()),
            X=s.values,
            samples=draws[d],
        )
    series.update(["GSE" + a, "GSE" + b])
    gsm.update(seen)
    hashes.update(fp)
    return row


def fetch(n, v):
    f = DATA / (n + ".gz")
    if not f.exists() and "--download" in sys.argv:
        tmp = f.with_suffix(".part")
        with tmp.open("wb") as fp:
            for start in range(0, v["size"], 1000000):
                stop = min(start + 1000000, v["size"])
                data = subprocess.check_output(
                    ["curl", "-fsSL", "--retry", "5", "-r", f"{start}-{stop-1}", url(n)]
                )
                if len(data) != stop - start:
                    raise ValueError("download length")
                fp.write(data)
        assert signature(tmp) == v
        tmp.replace(f)
    assert signature(f) == v


if __name__ == "__main__":
    old = screen8.inventory()
    for t in screen8.PAIRS:
        screen8.screen(t, maps(), old, save=False)
    screen_follow.screen(used_repl, maps(), old, save=False)
    spec = json.loads((BASE / "inputs.json").read_text())
    table = []
    for i, t in enumerate(SITES):
        if t[0] in spec["unavailable"]:
            continue
        for n in (t[2], t[4]):
            fetch(n, spec["files"][n])
        try:
            row = prepare(i, old)
        except ValueError as e:
            assert str(e) == spec["excluded"][t[0]]
        else:
            table.append(row)
    pd.testing.assert_frame_equal(pd.DataFrame(table), pd.read_csv(OUT / "sites.csv"))
