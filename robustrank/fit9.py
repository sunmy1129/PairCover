"""Context ablations trained on the same 59 studies. Keep related study families together."""

from common9 import *
from fit8 import augmented
from fit_edges import export
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from concurrent.futures import ProcessPoolExecutor

FAMILIES = [
    "CHOL Hepatic GEO_HCC",
    "KIRP Kidney Renal Allograft",
    "LGG Nigra B_Hippocampus B_Parkinson B_Huntington",
    "MESO Lung GEO_LUAD GEO_SCLC Adenocarcinoma Fibrosis",
    "READ Colorectal Colon Colitis B_Mucosa",
    "UVM Melanoma Cutaneous Skin Psoriasis B_Melanoma",
    "Prostate TGCT",
    "Bladder Urothelial",
    "Cardiac B_Ventricle Myocardium Carotid B_Coronary",
    "B_Synovium Synovium B_Spondylitis",
    "Ovary B_Cervix Placenta",
    "B_Breast Breast Metastasis",
    "Lupus B_Monocytes B_AML",
    "Islets B_Adipose Muscle",
    "PCPG SARC THYM Gastric Thyroid Nasopharynx",
]
SPECS = {"core": 25, "gene": 45, "average": 46, "mean": 54, "full": 66}


def names(key):
    return DIMS[:45] + ["mean_abs"] if key == "average" else DIMS[: SPECS[key]]


@lru_cache(maxsize=1)
def dataset():
    d = augmented()
    assert d.index.equals(pd.RangeIndex(len(d)))
    d[list(ctx.MARGINAL) + list(ctx.CONTEXT)] = np.load(OUT / "archive.npz")[
        "features"
    ].astype(float)
    groups = {p: i for i, k in enumerate(FAMILIES) for p in k.split()}
    assert set(d.project) == set(groups)
    d["fold"] = d.project.map(groups) % 5
    assert np.isfinite(d[DIMS].to_numpy()).all()
    return d


def fit(job):
    key, fold = job
    d = dataset()
    raw = d[names(key)].values
    head = np.empty_like(raw)
    for ix in d.groupby("group", sort=False).indices.values():
        head[ix] = raw[ix].T.mean(1)
    train = d.fold.values != fold
    sub = d.loc[train]
    w = len(sub) / (
        sub.project.nunique() * sub.groupby("project").project.transform("size").values
    )
    result = {"columns": names(key)}
    pred = []
    for name, x in [
        ("absolute", raw),
        ("relative", np.column_stack((raw - head, head))),
    ]:
        pars = dict(
            max_iter=55,
            learning_rate=0.09,
            max_leaf_nodes=9,
            l2_regularization=12,
            early_stopping=False,
            min_samples_leaf=100,
            random_state=4,
        )
        y = sub.label.to_numpy().astype(int)
        est = HGB(**pars)
        est.fit(x[train], y, sample_weight=w)
        result[name] = export(est)
        test = x[~train] if fold >= 0 else x[:1500]
        q = est.predict_proba(test)[:, 1]
        np.testing.assert_allclose(
            m.evaluate(test, result[name]), q, rtol=0, atol=2e-14
        )
        pred.append(q)
    if fold == -1:
        (WORK / (key + ".json")).write_text(
            json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n"
        )
    else:
        np.save(WORK / f"{key}_{fold}.npy", np.array(pred).T)
    print(key, fold, flush=True)


def oof(d, name):
    q = np.zeros((len(d), 2))
    for f in range(5):
        q[d.fold.values == f] = np.load(WORK / f"{name}_{f}.npy")
    return q


if __name__ == "__main__":
    names0 = sys.argv[1:] or list(SPECS)
    with ProcessPoolExecutor(JOBS) as pool:
        list(pool.map(fit, [(key, f) for key in names0 for f in (0, 1, 2, 3, 4, -1)]))
