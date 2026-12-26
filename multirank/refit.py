"""Refit from aggregate training observations. No external target data needed."""

from fit_edges import *
import hashlib, tempfile
import screen


def archive():
    d = get()
    names = list(dict.fromkeys(variants["support"] + variants["ranking"]))
    codes, projects = pd.factorize(d.project)
    assert d.groupby(["project", "draw"]).ngroups == 620
    np.savez_compressed(
        OUT / "training.npz",
        columns=np.array(names),
        project_index=codes.astype("u1"),
        projects=np.array(projects.tolist()),
        X=np.asfortranarray(d[names].values),
        draw=d.draw.values.astype("u1"),
        rank=d["rank"].values.astype("u2"),
        eligible=d.eligible.values.astype("u2"),
        before=d.before.values.astype("i2"),
        after=d.after.values.astype("i2"),
    )


def refit():
    with np.load(OUT / "training.npz", allow_pickle=False) as data:
        d = pd.DataFrame(data["X"], columns=data["columns"])
        for key in ["draw", "rank", "eligible", "before", "after"]:
            d[key] = data[key].astype(int)
        d["project"] = data["projects"][data["project_index"]]
    with tempfile.TemporaryDirectory(dir=WORK) as t:
        screen.WORK = Path(t)
        (Path(t) / "panels").mkdir()
        for name, g in d.groupby("project", sort=False):
            g.to_pickle(Path(t) / "panels" / (name + ".pkl"))
        result = fit()
    file = WORK / "refitted.json"
    save(result, file)
    if file.read_bytes() != (ROOT / "paircover/multirank.json").read_bytes():
        raise ValueError(
            "Fit differs from released bytes. Check platform, solver and package versions. No released file was overwritten."
        )
    print("Reproduced released weights", hashlib.sha256(file.read_bytes()).hexdigest())


if __name__ == "__main__":
    if "--archive" in sys.argv:
        archive()
    else:
        refit()
