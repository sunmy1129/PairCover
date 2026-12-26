"""Release checks for a fresh extraction. Set thread limits before launching this script."""

from common9 import *
from paircover import context_rank as cr
import subprocess, tempfile


def verify_fits():
    for name, fit in cr.load().items():
        assert json.loads((WORK / (name + ".json")).read_text()) == fit
    print("All five refits equal the released tree specifications.")


def verify_cli():
    with np.load(OUT / "new.npz", allow_pickle=False) as archive:
        x = {
            field: archive[field]
            for field in ["offsets", "pool", "features", "fixed", "genes"]
        }
        chosen = archive["chosen"]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        for i in range(len(chosen)):
            ix = slice(*x["offsets"][i : i + 2])
            out = cr.select(x["features"][ix], x["fixed"][ix], x["pool"][ix])
            np.testing.assert_array_equal(chosen[i], out["chosen"])
            assert np.count_nonzero(~np.isin(chosen[i], out["baseline"])) == out["k"]
        subset = {
            k: v[: x["offsets"][1]]
            for k, v in x.items()
            if k not in ("genes", "offsets")
        }
        np.savez_compressed(
            path / "blind.npz", **subset, genes=x["genes"][:1], offsets=x["offsets"][:2]
        )
        old = sys.argv
        try:
            sys.argv = [
                "paircover-context",
                str(path / "blind.npz"),
                "--out",
                str(path / "list.csv"),
            ]
            cr.main()
            frame = pd.read_csv(path / "list.csv", keep_default_na=False)
            np.testing.assert_array_equal(frame.pair_index.values, chosen[0])
            np.testing.assert_array_equal(
                frame.gene_1.values, x["genes"][0, ctx.I[chosen[0]]]
            )
        finally:
            sys.argv = old
        print(
            len(chosen),
            "shortlists regenerated without outcome arrays. CLI agrees on a label-free file.",
        )


if __name__ == "__main__":
    if "--fits" in sys.argv:
        verify_fits()
    else:
        for name in ["replay9", "audit9", "controls9", "example9"]:
            subprocess.run([sys.executable, str(BASE / (name + ".py"))], check=True)
        verify_cli()
