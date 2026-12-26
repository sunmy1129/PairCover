from common8 import *

KEYS = [
    "level",
    "spread",
    "bank",
    "marginal",
    "source",
    "shadow703",
    "shadow709",
    "shadow719",
]


def get(names):
    return {n: json.loads((WORK / (n + ".json")).read_text()) for n in names}


if __name__ == "__main__":
    for path, names in [
        (ROOT / "paircover/admission.json", ["original", "extended"]),
        (HERE / "ablations.json", KEYS),
    ]:
        obj = get(names)
        if "--write" in sys.argv:
            path.write_text(
                json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n"
            )
        assert obj == json.loads(path.read_text())
        print("Verified", path.name, len(names))
