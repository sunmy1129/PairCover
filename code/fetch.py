"""Fetch reported public snapshots, including only the platform table prefix of GPL13667."""

import sys, subprocess, json, time, tempfile
from pathlib import Path
from reference import digest


def manifest():
    def read(name):
        return json.loads(Path("code", name + ".json").read_text())

    table = read("resources")
    for section in ["history", "downloads"]:
        for k, r in read(section).items():
            table[k + ".txt.gz"] = r
    return table


def get(dest, r):
    if dest.exists():
        if digest(dest) != r["sha256"]:
            raise ValueError("Changed input " + str(dest))
        return
    p = dest.with_name(dest.name + ".partial")
    total = r["size"]
    for _ in range(100):
        n = p.stat().st_size if p.exists() else 0
        if n == total:
            break
        if n > total:
            raise ValueError("Unexpected byte count " + str(p))
        length = min(4000000, total - n)
        args = [
            "curl",
            "-fsSL",
            "--max-time",
            "240",
            "--connect-timeout",
            "18",
            "--max-filesize",
            str(total),
            "-r",
            f"{n}-{n + length - 1}",
            r["url"],
        ]
        t = subprocess.run(args, stdout=subprocess.PIPE)
        if len(t.stdout) == total:
            p.write_bytes(t.stdout)
            break
        if 0 < len(t.stdout) <= length:
            with p.open("ab") as f:
                f.write(t.stdout)
        else:
            time.sleep(2)
    if not p.exists() or digest(p) != r["sha256"]:
        raise ValueError("Snapshot unavailable or changed " + str(dest))
    p.replace(dest)


if __name__ == "__main__":
    raw = Path(sys.argv[1]) / "inputs"
    raw.mkdir(parents=True, exist_ok=True)
    for key, info in manifest().items():
        get(raw / key, info)
        print("verified", key, flush=True)
