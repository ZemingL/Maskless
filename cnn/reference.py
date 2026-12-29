"""Recompute DAVIS 2017 validation CNN references from the benchmark's object scores."""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / ".work" / "cnn"
BASE = "https://davischallenge.org/json_data/"
METHODS = ("OSMN", "OSVOS", "OnAVOS", "RGMP", "STM")
PILOT = {"blackswan", "bmx-trees", "libby"}


def source(remote, local, hashes):
    path = CACHE / local
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        data = subprocess.check_output(
            ["curl", "-fsSL", "--max-time", "45", "--retry", "2", BASE + remote])
        path.write_bytes(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != hashes[remote]:
        raise ValueError(f"Source changed: {BASE + remote}")
    return data.decode()


def fetch_scores():
    hashes = json.loads((HERE / "sha256.json").read_text())
    script = source("global_2017.js", "global_2017.js", hashes)
    keys = ast.literal_eval(re.search(r"'val_2017'\s*:\s*(\[.*?\])", script)[1])
    global_js = source("global_eval_val_2017.js", "global_eval_val_2017.js", hashes)
    official = json.loads(global_js[global_js.index("{"):global_js.rindex("}") + 1])
    rows = []
    for method in METHODS:
        name = method.lower()
        scores = json.loads(source(f"raw_eval/2017/{name}_davis.json", name + ".json", hashes))
        if scores["id"] != name:
            raise ValueError(f"Unexpected method {scores['id']}")
        for key in keys:
            seq, obj = key.rsplit("_", 1)
            values = scores[key]
            rows.append((method, seq, int(obj), values["J"], values["F"]))
        for i, metric in ((3, "Jmean"), (4, "Fmean")):
            mean = statistics.mean(float(r[i]) for r in rows if r[0] == method)
            if abs(mean - float(official[name][metric])) > .000101:
                raise ValueError(f"Official mean mismatch for {method} {metric}")
    return rows


def summarize(rows):
    subsets = {}
    for split, size, count in (("val30", 30, 61), ("heldout27", 27, 57)):
        subsets[split] = {}
        for method in METHODS:
            group = [r for r in rows if r[0] == method and (size == 30 or r[1] not in PILOT)]
            keys = {(r[1], int(r[2])) for r in group}
            if len(group) != count or len(keys) != count or len({r[1] for r in group}) != size:
                raise ValueError(f"Unexpected object set for {method} {split}")
            j, f = (100 * statistics.mean(float(r[k]) for r in group) for k in (3, 4))
            subsets[split][method] = dict(J=round(j, 4), F=round(f, 4), JF=round((j + f) / 2, 4))
    return subsets


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true",
                        help="verify the official tables and regenerate the local CSV")
    args = parser.parse_args()
    csv_path = HERE / "per_object.csv"
    if args.fetch:
        table = fetch_scores()
        with csv_path.open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(("method", "sequence", "object", "J", "F"))
            writer.writerows(table)
    with csv_path.open(newline="") as f:
        reader = csv.reader(f)
        next(reader)
        summary = summarize(list(reader))
    out = json.dumps(summary, indent=2) + "\n"
    (HERE / "summary.json").write_text(out)
    print(out, end="")
