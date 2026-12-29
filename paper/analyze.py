"""Rebuild the manuscript tables and check the source hashes, offline."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from ablations import CHANGES, ROOT, variant

sys.path.insert(0, str(ROOT))
from report import compare, load, published, read, videos


def unpack(path, source, reference=None):
    obj = read(path)
    assert hashlib.sha256(source).hexdigest() == obj["sha256"]
    assert len(source) == obj["bytes"]
    assert obj.get("stride", 1) == obj.get("every", 1) == 1
    assert not obj.get("parameters")
    rows = {}
    for r in obj["rows"]:
        k = (r["sequence"], r["object"])
        assert k not in rows and r["scored"] == r["frames"] - 2
        rows[k] = 100 * np.array([r["J"], r["F"]])
    if reference is not None:
        assert rows.keys() == reference.keys()
    assert round(np.mean(list(rows.values())).item(), 4) == obj["JF"]
    return rows


def datasets():
    davis = load("kernel", videos("validation"))
    transfer = unpack("results/kernel/transfer.json", Path("kernel.py").read_bytes())
    assert len(davis) == 61 and len(transfer) == 24
    for name, data, prefix in [
        ("DAVIS", davis, ""),
        ("SegTrack", transfer, "transfer-"),
    ]:
        series = {"Maskless": data}
        for key in CHANGES:
            series[key] = unpack(
                f"paper/results/{prefix}{key}.json", variant(key).encode(), data
            )
        yield name, series


def video_rows(refined=False):
    data = load("kernel", videos("validation"))
    if refined:
        data = unpack(
            "paper/results/validation.json", Path("refine.py").read_bytes(), data
        )
    osmn = published()["OSMN"]
    assert osmn.keys() == data.keys()
    counts = Counter(s for s, _ in data)
    return [
        (
            s,
            n,
            *(
                float(np.mean([v for (name, _), v in method.items() if name == s]))
                for method in (data, osmn)
            ),
        )
        for s, n in sorted(counts.items())
    ]


def stratify(refined=False):
    rows = video_rows(refined)

    def group(subset, equal=False):
        x, y = np.average(
            [[a, b] for _, _, a, b in subset],
            axis=0,
            weights=None if equal else [n for _, n, _, _ in subset],
        )
        return {
            "videos": len(subset),
            "objects": sum(n for _, n, _, _ in subset),
            "Maskless": round(float(x), 4),
            "OSMN": round(float(y), 4),
            "delta": round(float(x - y), 4),
        }

    return {
        **{
            str(c): group([r for r in rows if r[1] == c])
            for c in sorted({r[1] for r in rows})
        },
        "multiple": group([r for r in rows if r[1] > 1]),
        "objects": group(rows),
        "videos": group(rows, True),
        "gold-fish": group([r for r in rows if r[0] == "gold-fish"]),
        "without_goldfish": group([r for r in rows if r[0] != "gold-fish"]),
    }


def main():
    if Path.cwd() != ROOT:
        raise SystemExit("Run from the repository root")
    result = {"by_object_count": stratify(), "refined_by_object_count": stratify(True)}
    for name, methods in datasets():
        seqs = {s for s, _ in methods["Maskless"]}
        stats = compare(methods, seqs, "Maskless")
        result[name] = {k: v for k, v in stats.items() if k != "per_video"}
        if name == "DAVIS":
            result["dogs-jump"] = {
                k: v["dogs-jump"] for k, v in stats["per_video"].items()
            }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
