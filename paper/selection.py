"""Recompute the development sensitivity check without downloading video."""

import hashlib
import json
from pathlib import Path

import numpy as np


def rows(record):
    assert record["every"] == 4 and not record["parameters"]
    objects = {}
    for r in record["rows"]:
        key = r["sequence"], r["object"]
        assert key not in objects and r["scored"] == len(range(1, r["frames"] - 1, 4))
        objects[key] = 50 * (r["J"] + r["F"])
    assert (
        len(objects) == 35
        and round(float(np.mean(list(objects.values()))), 4) == record["JF"]
    )
    return objects


def rank():
    base = rows(json.loads(Path("results/kernel/development.json").read_bytes()))
    clips = np.array([s for s, _ in base])
    names = sorted(set(clips))
    assert len(names) == 18 and set(names) == set(Path("rules.txt").read_text().split())
    records = json.loads(Path("paper/results/development.json").read_bytes())
    items = {}
    for name, record in records.items():
        raw = record["program"].encode()
        assert hashlib.sha256(raw).hexdigest() == record["sha256"]
        assert len(raw) == record["bytes"]
        other = rows(record)
        assert other.keys() == base.keys()
        diffs = np.array([other[k] - v for k, v in base.items()])
        without = min(diffs[clips != s].mean() for s in names)
        wins = sum(diffs[clips == s].mean() > 0 for s in names)
        items[name] = {
            "bytes": len(raw),
            "JF": record["JF"],
            "mean_gain": round(float(diffs.mean()), 4),
            "min_leave_one_out_gain": round(float(without), 4),
            "videos_improved": int(wins),
        }
    winner = max(items, key=lambda k: items[k]["min_leave_one_out_gain"])
    return winner, items


if __name__ == "__main__":
    selected, entries = rank()
    print(json.dumps(entries, indent=2))
    print("Selected", selected)
    assert (
        Path("refine.py").read_text()
        == json.loads(Path("paper/results/development.json").read_bytes())[selected][
            "program"
        ]
    )
