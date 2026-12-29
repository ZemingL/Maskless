"""Audit the preprint's matched panel, transfer results and frozen tracker."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import vot
from analyze import unpack
from panel.panel import scores

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from report import compare, load, published, read, videos


def check_freeze():
    for line in Path("paper/freeze.sha256").read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name


def stats(rows, names, entry):
    info = compare(rows, names, entry)
    info["video_mean"] = {
        k: round(
            float(
                np.mean(
                    [
                        np.mean([v for key, v in x.items() if key[0] == s])
                        for s in sorted(names)
                    ]
                )
            ),
            4,
        )
        for k, x in rows.items()
    }
    return {k: v for k, v in info.items() if k != "per_video"}


def comparison():
    check_freeze()
    panel = scores()
    for name, data in published().items():
        assert data.keys() == panel[name].keys()
        assert all(np.array_equal(v, panel[name][k]) for k, v in data.items())
    a, b = Path("kernel.py").read_bytes(), Path("refine.py").read_bytes()
    val = videos("validation")
    pilot = videos("rules")
    assert len(val) == 30 and len(pilot) == 18 and len(val & pilot) == 3
    original = load("kernel", val)
    refined = unpack("paper/results/validation.json", b, original)
    matches = {"Core": original, "Refined": refined, **panel}
    assert len(original) == 61
    results = {
        "validation": stats(matches, val, "Refined"),
        "excluding_pilot": stats(matches, val - pilot, "Refined"),
    }
    transfer = unpack("results/kernel/transfer.json", a)
    updated = unpack("paper/results/segtrack.json", b, transfer)
    assert len(transfer) == 24 and len({s for s, _ in transfer}) == 14
    results["segtrack"] = stats(
        {"Core": transfer, "Refined": updated}, {s for s, _ in transfer}, "Refined"
    )
    data = read("paper/results/vot.json")
    assert data["inputs_sha256"] == vot.sha(vot.PIN)
    assert list(data["models"]) == ["kernel.py", "refine.py"]
    assert data["summary"] == vot.summarize(data["models"])
    results["vot"] = {k: v for k, v in data["summary"].items() if k != "per_video"}
    return results


if __name__ == "__main__":
    if Path.cwd() != ROOT:
        raise SystemExit("Run from the repository root")
    print(json.dumps(comparison(), indent=2))
