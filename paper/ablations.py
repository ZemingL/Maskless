"""Three single-change interventions on the frozen tracker, no retuning.

From the project root after preparing DAVIS: python paper/ablations.py
Use --variants-only to inspect the exact sources without running inference.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench import evaluate, split
from transfer import run

CHANGES = {
    # Collapse the normalized offset distribution after the neighborhood update.
    # Both reductions of Z then use the same one-hot assignment.
    "hard": (
        "   Z=moveaxis",
        "   B=float32(B.argmax(0)==arange(len(B))[:,None,None])\n   Z=moveaxis",
    ),
    # Set the object-level compatibility factor to one.
    "local": ("*L**.75", ""),
    # Keep the appearance histograms fixed at frame zero.
    "fixed": (";H=.8*H+.2*h(k);E=.8*E+.2*h(j)", ""),
}


def variant(key):
    source = (ROOT / "kernel.py").read_bytes()
    assert (
        hashlib.sha256(source).hexdigest()
        == "82348e370550e827d077b2b2880da5f21c9e2e419c01fdd1c55530bcc9867387"
    )
    old, new = CHANGES[key]
    assert source.decode().count(old) == 1
    return source.decode().replace(old, new)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants-only", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--dataset", choices=("davis", "segtrack"), default="davis")
    args = parser.parse_args()
    if Path.cwd() != ROOT:
        parser.error("Run from the repository root")
    out = Path("paper/results")
    out.mkdir(parents=True, exist_ok=True)
    scratch = Path(".work/paper")
    scratch.mkdir(parents=True, exist_ok=True)
    for key in CHANGES:
        path = scratch / (key + ".py")
        path.write_text(variant(key))
        print(path, flush=True)
        if args.variants_only:
            continue
        if args.dataset == "segtrack":
            result = run(str(path), args.jobs, 1, None)
            print(key, result["JF"], flush=True)
            (out / ("transfer-" + key + ".json")).write_text(
                json.dumps(result, indent=2) + "\n"
            )
            continue
        result = evaluate(str(path), {}, split("validation"), workers=args.jobs)
        for row in result["rows"]:
            row.pop("elapsed")
        (out / (key + ".json")).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
