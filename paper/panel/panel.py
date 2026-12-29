"""Verify the mask-initialized DAVIS 2017 validation panel and print its scores."""

import argparse
import ast
import csv
import hashlib
import io
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CSV = HERE / "per_object.csv"
HASHES = HERE / "sha256.json"
BASE = "https://davischallenge.org/json_data/"
METHODS = {
    "osvos": "OSVOS",
    "onavos": "OnAVOS",
    "cinm": "CINM",
    "favos": "FAVOS",
    "osmn": "OSMN",
    "osvoss": "OSVOS-S",
    "premvos": "PReMVOS",
    "rgmp": "RGMP",
    "voswl": "VOSwL",
    "agame": "AGAME",
    "feelvos": "FEELVOS",
    "mhpvos": "MHP-VOS",
    "ranet": "RANet",
    "rvos": "RVOS",
    "stm": "STM",
    "mugs": "MuG-W",
}
# See the paper references in README.md for the prompt of each variant.
EXCLUDED = {"ags", "pdb", "rvos_unsup", "siammask", "siamrcnn"}
FILES = ["global_2017.js", "global_eval_val_2017.js"] + [
    f"raw_eval/2017/{key}_davis.json" for key in METHODS
]


def _verify(name, data, hashes):
    if hashlib.sha256(data).hexdigest() != hashes[name]:
        raise ValueError(f"Unexpected SHA-256 for {name}")
    return data.decode()


def _download(path):
    return subprocess.check_output(
        ["curl", "-fsSL", "--max-time", "45", "--retry", "2", BASE + path]
    )


def _assemble(files):
    """Build the CSV from exactly the validation objects in the official manifest."""
    manifest = files["global_2017.js"]
    match = re.search(r"'val_2017'\s*:\s*(\[.*?\])", manifest)
    objects = ast.literal_eval(match[1])
    raw = files["global_eval_val_2017.js"]
    table = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
    if set(table["techniques"]) != set(METHODS) | EXCLUDED:
        raise ValueError("The DAVIS roster has changed")
    if len(set(objects)) != 61 or len(objects) != 61:
        raise ValueError("Expected exactly 61 validation objects")

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["method", "sequence", "object", "J", "F"])
    for key, label in METHODS.items():
        raw = json.loads(files[f"raw_eval/2017/{key}_davis.json"])
        if raw["id"] != key:
            raise ValueError(f"Unexpected method for {key}")
        for name in objects:
            sequence, obj = name.rsplit("_", 1)
            writer.writerow([label, sequence, obj, raw[name]["J"], raw[name]["F"]])
        for metric in ("J", "F"):
            mean = np.mean([float(raw[name][metric]) for name in objects])
            # The official means and object-level values each have four decimals.
            if abs(mean - float(table[key][metric + "mean"])) > 0.000101:
                raise ValueError(f"Official mean mismatch for {key} {metric}")
    return buf.getvalue().encode()


def fetch():
    """Download pinned source records. Write only after all checks pass."""
    hashes = json.loads(HASHES.read_text())
    with ThreadPoolExecutor(4) as pool:
        files = {
            p: _verify(p, data, hashes)
            for p, data in zip(FILES, pool.map(_download, FILES), strict=True)
        }
    data = _assemble(files)
    _verify(CSV.name, data, hashes)
    CSV.write_bytes(data)


def scores():
    """Return ordered method -> (sequence, object ID) -> [J,F] in 0–100 units."""
    text = _verify(CSV.name, CSV.read_bytes(), json.loads(HASHES.read_text()))
    panel = {label: {} for label in METHODS.values()}
    for row in csv.DictReader(io.StringIO(text)):
        method = panel[row["method"]]
        obj = row["sequence"], int(row["object"])
        value = np.array([row["J"], row["F"]], float)
        if obj in method or not np.all((0 <= value) & (value <= 1)):
            raise ValueError(f"Duplicate or invalid row {row}")
        method[obj] = 100 * value
    keys = next(iter(panel.values())).keys()
    if (
        len(keys) != 61
        or len({s for s, _ in keys}) != 30
        or any(m.keys() != keys for m in panel.values())
    ):
        raise ValueError("Panel must share all 61 objects across 30 validation videos")
    return panel


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="download the official records and rebuild the CSV",
    )
    if parser.parse_args().fetch:
        fetch()
    print(f"{'Method':<12} {'J':>9} {'F':>9} {'J&F':>9}")
    for label, data in scores().items():
        j, f = np.mean(list(data.values()), axis=0)
        print(f"{label:<12} {j:9.4f} {f:9.4f} {(j + f) / 2:9.4f}")
