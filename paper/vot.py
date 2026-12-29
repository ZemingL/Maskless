"""One-pass transfer test on 14 VOT-ST2021 clips, using DAVIS-style J&F.

Run from the repository root. The last tracker is the reference for differences.
    python paper/vot.py --check-inputs
    python paper/vot.py kernel.py refine.py --out paper/results/vot.json
    python paper/vot.py --verify paper/results/vot.json

This is a project subset with no resets, not the official VOT ranking protocol.
Images and annotations are read in memory from verified archives. The pinned
manifest contains the published relative URLs. For each video the JPEG digest
covers each JPEG's eight-byte big-endian length then its unzipped bytes, in order.
This permits changes in ZIP headers without changing the evaluated content.
"""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.parse import urljoin
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench import read_frame
from metrics import frame_scores
from report import compare

CACHE = ROOT / ".work/third-search-vot"
PIN = (ROOT / "paper/vot_inputs.json").read_bytes()
SPEC = json.loads(PIN)
SEQS = SPEC["sequences"]
LENGTHS = {s["name"]: s["length"] for s in SEQS}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def validate(path, seq, part):
    with ZipFile(path) as z:
        if z.testzip() is not None:
            raise ValueError(f"CRC failure in {path}")
        if part == "gt":
            valid = sha(z.read("groundtruth.txt")) == seq["groundtruth_sha256"]
        else:
            names = [f"{i:08d}.jpg" for i in range(1, seq["length"] + 1)]
            if sorted(n for n in z.namelist() if n.endswith(".jpg")) != names:
                raise ValueError(f"Frame list mismatch in {path}")
            h = hashlib.sha256()
            for name in names:
                data = z.read(name)
                h.update(len(data).to_bytes(8, "big"))
                h.update(data)
            valid = h.hexdigest() == seq["jpeg_series_sha256"]
        if not valid:
            raise ValueError(f"File contents differ from vot_inputs.json in {path}")


def archive(seq, part):
    return CACHE / f"{seq['name']}-{part}.zip"


def prepare(seq):
    CACHE.mkdir(parents=True, exist_ok=True)
    for part in ("gt", "rgb"):
        path = archive(seq, part)
        if path.exists():
            validate(path, seq, part)
            continue
        url = urljoin(SPEC["manifest"], seq[part])
        with TemporaryDirectory(dir=CACHE) as scratch:
            pending = Path(scratch) / path.name
            with urlopen(url, timeout=90) as response, pending.open("wb") as dest:
                copyfileobj(response, dest)
            validate(pending, seq, part)
            pending.replace(path)


def decode(line, shape):
    # VOT mask regions use (x, y) offsets and row-major runs, background first.
    if not line.startswith("m"):
        raise ValueError("Expected a VOT mask region")
    x, y, w, h, *runs = map(int, line[1:].split(","))
    if not (0 <= x <= x + w <= shape[1] and 0 <= y <= y + h <= shape[0]):
        raise ValueError("Mask region outside image")
    if sum(runs) != w * h or any(r < 0 for r in runs):
        raise ValueError("Invalid run lengths")
    region = np.repeat(np.arange(len(runs)) % 2, runs).reshape(h, w)
    a = np.zeros(shape, dtype=np.uint8)
    a[y : y + h, x : x + w] = region
    return a


def labels(seq):
    with ZipFile(archive(seq, "gt")) as z:
        lines = z.read("groundtruth.txt").decode().splitlines()
    if len(lines) != seq["length"]:
        raise ValueError(f"Annotation count mismatch for {seq['name']}")
    shape = seq["height"], seq["width"]
    for i, line in enumerate(lines):
        mask = decode(line, shape)
        if i == 0 and not mask.any():
            raise ValueError("Empty initial mask")
        yield mask


def frames(seq):
    with ZipFile(archive(seq, "rgb")) as z:
        for i in range(1, seq["length"] + 1):
            frame = read_frame(BytesIO(z.read(f"{i:08d}.jpg")))
            if frame.shape != (seq["height"], seq["width"], 3):
                raise ValueError("Frame dimensions differ from manifest")
            yield frame


def check_inputs(seq):
    prepare(seq)
    empty = 0
    for _, mask in zip(frames(seq), labels(seq), strict=True):
        empty += int(not mask.any())
    return empty


def evaluate(job):
    seq, source = job
    env = {}
    exec(compile(source, "<tracker>", "exec"), env)  # noqa: S102 - trusted repository source supplied by caller
    truth = labels(seq)
    first = next(truth)
    count = 0

    def stream():
        nonlocal count
        for frame in frames(seq):
            count += 1
            yield frame

    predictions = env["track"](stream(), first.copy())
    scores = []
    for i, (pred, target) in enumerate(zip(predictions, truth, strict=True), 1):
        if count != i + 1:
            raise ValueError(
                "Expected exactly one new frame per prediction after initialization"
            )
        if pred.shape != first.shape or pred.dtype != np.uint8 or pred.max() > 1:
            raise ValueError(
                "Expected an indexed binary prediction at source resolution"
            )
        if i < seq["length"] - 1:
            scores.append(frame_scores(target, pred, 1))
    j, f = np.mean(scores, axis=0).tolist()
    return {
        "sequence": seq["name"],
        "object": 1,
        "J": j,
        "F": f,
        "JF": (j + f) / 2,
        "frames": seq["length"],
        "scored": len(scores),
    }


def summarize(models):
    by_model = {}
    for name, record in models.items():
        src = Path(name).read_bytes()
        if (
            name != record["source"]
            or sha(src) != record["sha256"]
            or len(src) != record["bytes"]
        ):
            raise ValueError(f"Source mismatch for {name}")
        values = {}
        for r in record["rows"]:
            s = r["sequence"]
            j, f = r["J"], r["F"]
            if not (
                r["object"] == 1
                and r["frames"] == LENGTHS[s] == r["scored"] + 2
                and 0 <= j <= 1
                and 0 <= f <= 1
                and r["JF"] == (j + f) / 2
            ):
                raise ValueError(f"Invalid object record for {name} on {s}")
            values[s, 1] = 100 * np.array([j, f])
        if len(record["rows"]) != len(LENGTHS) or set(values) != {
            (s, 1) for s in LENGTHS
        }:
            raise ValueError(f"Incomplete or duplicate object records for {name}")
        by_model[name] = values
    return compare(by_model, set(LENGTHS), next(reversed(models)))


def run(paths, jobs):
    sources = {str(p): p.read_bytes() for p in paths}
    with ProcessPoolExecutor(jobs) as pool:
        list(pool.map(prepare, SEQS))
        models = {}
        for name, src in sources.items():
            rows = list(pool.map(evaluate, [(s, src) for s in SEQS]))
            models[name] = {
                "source": name,
                "sha256": sha(src),
                "bytes": len(src),
                "rows": rows,
            }
            print(f"{name}: {len(rows)} videos processed", flush=True)
    return {"inputs_sha256": sha(PIN), "models": models, "summary": summarize(models)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trackers", type=Path, nargs="*")
    p.add_argument("--jobs", type=int, default=4)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-inputs", action="store_true")
    mode.add_argument("--verify", type=Path)
    mode.add_argument("--out", type=Path)
    args = p.parse_args()
    if Path.cwd() != ROOT or args.jobs < 1:
        p.error("Run from the repository root with a positive worker count")
    if args.check_inputs:
        with ProcessPoolExecutor(args.jobs) as pool:
            empty = sum(pool.map(check_inputs, SEQS))
        print(
            f"{len(SEQS)} sequences, {sum(LENGTHS.values())} frames, {empty} empty masks"
        )
        return
    if args.verify:
        record = json.loads(args.verify.read_bytes())
        if record["inputs_sha256"] != sha(PIN) or record["summary"] != summarize(
            record["models"]
        ):
            raise ValueError("Input pin or summary mismatch")
    else:
        paths = [p.resolve().relative_to(ROOT) for p in args.trackers]
        if len(paths) < 2 or len(set(paths)) != len(paths):
            p.error(
                "Use at least two distinct source paths, with the comparison entry last"
            )
        if args.out.resolve().suffix != ".json":
            p.error("--out must point to a JSON file")
        record = run(paths, args.jobs)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record["summary"]["metrics"], indent=2))
    print(json.dumps(record["summary"]["differences"], indent=2))


if __name__ == "__main__":
    main()
