"""Audit VOT initial size and sequence influence. Only first masks are read."""

from statistics import mean, median

import vot

from report import read

if __name__ == "__main__":
    record = read("paper/results/vot.json")
    values = vot.summarize(record["models"])["per_video"]
    sizes = {}
    gains = {}
    for seq in vot.SEQS:
        name = seq["name"]
        vot.prepare(seq)
        sizes[name] = 100 * float(next(vot.labels(seq)).mean())
        gains[name] = values["refine.py"][name] - values["kernel.py"][name]
        print(f"{name:15s}  {sizes[name]:.3f}%  {gains[name]:+.3f} J&F")
    print(
        f"Initial area, median {median(sizes.values()):.3f}%, below 1% on {sum(x < 1 for x in sizes.values())} of {len(sizes)} clips"
    )
    print(
        f"Wheel contributes {gains['wheel'] / len(gains):.3f} points, excluding it gives {mean(v for k, v in gains.items() if k != 'wheel'):+.3f}"
    )
