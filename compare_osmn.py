"""Recompute the comparison from the archived object scores and published shapes.

Run from the project root. No network access, model weights or DAVIS downloads.
"""

import itertools
from pathlib import Path

from report import compare, load, published, read, videos


def osmn_parameters():
    """Count trainable scalars for the authors' default VGG configuration.

    See model_func.py lines 127–167 and 286–417 and common_args.py at
    https://github.com/linjieyangsc/video_seg/tree/b956142691660f02bd72fad936879fc156ee5b47
    Excludes fixed bilinear kernels, running statistics and optimizer state.
    """

    def conv(inputs, outputs, width=3):
        return (width * width * inputs + 1) * outputs  # one bias per output

    channels = (3, 64, 64, 128, 128, 256, 256, 256, 512, 512, 512, 512, 512, 512)
    vgg = sum(conv(i, o) for i, o in itertools.pairwise(channels))
    modulated = 3 * 256 + 6 * 512
    visual = vgg + conv(512, 4096, 7) + conv(4096, 4096, 1) + conv(4096, modulated, 1)
    segmentation = vgg + sum(conv(n, 16) for n in (128, 256, 512, 512)) + conv(64, 1, 1)
    spatial = modulated * 3  # one input weight and batch norm scale and shift
    return visual + segmentation + spatial


def main():
    val = videos("validation")
    rows = {"Kernel": load("kernel", val), "OSMN": published()["OSMN"]}
    saved = read("results/kernel/summary.json")
    for key, subset in (
        ("validation", val),
        ("excluding_pilot", val - videos("rules")),
    ):
        result = compare(rows, subset, "Kernel")
        scores = result["metrics"]
        diff = result["differences"]["OSMN"]
        for name in rows:
            assert scores[name] == saved[key]["metrics"][name]
        assert diff == saved[key]["differences"]["OSMN"]
        print(f"{key} / {result['videos']} videos / {result['objects']} objects")
        for model, metric in scores.items():
            label = "Maskless" if model == "Kernel" else model
            print(
                f"  {label}   J {metric['J']:.2f}   F {metric['F']:.2f}   J&F {metric['JF']:.2f}"
            )
        lo, hi = diff["cluster_bootstrap_95"]
        print(
            f"  Difference {diff['delta']:+.2f}, video bootstrap 95% CI [{lo:+.2f}, {hi:+.2f}]"
        )
    n = osmn_parameters()
    print(f"OSMN  {n:,} trainable parameters, estimated {4 * n:,} bytes in FP32")
    print(
        f"Maskless  {Path('kernel.py').stat().st_size:,} bytes of Python, no trained weights"
    )
    print(
        "Source and learned weights are distinct quantities. Neither includes the runtime."
    )


if __name__ == "__main__":
    main()
