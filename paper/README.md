# Maskless · Video Object Segmentation in One QR Code

**Zeming Liu** · Preprint v1 · December 28, 2026

[Read the five-page paper](Maskless.pdf) · [LaTeX source](Maskless.tex) · [Frozen snapshot](https://github.com/ZemingL/Maskless/tree/preprint-v1) · [Demo of the original core](../demo/Maskless.mp4)

A single patch match can tell us both where a pixel came from and which object typically moves that way. Suppressing the second signal in the original tracker costs 4.93 J&F on DAVIS and 6.61 on SegTrack v2. The extension also pools shifts within each object, weights appearance updates by squared probabilities and uses local intensity to sharpen boundaries.

| Program | Source size | DAVIS 2017 val | SegTrack v2 | VOT-ST2021 subset |
|---|---:|---:|---:|---:|
| [Core](../kernel.py) · [QR](../film/kernel.png) | 1,492 bytes | 56.39 | 63.78 | 15.90 |
| [Refined](../refine.py) · [QR](figures/refine.png) | 1,829 bytes | **57.54** | **65.39** | **19.61** |

Each QR stores one self-contained tracking function with its imports. Both programs need Python, NumPy, SciPy, Pillow, a video stream and the initial indexed mask. The [readable version](../refine_readable.py) expands the refined algorithm. The [demo](../demo/Maskless.mp4) and its QR remain the original 1,492-byte release.

## Reading the comparisons

Across the 61 DAVIS validation objects, the refined tracker outscored OSMN (54.80) and MuG-W (56.02) on mean J&F. Its nearest higher score was FAVOS (58.20). All [16 historical entries](panel/README.md) appear in Table 2, including the methods that scored higher. The differences against OSMN and MuG-W have pointwise 95% paired intervals spanning zero. Giving each video equal weight instead of each object changes the comparison with OSMN to 60.24 vs. 60.95.

The [protocol](PROTOCOL.md), both programs, the comparison panel and the VOT input manifest were [committed before the full runs](https://github.com/ZemingL/Maskless/commit/5f3a15ae063b9f0b776614ad31ddedaf27aa8115). For the extension, only the VOT subset was a fresh transfer test. No video was used for parameter updates across sequences. DAVIS and SegTrack had already been evaluated for the earlier core. Selection used the 18 development videos only. The [development archive](results/development.json) records 15 complete programs, their hashes and all development object scores. Earlier exploratory work included separate boundary readouts on saved development predictions.

On the new VOT subset the refined tracker improved 12 of 14 videos. The initial target covered less than 1% of the image in 11 clips. The gain on `wheel` accounted for 3.02 of 3.71 points. The remaining 13 clips improved by 0.74 on average. Absolute accuracy on small objects remains low. The paper uses single-pass DAVIS-style J&F with no resets, independently of official VOT ranking metrics.

## Verify offline

Use Python 3.12 from the repository root. After installing dependencies, these checks do not need any video or model download. The optional video I/O test requires FFmpeg.

```sh
python -m pip install -r film/requirements.txt
shasum -a 256 -c paper/freeze.sha256
python -m unittest discover -s tests -v
python compare_osmn.py
python paper/selection.py
python paper/panel/panel.py
python paper/vot.py --verify paper/results/vot.json
python paper/analyze.py | diff - paper/results/summary.json
python paper/comparison.py | diff - paper/results/comparison.json
```

The [ablation summary](results/summary.json), [comparison intervals](results/comparison.json) and [per-clip VOT results](results/vot.json) provide the numbers in the paper. The [method index](panel/README.md) links to the original papers and benchmark scores. Run `python paper/panel/panel.py --fetch` to verify the archived sources online.

## Run on footage and recreate the paper

The [root instructions](../README.md#try-your-own-footage) describe the mask format. Select the extended tracker explicitly.

```sh
python predict.py input.mp4 first-mask.png new-output --tracker refine
```

The commands below download data, rebuild the saved masks and reevaluate the programs. Run them from the repository root in a fresh checkout. Downloaded images remain under `.work`. Per-run elapsed times in the DAVIS output may differ.

```sh
python prepare.py validation
python bench.py kernel.py results/kernel.json --split validation --save kernel
python bench.py refine.py paper/results/validation.json --split validation --save paper/refined
python external_data.py
python transfer.py kernel.py results/kernel/transfer.json
python transfer.py refine.py paper/results/segtrack.json
python paper/ablations.py
python paper/ablations.py --dataset segtrack
python paper/vot.py kernel.py refine.py --out paper/results/vot.json --jobs 3
python paper/targets.py
python paper/analyze.py > paper/results/summary.json
python paper/comparison.py > paper/results/comparison.json
python paper/qr.py
python -m pip install reportlab==5.2.0
python paper/figures.py
python paper/tables.py
cd paper
tectonic Maskless.tex
```

To build just the PDF from the checked-in figures, run `cd paper && tectonic Maskless.tex`. Tectonic may fetch TeX packages on its first run. Figure sources and frame credits are in the [film notes](../film/README.md#footage-and-attribution). DAVIS imagery and adapted masks are used under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

## Cite the preprint

```bibtex
@misc{liu2026maskless,
  author = {Liu, Zeming},
  title = {Maskless: Video Object Segmentation in One {QR} Code},
  year = {2026},
  month = dec,
  howpublished = {GitHub preprint, version 1},
  url = {https://github.com/ZemingL/Maskless/blob/preprint-v1/paper/Maskless.pdf}
}
```
