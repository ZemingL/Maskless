# Maskless

**[Read the preprint (PDF)](paper/Maskless.pdf)** · [16 published baselines](paper/panel/README.md) · [Reproduce the paper](paper/README.md) · [Refined source QR](paper/figures/refine.png)

**A video segmenter that fits in one QR code.** Label the objects in the first frame and Maskless follows them through the rest of the video. The original tracker in the demo fits in **1,492 bytes of Python**. It uses no trained weights, optical flow or OpenCV.

[![Original footage on the left and Maskless predictions on the right. Click to open the full video.](demo/preview.webp)](demo/Maskless.mp4)

**[Watch the 26-second demo ↗](https://raw.githubusercontent.com/ZemingL/Maskless/main/demo/Maskless.mp4)** · [Read the algorithm](kernel_readable.py) · [See the 1,492 bytes](kernel.py) · [Scan the QR](film/kernel.png) · [Reproduce the scores](#verify-the-numbers)

The left panel shows the input. On the right, only the first frame is labeled by a human. Each color follows one object. The full video includes a failure where the tracker mistakes grass for part of a dog.

## Preprint results

The [1,829-byte refined tracker](refine.py) uses object-level motion proposals and local intensity to align boundaries. It scores **57.54 J&F** on DAVIS 2017 validation. That is above the published OSMN (54.80) and MuG-W (56.02) scores and below FAVOS (58.20). The [paper](paper/Maskless.pdf) includes paired intervals, 16 historical methods, six ablation runs and the 14-clip VOT transfer test. The [versioned preprint](https://github.com/ZemingL/Maskless/tree/preprint-v1) includes the full source and measurements.

| Version | DAVIS 2017 val | SegTrack v2 | VOT-ST2021 subset |
| --- | ---: | ---: | ---: |
| [Core](kernel.py) · 1,492 bytes | 56.39 | 63.78 | 15.90 |
| [Refined](refine_readable.py) · 1,829 bytes | **57.54** | **65.39** | **19.61** |

The VOT subset was new to both trackers. We use first-frame-only, no-reset J&F on 14 clips, a project evaluation separate from the official VOT protocol. Small targets remain difficult. See [all results and caveats](paper/README.md#reading-the-comparisons).

## Maskless vs. OSMN

On **DAVIS 2017 validation**, the original Maskless core scored **56.39 J&F**, 1.59 points above the published score for [OSMN (Yang et al., CVPR 2018)](https://openaccess.thecvf.com/content_cvpr_2018/papers/Yang_Efficient_Video_Object_CVPR_2018_paper.pdf). Both scores cover the same 61 objects in 30 videos.

| Method | What was measured | Region J ↑ | Boundary F ↑ | Mean J&F ↑ |
| :--- | :--- | ---: | ---: | ---: |
| OSMN · CVPR 2018 | ≈660 MB of FP32 weights, estimated | 52.54 | 57.06 | 54.80 |
| **Maskless** | **1,492 bytes of Python source**, zero trained weights | **55.54** | **57.23** | **56.39** |

Most of the gain comes from region overlap (+3.00 J). Boundary quality is close (+0.17 F). J&F averages those two metrics and gives each object equal weight. OSMN scores come from the [official DAVIS per-object results](https://davischallenge.org/json_data/raw_eval/2017/osmn_davis.json). We did not rerun OSMN.

**What the sizes mean.** The [OSMN parameter count](compare_osmn.py) comes from the [authors’ default VGG architecture](https://github.com/linjieyangsc/video_seg/blob/b956142691660f02bd72fad936879fc156ee5b47/model_func.py#L127-L167). At four bytes per trainable scalar, 164,922,113 parameters take 659,688,452 bytes. This estimates weight storage. The Maskless number counts the complete tracking function and imports in [kernel.py](kernel.py). The two measures exclude runtimes and dependencies. They cannot establish a speedup, memory savings or a ratio of installed sizes.

**How robust is the lead?** Maskless wins 12 of 30 videos. The paired 95% bootstrap interval for the average difference spans −4.06 to +6.83 points across 20,000 video resamples. We used three validation videos during development. Excluding them gives **56.13 vs. 54.18** on 27 videos. The full validation pool was familiar from earlier experiments. The observed advantage does not establish a general win on new videos.

## Verify the numbers

After installing the [Python dependencies](requirements.txt), run the comparison offline. It checks the tracker hash and recomputes the table, both confidence intervals and the FP32 size estimate from the archived records. No model or video download is needed.

```sh
python -m pip install -r requirements.txt
python compare_osmn.py
```

[Per-object Maskless scores](results/kernel.json) · [OSMN data and provenance](cnn/README.md) · [Frozen protocol](KERNEL_PROTOCOL.md) · [All measurements](results/kernel/summary.json)

## Try your own footage

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py input.mp4 first-mask.png new-output
python predict.py input.mp4 first-mask.png refined-output --tracker refine
```

A folder of JPEGs also works. FFmpeg is needed for video files and film exports. Use a grayscale or indexed PNG the same size as the first decoded frame, with background 0 and object IDs 1 through N. Binary 0/255 works too. Use `--void255` to ignore 255 for a DAVIS mask. The first output, 00001.png, is the prediction for the second frame.

### The source QR

[<img src="film/kernel.png" alt="QR code containing the full Maskless tracker" width="306">](film/kernel.png)

A QR reader returns the entire program, including imports and internal resizing. The byte count excludes the interpreter, installed libraries, I/O, first-frame annotation, evaluation and rendering. The standalone source compresses to [891 bytes](film/kernel.deflate) using raw DEFLATE. The QR holds uncompressed text. Memory for intermediate arrays is substantially larger than the program. For example, a 121 × 90 × 160 × 7 float32 vote tensor takes about 47 MiB by itself.

## How the tracker works

The rule compares a 5 × 5 grayscale patch to 121 candidates in the previous frame on a 160 × 90 grid. It samples each axis at −8, −4, −3, −2, −1, 0, 1, 2, 3, 4 and 8. A softmax converts a brightness cost and a distance penalty into weights. A local 7 × 7 average then boosts each candidate when nearby patches agree. Labels are marginalized over all candidates. No per-pixel displacement vector is chosen.

The same votes estimate which candidate offsets are typical of each object. This consistency signal, two color and texture histograms, a short-lived spatial trace and a clipped area correction refine the probabilities at 480 × 270. Predictions return to the source dimensions. Strong assumptions remain. Similar objects can swap IDs, motion beyond the search range can break correspondence, and very small labels can disappear when resized.

## Transfer to other videos

Commit [0e74339](https://github.com/ZemingL/Maskless/commit/0e743399361582cdf72bd91c9270eb2f118e79e0) locked the code and scoring plan before any SegTrack prediction. Maskless scored **63.78 J&F** across 14 videos and 24 objects on SegTrack v2. All 976 images from the [authors' lists](https://web.engr.oregonstate.edu/~lif/SegTrack2/dataset.html) were processed. The adapter uses threshold 128 on the original masks. Overlaps go to the strongest intensity, with the lowest ID breaking ties. We retained empty masks. This is a project evaluation with exclusive labels and the DAVIS-style metric. We have no equivalent CNN reference on this split. The gain over [the earlier NumPy implementation](numpy_only/fused.py) was 11.60 points, with a paired interval of +6.02 to +18.92. Kernel improved on 21 of 24 objects. The appearance-change group scored 74.00, the occlusion group 53.88 and interacting objects 53.43. Groups overlap and samples are small.

**Temporal stress.** On exactly the same 470 even-numbered interior frames, full-rate input scored 63.08 and alternate-frame input scored 63.84. The paired interval for the difference was −4.72 to +4.93. This test alone does not establish invariance to frame rate or real-world camera shifts.

## Reproduce without OpenCV

```sh
shasum -a 256 -c kernel.sha256
python -m unittest discover -s tests -v
python prepare.py rules
python prepare.py validation
python prepare.py replication
python bench.py kernel.py results/kernel/development.json --split rules --every 4
python bench.py kernel.py results/kernel.json --split validation --save kernel
python bench.py kernel.py results/kernel/replication.json --split replication
python external_data.py
python transfer.py kernel.py results/kernel/transfer.json --save kernel-transfer
python transfer.py kernel.py results/kernel/skip.json --stride 2
python transfer.py numpy_only/fused.py results/kernel/numpy.json
python kernel_report.py
python kernel_chart.py
python pack.py
python -m pip install -r film/requirements.txt
python film/qr.py
python film/demo.py
```

Pillow decodes images and the NumPy evaluator uses bit-packed contours. The local tests matched 672 J/F pairs from the [upstream metrics](https://github.com/davisvideochallenge/davis2017-evaluation/blob/master/davis2017/metrics.py). Replaying the archived Vote predictions with the new scorer reproduced all 61 J and F object means. The optional upstream reference test and two historical OpenCV tests skip when their dependencies are missing.

See the [film notes](film/README.md) for rendering details and the [interactive report](Generalization.html) for additional experiments. The archived [DIS](DIS.md) and [49-offset Vote](TRANSPORT.md) trackers use OpenCV. The current tracker and its evaluator run without it.

## Credits

Inspired by [Jiayi Weng (@Trinkle23897)](https://x.com/Trinkle23897/status/2137579905693135005) and [Miles Cranmer’s 154-byte MNIST classifier (@MilesCranmer)](https://x.com/MilesCranmer/status/2137236204248764563).

The demo and README preview adapt [DAVIS](https://davischallenge.org/davis2017/code.html) footage and first-frame annotations under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [footage and attribution](film/README.md#footage-and-attribution) for the original clips, citations and changes.
