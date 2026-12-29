# Maskless

**Current default** · [Direct patch voting](TRANSPORT.md) replaces optical flow in the prediction CLI. [Vote source](vote.py) · [QR](film/vote.png) · [Comparison](Transport.html). Use `--tracker dis` to reproduce the original program below.

## Original DIS experiment

**Five fish, one annotated frame and 990 bytes of Python.** The tracker follows labeled objects through a video using motion, color and texture. It reads the first frame's mask and then only the video. No training, pretrained weights, network requests or later masks. It updates appearance statistics as it goes.

[990-byte program](motion.py) · [Annotated version](readable.py) · [Source QR](film/motion.png) · [Interactive results](Compare.html) · [Per-object data](results/) · [Demo instructions](film/README.md)

The byte count covers the complete tracking function and imports, including resizing and label selection. Python, NumPy, OpenCV's non-neural [DIS optical flow](https://arxiv.org/abs/1603.03590), video decoding, the initial mask, evaluation and the demo are outside that count. The source is 641 bytes under raw DEFLATE. A QR reader returns plain Python text. Each QR contains one program.

## What changed

The same motion field does two jobs. First it moves each probability map into the new frame. Then every pixel votes for a displacement bin, weighted by its probability of belonging to each object. This second use asks which pixels move together. It can resolve ambiguous colors even after a plausible warp.

For each pixel and label the update combines a local spatial prior, a color likelihood and the geometric mean of texture and motion likelihoods. A decaying maximum of past mask probabilities supplies a second spatial prior. The rule uses 4,096 bins per cue. The first color and texture histograms stay fixed, and moving copies absorb 20% of the newest observation. A clipped area ratio counters collapse, then local averaging favors contiguous regions. The method cannot reliably recover an object after long occlusions. Two initial labels in lab-coat occupy just 18 and 14 pixels and score essentially zero. In dogs-jump the blue mask spreads along the horizon.

This is a compact implementation of classical ideas. [Bilateral Space Video Segmentation](https://fperazzi.github.io/projects/bvs/) and [Tracking as Repeated Figure/Ground Segmentation](https://home.ttic.edu/~xren/research/cvpr2007_tracking/) are related work. These measurements establish neither priority nor state of the art.

## Evaluation

[DAVIS 2017](https://davischallenge.org/davis2017/code.html), semi-supervised multi-object segmentation. Every algorithm gets a first-frame mask. Internal resolution is 480 × 270 for the two OpenCV programs. Predictions are resized to the original 480p release and assigned exclusive labels. J is intersection over union. F measures contour agreement. Average frames 1 through N−2 per object and weight objects equally. J&F is the mean of J and F, on a 100-point scale. The full validation set comprises 1,939 scored frames and 3,862 object-frame pairs.

| Method | Full validation J | F | J&F | J&F excluding 3 pilot videos |
| --- | ---: | ---: | ---: | ---: |
| NumPy only, 1,691 B | 46.34 | 49.83 | 48.09 | 47.59 |
| Original, 1,000 B | 49.53 | 52.45 | 50.99 | 50.85 |
| Motion, 990 B | **56.38** | **57.24** | **56.81** | **57.10** |
| OSMN | 52.54 | 57.06 | 54.80 | 54.18 |
| OSVOS | 56.65 | 63.90 | 60.27 | 59.50 |
| OnAVOS | 61.64 | 69.13 | 65.38 | 64.41 |
| RGMP | 64.80 | 68.64 | 66.72 | 66.35 |
| STM | 79.17 | 84.25 | 81.71 | 81.50 |

The [published CNN values](cnn/README.md) come from [official object-level scores](https://davischallenge.org/davis2017/soa_compare.html). They were not rerun locally. There is no matched compute or speed comparison. We excluded box-only methods. The 990-byte program scores 2.01 points above OSMN on the full set, with 13 of 30 sequence wins and a paired 95% video bootstrap interval from −3.81 to +7.30. This leaves substantial uncertainty about the ranking.

1. The [original protocol](PROTOCOL.md) froze track.py and the NumPy reference before the 27-video, 57-object evaluation. The original finished 3.34 points behind OSMN. Three older pilot videos had been used during development.
2. The [follow-up](FOLLOWUP.md) was designed after seeing the original validation results. The CNN comparisons for motion.py are exploratory on both columns. The original and new programs are preserved in separate commits and hash manifests.
3. For an independent replication, we held back the other 45 DAVIS training videos with 113 objects. The new program scored **56.39 vs 53.17** for the original, improving 34 of 45 videos and 83 of 113 objects. The gain was **+3.22 points** with a paired 95% video bootstrap interval of **+0.93 to +5.55**. These videos have no matched CNN references here.

[Results and intervals](results/summary.json) use 20,000 paired resamples of whole videos. Intervals do not account for rule selection. The rule search uses the 18 development videos, with 35 objects scored every fourth interior frame. All intervening frames still pass through the tracker.

### Separating motion from resolution

| Development J&F | Default DIS scale | Finest DIS scale |
| --- | ---: | ---: |
| Warp only as the motion cue, keeping the other cues | 58.26 | 58.80 |
| Also use the displacement histogram | 60.26 | 62.61 |

At fixed fine resolution, using motion twice added 3.81 points. At fixed motion evidence, enabling the finest scale added 2.35 points. Those effects interact and should not be summed. [Controlled runs](results/motion_ablation.json) and [original ablations](results/ablations.json) use only development videos. The original flow-only reference without appearance cues scored 37.74.

## Run your own video

Use Python 3.12. These pinned versions record the local environment.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py input.mp4 first-mask.png new-output
```

The PNG must match the decoded frame size. Use 0 for background and consecutive labels 1 through N. A binary 0/255 image also works. Supply `--void255` for DAVIS indexed masks. A directory of sorted JPEG frames can replace the video. The output starts with 00001.png, the first prediction after the annotated frame.

## Reproduce

```sh
shasum -a 256 -c freeze.sha256
shasum -a 256 -c followup.sha256
python prepare.py rules
python prepare.py validation
python prepare.py replication
python bench.py track.py results/development.json --split rules --every 4
python bench.py track.py results/main.json --split validation --save final
python bench.py numpy_only/fused.py results/numpy.json --split validation
python bench.py motion.py results/motion.json --split validation --save motion
python bench.py track.py results/rep_main.json --split replication
python bench.py motion.py results/rep_motion.json --split replication
python ablate.py
python motion_ablation.py
python cnn/reference.py
python report.py
python chart.py
python pack.py
python -m unittest discover -s tests -v
```

The downloader uses range requests and caches the official archive slices and extracted data under .work. The three final development candidates are [recorded here](results/candidates.json). Rerun each listed source with `python bench.py SOURCE OUTPUT --split rules --every 4` to check selection. Numerical differences in optical flow implementations may change trajectories.

Set DAVIS_METRICS to a local copy of the [official metrics file](https://github.com/davisvideochallenge/davis2017-evaluation/blob/master/davis2017/metrics.py) to enable reference checks, with its scientific Python dependencies installed. The local run matched all 672 reference pairs. The readable DIS tracker, compact DIS program and command-line runner with `--tracker dis` also agreed on all 77 predicted gold-fish masks. Earlier low-resolution pilot work is in [PILOT.md](PILOT.md).
