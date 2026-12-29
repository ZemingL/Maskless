# Archived Vote experiment

For the historical CLI, install opencv-python-headless==5.1.0.95 separately and select --tracker vote. The current default uses [Kernel](kernel.py).

[Earlier tracker](vote.py) · [Source QR](film/vote.png) · [Scores by video](Transport.html) · [Run records](results/transport/)

The decoder supplies a stream of BGR frames and one indexed mask. For each later frame the tracker returns an indexed prediction. It never sees a future mask. It uses NumPy and five OpenCV primitives for resizing, converting to gray, blurring, absolute difference and border replication. No learned weights, flow estimator, affine motion fit, coordinate remap or tracking library is required.

## The calculation

At 128 × 72, compare a 5 × 5 grayscale patch with 49 overlapping candidates in the previous frame. The horizontal and vertical offsets each take the values −6, −3, −1, 0, 1, 3, 6. Edge values are replicated. For pixel x and candidate offset d, let E be the mean absolute brightness difference over that patch as computed by an 8-bit box filter.

```text
cost(x,d) = 1.1 E(x,d) + ||d||² / 15
B(x,d)    = softmax over d of −cost(x,d)
Z(x,d,k)  = B(x,d) M_previous(x+d,k)
vote(x,k) = sum over d of Z(x,d,k)
```

The program keeps all candidate weights and sums their **labels**. It never selects or averages offsets to form a vector field. It still does local correspondence search and stores a dense array of candidate scores. Removing optical flow does not imply eliminating motion information, arithmetic, or memory cost.

A second update uses all pixels to estimate which offsets are typical for each object. Sum Z over pixels for each offset and label, divide by the smoothed label area raised to 0.8, and normalize over labels. The inner product of this table with B gives each pixel a compatibility score for every label. Combining that score with color, texture, short-term position and area priors refines the mask at 480 × 270. The output returns to the original dimensions.

## What worked

The 18 development clips score every fourth interior frame. A 49-candidate rule scored 58.59 J&F. A larger search with 81 candidates and different settings reached 58.64. We chose 49 for its smaller score array and shorter code. Omitting the pooled compatibility factor with all other terms held constant scored 57.58. That difference of 1.01 is a development result. At the working scale the outer samples are about 22.5 pixels away on each axis. Fast changes and extended occlusions remain difficult.

| Program | Python bytes | Optical flow | DAVIS 2017 val J&F |
| --- | ---: | --- | ---: |
| [Appearance and position](experiments/appearance.py) | 818 | None, no patch matches | 46.77 |
| [Direct label votes](vote.py) | 1,270 | None, local patch matches | 54.33 |
| [Differential control](experiments/differential.py) | 1,287 | Handwritten dense flow | 56.10 |
| [Original](motion.py) | 990 | OpenCV DIS | 56.81 |

The handwritten control solves regularized two-variable systems on a five-level pyramid. It still computes optical flow. The programs above run independently. The QR contains only the default voting program. Code sizes exclude Python, NumPy, OpenCV, video I/O and evaluation. Raw DEFLATE compresses vote.py to 791 bytes, while the QR stores uncompressed text.

All 30 validation sequences and 61 objects were evaluated with the [same metric](PROTOCOL.md). The default scored 2.48 points below DIS and 0.47 below the [published OSMN score](cnn/README.md). On 45 additional videos and 113 objects, the default scored 54.18 versus 56.39 for DIS. The paired difference was −2.21 points, with a 95% interval of −4.29 to −0.36 from 20,000 whole-video resamples. Both evaluation pools had already been used for earlier work. These are exploratory comparisons.

## Reproduction

Follow the setup and data download instructions in [README.md](README.md). The original DIS result files are included. The film also needs both sets of predicted masks and the dependencies listed in [film/README.md](film/README.md).

```sh
shasum -a 256 -c transport.sha256
python predict.py input.mp4 first-mask.png new-output --tracker vote
python predict.py input.mp4 first-mask.png old-output --tracker dis
python bench.py vote.py results/transport/vote.json --split validation --save vote
python bench.py vote.py results/transport/rep_vote.json --split replication
python bench.py vote.py results/transport/dev_vote.json --split rules --every 4
python bench.py experiments/appearance.py results/transport/appearance.json --split validation
python bench.py experiments/differential.py results/transport/differential.json --split validation
python transport_ablation.py
python transport_report.py
python transport_chart.py
python pack.py
python film/qr.py
python bench.py motion.py results/motion.json --split validation --save motion
python film/render.py --pred .work/vote --against .work/motion \
  --clips dogs-jump gold-fish soapbox --source vote.py --score 54.3332 \
  --subset val30 --compare DIS OSMN OSVOS --duration 19 --qr film/vote.png --out film/Vote.mp4
python film/verify.py --vote
python -m unittest discover -s tests -v
```

The film shows a win, a near match and a loss chosen after evaluation. Both tracks use the same frames and initial labels. The clip scores are averages across the objects in that clip. The result card covers all validation objects. The local MP4 includes DAVIS footage and stays out of Git.
