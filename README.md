# Maskless

**One labeled frame, 1,492 bytes of Python.** Kernel propagates the masks of multiple objects through a video. It needs NumPy, Pillow and SciPy. It uses no OpenCV, optical flow, pretrained network, training step or external service. The only supervision is a mask on the first frame. Appearance histograms adapt within each video.

[Tracker](kernel.py) · [Readable implementation](kernel_readable.py) · [Source QR](film/kernel.png) · [Interactive results](Generalization.html) · [Frozen protocol](KERNEL_PROTOCOL.md) · [Measurements](results/kernel/summary.json)

## Try your own footage

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py input.mp4 first-mask.png new-output
```

A folder of JPEGs also works. FFmpeg is needed for video files and film exports. Use a grayscale or indexed PNG the same size as the first decoded frame, with background 0 and object IDs 1 through N. Binary 0/255 works too. Use `--void255` to ignore 255 for a DAVIS mask. The first output, 00001.png, is the prediction for the second frame.

A QR reader returns the entire program, including imports and internal resizing. The byte count excludes the interpreter, installed libraries, I/O, first-frame annotation, evaluation and rendering. The standalone source compresses to [891 bytes](film/kernel.deflate) using raw DEFLATE. The QR holds uncompressed text. Memory for intermediate arrays is substantially larger than the program. For example, a 121 × 90 × 160 × 7 float32 vote tensor takes about 47 MiB by itself.

## What changed

The rule compares a 5 × 5 grayscale patch to 121 candidates in the previous frame on a 160 × 90 grid. It samples each axis at −8, −4, −3, −2, −1, 0, 1, 2, 3, 4 and 8. A softmax converts a brightness cost and a distance penalty into weights. A local 7 × 7 average then boosts each candidate when nearby patches agree. Labels are marginalized over all candidates. No per-pixel displacement vector is chosen.

The same votes estimate which candidate offsets are typical of each object. This consistency signal, two color and texture histograms, a short-lived spatial trace and a clipped area correction refine the probabilities at 480 × 270. Predictions return to the source dimensions. Strong assumptions remain. Similar objects can swap IDs, motion beyond the search range can break correspondence, and very small labels can disappear when resized.

## Results

All scores use per-object mean region overlap J and boundary F over the interior frames, then weight objects equally and report (J+F)/2 on a 100-point scale. Confidence intervals use 20,000 paired resamples of whole videos. Methods compared on a given row use the same objects. The scores of different collections are not interchangeable.

| Evaluation | Kernel J | Kernel F | Kernel J&F | Matched comparisons, J&F |
| --- | ---: | ---: | ---: | --- |
| DAVIS 2017 validation, 30 videos / 61 objects | 55.54 | 57.23 | **56.39** | Earlier votes 54.33 · DIS 56.81 · OSMN 54.80 · OSVOS 60.27 |
| Other DAVIS videos, 45 / 113 | 52.89 | 56.70 | **54.79** | Earlier votes 54.18 · DIS 56.39 |
| SegTrack v2 transfer, 14 / 24 | 62.89 | 64.67 | **63.78** | Earlier NumPy tracker 52.18 |

**CNN comparison.** We used [published DAVIS object scores](cnn/README.md) for historical trained models. The observed lead over OSMN was 1.59 points, with a 95% interval from −4.06 to +6.83 and wins on 12 of 30 videos. The gap to OSVOS was −3.89 points. These numbers support a point-score comparison only. The CNNs were not rerun. Both DAVIS pools were already familiar from earlier work. The 18-video development set, scored every fourth interior frame, yielded 61.33 for the final program. Three of those videos are in validation. Removing them gives 56.13 for Kernel and 54.18 for OSMN.

**Transfer.** Commit c52e8ae locked the code and scoring plan before any SegTrack prediction. All 976 images from the [authors' lists](https://web.engr.oregonstate.edu/~lif/SegTrack2/dataset.html) were processed. The adapter uses threshold 128 on the original masks. Overlaps go to the strongest intensity, with the lowest ID breaking ties. We retained empty masks. This is a project evaluation with exclusive labels and the DAVIS-style metric. We have no equivalent CNN reference on this split. The gain over [the earlier NumPy implementation](numpy_only/fused.py) was 11.60 points, with a paired interval of +6.02 to +18.92. Kernel improved on 21 of 24 objects. The appearance-change group scored 74.00, the occlusion group 53.88 and interacting objects 53.43. Groups overlap and samples are small.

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
python film/transfer_demo.py
python film/verify.py --transfer
```

Pillow decodes images and the NumPy evaluator uses bit-packed contours. The local tests matched 672 J/F pairs from the [upstream metrics](https://github.com/davisvideochallenge/davis2017-evaluation/blob/master/davis2017/metrics.py). Replaying the archived Vote predictions with the new scorer reproduced all 61 J and F object means. The optional upstream reference test and two historical OpenCV tests skip when their dependencies are missing.

The [film notes](film/README.md) describe how to regenerate local renders. They show selected examples, including failures. Footage stays out of Git. Previous [DIS](DIS.md) and [49-offset Vote](TRANSPORT.md) experiments are preserved for comparison. Only those optional legacy implementations require OpenCV.
