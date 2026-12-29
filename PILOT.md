# Fixed rules for video segmentation

This pilot tests whether fixed edges help transfer a target mask. It uses first-frame masks and later RGB frames of three short clips from the [DAVIS 2017 trainval release](https://davischallenge.org/davis2017/code.html). Run the following in this directory using Python 3.12 with NumPy and Pillow installed.

```sh
python3 sample.py
python3 check.py
python3 show.py
open .work/fig.html
```

The sampler reads selected byte ranges from the official ZIP, validates extracted files through the ZIP reader and caches them under .work. No video data or annotations are bundled. The graph uses selected real frames and plots the whole-clip averages. The sample set was chosen for a feasibility check, not for a full benchmark.

The 581-byte tracker in mask.py consumes decoded floating-point RGB arrays at 214 × 120 and one binary initial mask per object. It records a smoothed foreground/background histogram from the first frame. The augmented variant adds a quantized gradient channel. Both apply a smoothed prior from the previous soft mask and a clipped nonlinear update. The filters are fixed. The per-object histogram is derived from the example, with no backpropagation or pretrained weights. This is a hand-designed algorithm, not a trained CNN.

Each object is evaluated independently. Masks use nearest-neighbor resizing and images use box downsampling outside the byte count. IoU excludes void pixels and the first and last frames. Full per-frame scores for every object, including the bicycle and dog, are in scores.json. This is not the official 480p J&F metric. SAM 2 has not been run here. The tracker has no explicit mechanism to recover from losing the target.
