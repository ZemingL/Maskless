# NumPy reference

The policy builds a four-level green-channel pyramid starting at quarter resolution. At each level it tests a 3×3 lattice of offset corrections against the previous frame. Local averages of absolute residuals and a small motion penalty rank corrections. The resulting inverse motion field transports the previous per-object probabilities by bilinear interpolation.

A fixed 16×16×16 BGR histogram from the first frame supplies per-object appearance evidence. A neighborhood gate limits where that evidence can reactivate a candidate. The highest surviving score wins. The indexed mask is expanded back to the original frame size. Only Python and NumPy are used inside this reference. The first label map is a prompt, and no weights are fitted. Background wraparound can affect the borders. No explicit recovery is provided after total loss of a track.

Run from the project root with the development videos available.

```sh
.venv/bin/python bench.py numpy_only/policy.py .work/numpy-check.json --every 4 --jobs 2
```

The development score is used for rule selection. All frames are tracked and every fourth eligible frame is scored. Video decoding and evaluation are outside the byte count.

## Motion and appearance fusion

The selected reference is [fused.py](fused.py), 1,691 bytes including the import. Its fixed rules blend warped and unwarped masks, a decaying maximum of past evidence, first-frame color and texture, and an online color histogram. Each object's soft posterior receives a bounded area correction. The method keeps per-video state. It uses no pretrained parameters or external optical flow. Source size excludes the NumPy runtime and evaluator.

On the same ten development clips and 16 objects, scoring every fifth eligible frame, [policy.py](plain5.json) reached 37.18 J&F. [fused.py](fused5.json) reached 49.75 J&F, with J 44.78 and F 54.72. This comparison covers the entire rule change, including resolution where applicable. Multiple variants were tried on this development split. Use the same sampling interval for both.

```sh
.venv/bin/python bench.py numpy_only/policy.py .work/numpy-plain5.json --every 5 --jobs 2
.venv/bin/python bench.py numpy_only/fused.py .work/numpy-fused5.json --every 5 --jobs 2
```
