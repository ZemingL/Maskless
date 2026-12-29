# Maskless preprint evaluation plan

This file and the candidate sources are committed before the new full runs. The original tracker and several datasets have existing public results. The fresh transfer check is the VOT subset below.

## Selection and freeze

Keep the 1,492-byte [core](../kernel.py) unchanged. Select one extended rule using only the 18 DAVIS clips in [rules.txt](../rules.txt), processing every frame and scoring every fourth interior frame, beginning with frame 1 (zero-based). Three of these videos are also in DAVIS validation. Report mean object J&F and the number of clips that improve. Among the 15 development candidates, choose the largest minimum gain over the core after removing each development video in turn. This choice of selection criterion followed exploratory work on the development set. This is engineering development, including earlier trials on the same clips.

Freeze the complete selected [tracker](../refine.py), the original tracker, input manifests, evaluation scripts and the historical panel under [SHA-256](freeze.sha256). Compare them with the same first-frame annotation and the same subsequent frame stream. No names, subsequent annotations, per-clip controls, pretrained weights, random restarts or post-selection tuning enter either tracker.

## Evaluation

1. **DAVIS 2017 validation.** Score all 61 objects in all 30 videos, then repeat the aggregation after removing `blackswan`, `bmx-trees` and `libby`. Compare both trackers with the published [historical panel](panel/README.md) on matching object IDs. Those results and the clips are familiar from the earlier project. No CNN is rerun.
2. **SegTrack v2.** Process all 976 frames from the 14 sequences with 24 objects under the same [exclusive label conversion](../external_data.py) as the original transfer test. This is a repeat evaluation for the extension. The core was frozen before its first SegTrack run.
3. **VOT-ST2021 transfer.** Use every short-term sequence of at most 120 frames, excluding `agility`, `monkey` and `surfing` as possible overlaps with earlier collections. This yields [14 fixed clips](vot_inputs.json), one annotated target per clip, 1,304 input frames and 1,276 scored frames. Input data and mask geometry were checked before the freeze. No algorithm scores were used to select this subset. Use the initial mask once. Retain empty masks, never reset and report every clip, including failures. This project uses DAVIS-style J&F on VOT footage, independently of the official VOT ranking protocol.

For each object, average region IoU and boundary F separately over all interior frames. Give objects equal weight in the overall arithmetic mean of J and F, scaled by 100. Differences use unrounded values. Report 95% percentile intervals from 20,000 paired whole-video bootstrap replicates with seed 1903. Also report equal-video means on DAVIS to show sensitivity to the weighting. These exploratory intervals are pointwise. List every comparator regardless of outcome. The main criterion for outscoring a comparator is a higher full-validation object-mean J&F.

The VOT result is a one-time test for this frozen extension. Keep the outcome even if the revision scores lower. A later version that uses it for selection must identify these data as development data.
