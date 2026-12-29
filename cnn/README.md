# Historical CNN references

The [DAVIS 2017 benchmark](https://davischallenge.org/davis2017/soa_compare.html) publishes per-object region overlap J and boundary score F for semi-supervised video object segmentation. Its leaderboard was retired in 2020. These are historical comparisons with trained CNNs. We did not run the competing models, and the source tables contain no timing or matched hardware measurements.

## Reproduction

From the project root, run `python3 cnn/reference.py` to recompute [summary.json](summary.json) from [per_object.csv](per_object.csv) offline. Run `python3 cnn/reference.py --fetch` to rebuild the CSV using the official sources. It reads cached copies in `.work/cnn` or fetches missing files, verifies the recorded [SHA-256 digests](sha256.json) and checks that the validation means agree with the official table within rounding error. Only Python's standard library and curl are required.

The [official object list](https://davischallenge.org/json_data/global_2017.js) selects the 61 validation objects in 30 videos and excludes test-dev entries from the same files. The local 27-video subset removes all four objects in the pilot sequences `blackswan`, `bmx-trees` and `libby`. It has 57 objects. It is a project split, not the hidden DAVIS test set.

Each CSV row has one object mean, in [0, 1], to the four decimals supplied by DAVIS. Average J and F separately across objects, then average those two means. Each object counts once, even when sequences contain several objects or have different lengths. JSON scores use the 0–100 scale. Compare to results evaluated on the same objects at the benchmark resolution of 480p, with exclusive object labels. The [official evaluator](https://github.com/davisvideochallenge/davis2017-evaluation/blob/master/davis2017/evaluation.py) skips the first and last frame for this task. Small differences can arise from rounding the published object scores. The [global table](https://davischallenge.org/json_data/global_eval_val_2017.js) covers the full 30 videos only.

| Method | Validation J&F | 27 videos J&F | Official object scores |
| --- | ---: | ---: | --- |
| [OSMN](https://openaccess.thecvf.com/content_cvpr_2018/papers/Yang_Efficient_Video_Object_CVPR_2018_paper.pdf) | 54.80 | 54.18 | [JSON](https://davischallenge.org/json_data/raw_eval/2017/osmn_davis.json) |
| [OSVOS](https://openaccess.thecvf.com/content_cvpr_2017/papers/Caelles_One-Shot_Video_Object_CVPR_2017_paper.pdf) | 60.27 | 59.50 | [JSON](https://davischallenge.org/json_data/raw_eval/2017/osvos_davis.json) |
| [OnAVOS](https://www.vision.rwth-aachen.de/publication/00158/) | 65.38 | 64.41 | [JSON](https://davischallenge.org/json_data/raw_eval/2017/onavos_davis.json) |
| [RGMP](https://github.com/seoungwugoh/RGMP) | 66.72 | 66.35 | [JSON](https://davischallenge.org/json_data/raw_eval/2017/rgmp_davis.json) |
| [STM](https://github.com/seoungwugoh/STM) | 81.71 | 81.50 | [JSON](https://davischallenge.org/json_data/raw_eval/2017/stm_davis.json) |

These methods use a first-frame annotation. Training, first-frame fine-tuning, runtime memory and external training data differ. [SiamMask](https://arxiv.org/abs/1812.05050) uses a first-frame box, so it is excluded here. DAVIS 2016 numbers use a different, single-foreground task and must be kept separate.
