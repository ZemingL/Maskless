# Maskless demo

[Watch the full film](../demo/Maskless.mp4) · [Animated README preview](../demo/preview.webp) · [QR source](../kernel.py)

The public film uses four selected DAVIS 2017 validation clips. The upper image is the original frame. The lower image shows frame zero's annotation, followed by the actual predictions. The display changes the colors, outlines and background brightness to make labels easier to see. It leaves the predicted class of each pixel unchanged. The comparison uses all 30 videos. See [the benchmark notes](../README.md#maskless-vs-osmn) for the three development clips and uncertainty.

## Rebuild the film

Use Python 3.12 and FFmpeg with libx264 and ffprobe. Run from the repository root. Skip the data preparation and benchmark if the original frames and saved predictions are already under `.work`.

```sh
python -m pip install -r film/requirements.txt
python prepare.py validation
python bench.py kernel.py results/kernel.json --split validation --save kernel
python film/demo.py
```

The renderer downloads three Latin Modern Roman font files from CTAN on first use and verifies their hashes. The typeset voting equation is [label-vote.png](label-vote.png). Use `python film/demo.py proof` for stills, `video` for just the MP4 or `preview` for the inline WebP. The default builds both. The silent H.264 file is 1080 × 1350 at 50 fps. Each source frame plays for two frames, with additional holds and transitions. The renderer checks the full video for decode errors and reads the QR code from three encoded frames to verify that it contains exactly [kernel.py](../kernel.py).

## Footage and attribution

The video and README preview adapt selected footage and initial annotations from [DAVIS 2017](https://davischallenge.org/davis2017/code.html), by [Pont-Tuset et al.](https://arxiv.org/abs/1704.00675) and [Perazzi et al.](https://openaccess.thecvf.com/content_cvpr_2016/html/Perazzi_A_Benchmark_Dataset_CVPR_2016_paper.html), under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The clips are resized, sequenced, captioned and paired with colorized masks. The source sequences are [gold-fish](https://youtu.be/5mSjUBUvIPU?t=9), horsejump-high, [parkour](https://www.youtube.com/watch?v=cpcUARb6p0c) and [dogs-jump](https://www.youtube.com/watch?v=hBPQXqXIESI). The original datasets are not bundled.

## Additional local experiments

Install FFmpeg and the packages in film/requirements.txt. Run the benchmark commands in the [project README](../README.md) first. The transfer film can be rebuilt entirely without OpenCV. Its upper panel is the human annotation for visual comparison. The lower panel is the saved prediction. Only the first annotation is an input to the program. The bird, drifting cars and cheetahs are selected examples. The result card covers all 14 SegTrack v2 sequences.

```sh
python film/transfer_demo.py
python film/verify.py --transfer
python film/kernel_demo.py --clips gold-fish scooter-black soapbox --score 56.386 --record results/kernel.json
python film/verify.py --kernel
```

The second film compares against the cached historical Vote predictions in .work/vote, which were generated with the previous OpenCV-based tracker. The renderer itself uses Pillow, NumPy and FFmpeg. Both locally generated videos contain a plain-text QR verified at 17 s. These additional local films and the full datasets are excluded from Git. Check dataset terms before distributing a render.

## Earlier Vote experiment

The 19-second local film shows gold-fish, dance-twirl and a failure on dogs-jump. These examples were chosen after scoring. The comparison card uses the entire 30-video validation set, including the three pilot clips. The last three seconds show the actual 990-byte source as a version 25-M QR code. It contains plain text. The decoder checks an encoded MP4 frame at 17 seconds against the file on disk.

From the project root, after running the validation command for motion.py, install FFmpeg and run the following in the project environment.

```sh
python -m pip install qrcode==8.3.1 zxing-cpp==3.2.3
python film/qr.py
python film/render.py --pred .work/motion --clips gold-fish dance-twirl dogs-jump \
  --source motion.py --score 56.8122 --subset val30 --compare OSMN OSVOS \
  --duration 19 --qr film/motion.png --out film/Maskless.mp4
python film/verify.py
```

Use `--proof` to make a contact sheet without encoding. The score must match the run. The annotated first frame is shown with a wipe. For every subsequent frame the overlay and miniature mask show the unfiltered prediction. Each source frame appears at least once. A brief hold on the first frame and repeated frames adjust playback speed. The film is silent H.264, 1080 × 1350, at 30 fps. Source frames and annotations come from [DAVIS 2017](https://davischallenge.org/davis2017/code.html). The local MP4 is excluded from Git, and the renderer is included. Check the dataset terms before redistributing footage.

The other two PNG codes contain the original 1,000-byte program and the NumPy-only reference. Each QR contains exactly one script. The optional motion.deflate is a separate lossless encoding, decodable via Python's `zlib.decompress(payload, wbits=-15)`.
