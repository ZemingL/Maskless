# Kernel demonstrations

Install FFmpeg and the packages in film/requirements.txt. Run the benchmark commands in the [project README](../README.md) first. The transfer film can be rebuilt entirely without OpenCV. Its upper panel is the human annotation for visual comparison. The lower panel is the saved prediction. Only the first annotation is an input to the program. The bird, drifting cars and cheetahs are selected examples. The result card covers all 14 SegTrack v2 sequences.

```sh
python film/transfer_demo.py
python film/verify.py --transfer
python film/kernel_demo.py --clips gold-fish scooter-black soapbox --score 56.386 --record results/kernel.json
python film/verify.py --kernel
```

The second film compares against the cached historical Vote predictions in .work/vote, which were generated with the previous OpenCV-based tracker. The renderer itself uses Pillow, NumPy and FFmpeg. Both locally generated videos contain a plain-text QR verified at 17 s. Footage from DAVIS and SegTrack v2 is excluded from Git. Check dataset terms before distributing a render.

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
