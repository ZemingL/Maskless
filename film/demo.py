"""Rebuild the public research video and its lightweight inline README preview.

Run from the repository root after saving the DAVIS predictions to .work/kernel.
The renderer uses selected examples. Ground truth is read only on frame zero.
"""

import argparse
import hashlib
import io
import json
import subprocess
import sys
from functools import lru_cache
from math import pi, sin
from types import SimpleNamespace
from urllib.request import urlopen

import numpy as np
import zxingcpp
from kernel_demo import ROOT, WORK, load_mask
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import maximum_filter, minimum_filter

sys.path.insert(0, str(ROOT))
from compare_osmn import osmn_parameters

HOME = WORK / "demo"
dest = ROOT / "demo"
final = dest / "Maskless.mp4"
temp = HOME / "video.partial.mp4"
names = ["gold-fish", "horsejump-high", "parkour", "dogs-jump"]
src = (ROOT / "kernel.py").read_bytes()
record = json.loads((ROOT / "results/kernel.json").read_bytes())
stats = json.loads((ROOT / "results/kernel/summary.json").read_bytes())["validation"]
QR = Image.open(ROOT / "film/kernel.png").convert("RGB")
assert len(src) == 1492 and hashlib.sha256(src).hexdigest() == record["sha256"]
assert record["JF"] == stats["metrics"]["Kernel"]["JF"]
assert (stats["videos"], stats["objects"]) == (30, 61)
assert zxingcpp.read_barcode(QR).bytes == src and QR.size == (1377, 1377)
size_mb = round(4 * osmn_parameters() / 1_000_000)
score = stats["metrics"]["Kernel"]["JF"]
baseline = stats["metrics"]["OSMN"]["JF"]
delta = stats["differences"]["OSMN"]["delta"]
assert size_mb == 660 and abs(score - baseline - delta) < 0.0002


def qrpx(w):
    return QR.resize((w, w), Image.Resampling.NEAREST)


def fonts():
    hashes = {
        "regular": "e6be218ae83e61aa8a29990d3cdc401c678c1962188cb9a4a8b6359e4f5e5870",
        "bold": "28c8782ac2b6486958b5dc7610ada7800c53546ff7f36bc65909a876e1cd338e",
        "italic": "ada6b3f451238784e5a5ea75d43efa1eb4329cd75ce65bf047ed2f31b7b5e2f3",
    }
    (HOME / "fonts").mkdir(exist_ok=True, parents=True)
    for style, digest in hashes.items():
        path = HOME / "fonts" / f"lmroman12-{style}.otf"
        if not path.exists():
            url = (
                "https://mirrors.mit.edu/CTAN/fonts/lm/fonts/opentype/public/lm/"
                + path.name
            )
            with urlopen(url, timeout=30) as resp:
                data = resp.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Unexpected font download")
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Unexpected font file")


def clip(name):
    frames = sorted((WORK / name / "JPEGImages").glob("*.jpg"))
    rows = [r for r in record["rows"] if r["sequence"] == name]
    if not rows or len(frames) != rows[0]["frames"]:
        raise ValueError(f"Missing DAVIS frames for {name}")
    return SimpleNamespace(name=name, imgs=frames, N=len(frames), ids=len(rows))


INK = "#172234"
MUTED = "#48566b"
BLUE = "#1853b4"
SEA = "#00796c"
RED = "#a84626"
RULE = "#b6c0cb"
COLORS = np.asarray(
    [
        [255, 255, 255],
        [37, 112, 195],
        [226, 118, 36],
        [20, 151, 131],
        [171, 88, 171],
        [219, 68, 80],
    ],
    "B",
)


@lru_cache(None)
def face(n, kind="r"):
    file = {"r": "lmroman12-regular", "i": "lmroman12-italic", "b": "lmroman12-bold"}[
        kind
    ]
    return ImageFont.truetype(str(HOME / "fonts" / (file + ".otf")), n)


def smooth(x):
    x = max(0, min(1, x))
    return x * x * (3 - 2 * x)


def t(a, xy, text, n=38, kind="r", color=INK, anchor="ms"):
    ImageDraw.Draw(a).text(xy, text, font=face(n, kind), fill=color, anchor=anchor)


def words(a, center, baseline, runs):
    widths = [face(size, kind).getlength(text) for text, size, kind, color in runs]
    x = center - sum(widths) / 2
    edges = [x]
    for (text, size, kind, color), width in zip(runs, widths):
        t(a, (x, baseline), text, size, kind, color, "ls")
        x += width
        edges.append(x)
    return edges


def pagepaper():
    return Image.new("RGB", (1080, 1350), "white")


def stroke(a, x1, x2, y, c=BLUE, alpha=1):
    if alpha <= 0:
        return
    w = round(x2 - x1)
    s = Image.new("RGB", (4 * (w + 6), 68), "white")
    q = ImageDraw.Draw(s)
    pts = [
        (
            4 * (i + 2),
            round(37 - 13 * sin(pi * i / w) - 4 * i / w + 2 * sin(5.4 * i / w)),
        )
        for i in range(round(w * min(alpha, 1)) + 1)
    ]
    q.line(pts, fill=c, width=11, joint="curve")
    a.paste(s.resize((w + 6, 17), Image.Resampling.LANCZOS), (round(x1) - 2, y))


@lru_cache(1)
def title():
    a = pagepaper()
    p = words(
        a,
        540,
        79,
        [("Video segmentation in ", 61, "r", INK), ("1,492 bytes", 61, "i", BLUE)],
    )
    assert p[0] > 23
    return a, p


def evidence_frame(img, raw):
    v = np.asarray(img.convert("L"))
    bg = 255.0 - (255 - v.astype("f")) * 0.065
    bg = bg.astype("B")
    # Almost white replay underneath the unaltered projected labels.
    m = np.repeat(bg[:, :, None], 3, axis=2)
    mask = raw > 0
    shades = COLORS[raw[mask]].astype("f")
    val = v[mask].astype("f")[:, None] / 255
    m[mask] = np.clip(
        shades * (0.80 + val * 0.18) + (255 - shades) * (0.09 + val * 0.18), 0, 255
    ).astype("B")
    edge = mask & ((minimum_filter(raw, 3) != raw) | (maximum_filter(raw, 3) != raw))
    m[edge] = (COLORS[raw[edge]] * 0.69).astype("B")
    return Image.fromarray(m)


def fade(a, b, f):
    if f <= 0:
        return a
    if f >= 1:
        return b
    return Image.blend(a, b, f)


titles = ["Goldfish", "Horse and rider", "Parkour", "Two dogs and a handler"]


class Figure:
    def __init__(self, c, num):
        self.c = c
        self.num = num
        self.N = c.N

    @lru_cache(maxsize=3)  # noqa: B019 - two display frames reuse the same rendered mask
    def visual(self, index):
        f = self.c.imgs[index]
        im = Image.open(f).convert("RGB")
        key = f.stem + ".png"
        lab = load_mask(
            WORK / self.c.name / "Annotations" / key
            if not index
            else WORK / "kernel" / self.c.name / key,
            im.size,
        )
        if not index:
            lab[lab == 255] = 0
        assert lab.max() <= self.c.ids and index == int(f.stem)
        return im.resize((944, 530), Image.Resampling.LANCZOS), evidence_frame(
            im, lab
        ).resize((944, 530), Image.Resampling.LANCZOS)

    def display(self, index, frac=0, opening=1):
        if self.num == 0:
            a = pagepaper()
            opener(a)
        else:
            a, items = title()
            a = a.copy()
            stroke(a, items[1] + 4, items[2] - 2, 85, BLUE, smooth(opening))
        top, bot = self.visual(index)
        a.paste(top, (68, 129))
        a.paste(bot, (68, 736))
        d = ImageDraw.Draw(a)
        d.line((68, 661, 1012, 661), fill="#d8e0e8", width=2)
        extent = (index + frac) / (self.N - 1)
        xx = 68 + round(944 * extent)
        d.line((68, 661, xx, 661), fill=BLUE, width=4)
        d.ellipse((xx - 6, 655, xx + 6, 667), fill=BLUE)
        t(a, (68, 707), "(a)  " + titles[self.num], 36, "r", INK, "ls")
        # t = 0 denotes the annotated frame.
        t(a, (848, 707), "t", 38, "i", INK, "rs")
        t(
            a,
            (865, 707),
            "= " + str(index).rjust(2, "0") + " / " + str(self.N - 1),
            33,
            "r",
            INK,
            "ls",
        )
        failure = self.num == 3 and index >= 44
        if index == 0:
            text = "First-frame annotation"
            c = SEA
        elif failure:
            text = "Prediction error on the grass"
            c = RED
        else:
            text = "Predicted mask"
            c = BLUE
        t(a, (68, 1318), "(b)  " + text, 36, "r", c, "ls")
        if not failure:
            t(
                a,
                (1012, 1318),
                f"{self.c.ids} object" + ("s" if self.c.ids != 1 else ""),
                33,
                "i",
                MUTED,
                "rs",
            )
        return a


def opener(a):
    # Use the same type sizes for the two quantities and label their different units.
    t(a, (270, 65), "1,492 bytes", 61, "b", BLUE)
    t(a, (270, 107), "Maskless · Python source", 31, "r", INK)
    t(a, (528, 74), "vs.", 42, "i", MUTED)
    t(a, (792, 65), f"{size_mb} MB", 61, "r", INK)
    t(a, (792, 107), "OSMN · estimated FP32 weights", 31, "r", INK)


def report():
    a = pagepaper()
    t(a, (540, 98), "Maskless vs. OSMN", 76, "r")
    t(a, (540, 173), "DAVIS 2017 validation · 30 videos · 61 objects", 40, "i", MUTED)
    d = ImageDraw.Draw(a)
    d.line((65, 227, 1015, 227), fill=INK, width=3)
    for x, label, anchor in [
        (79, "Method", "ls"),
        (546, "Size", "ms"),
        (1000, "J&F", "rs"),
    ]:
        t(a, (x, 293), label, 42, "i", INK, anchor)
    d.line((65, 327, 1015, 327), fill=RULE, width=2)
    for i, (method, citation, size, measure, val, color, kind) in enumerate(
        [
            (
                "OSMN",
                "CVPR 2018",
                f"{size_mb} MB",
                "est. FP32 weights",
                baseline,
                INK,
                "r",
            ),
            (
                "Maskless",
                "This work",
                f"{len(src):,} bytes",
                "Python source",
                score,
                BLUE,
                "b",
            ),
        ]
    ):
        y = 421 + 181 * i
        t(a, (79, y), method, 52, kind, color, "ls")
        t(a, (79, y + 55), citation, 36, "i", MUTED, "ls")
        t(a, (546, y), size, 52, kind, color)
        t(a, (546, y + 55), measure, 36, "i", MUTED)
        t(a, (1000, y + 22), f"{val:.2f}", 72, kind, color, "rs")
    d.line((65, 713, 1015, 713), fill=INK, width=3)
    t(a, (540, 855), f"{delta:+.2f} J&F points", 92, "b", BLUE)
    t(a, (540, 939), "above OSMN’s published score", 52, "i")
    t(a, (540, 1055), "Maskless uses no pretrained weights.", 44, "r")
    t(a, (540, 1126), "Size excludes runtimes and dependencies.", 35, "r", MUTED)
    t(
        a,
        (540, 1226),
        "Three validation clips were used in development.",
        33,
        "r",
        MUTED,
    )
    t(a, (540, 1278), "95% bootstrap interval from −4.06 to +6.83.", 33, "r", MUTED)
    return a


def method_card(figs):
    a = pagepaper()
    t(a, (540, 105), "One annotated frame per clip", 64, "r")
    t(a, (540, 192), "No training. No optical flow.", 48, "i", BLUE)
    for i, g in enumerate(figs):
        thumb, mask = g.visual(g.N // 2)
        for y, im in ((274, thumb), (538, mask)):
            a.paste(im.resize((235, 133), Image.Resampling.LANCZOS), (56 + i * 244, y))
        x = 173 + i * 244
        d = ImageDraw.Draw(a)
        d.line((x, 434, x, 507), fill=BLUE, width=3)
        d.line([(x - 12, 495), (x, 508), (x + 12, 495)], fill=BLUE, width=3)
    t(a, (540, 789), "121 candidate patches vote on each label.", 44, "r")
    m = Image.open(ROOT / "film/label-vote.png").convert("RGB")
    m = m.resize((915, round(915 * m.height / m.width)), Image.Resampling.LANCZOS)
    a.paste(m, ((1080 - m.width) // 2, 877))
    t(a, (540, 1121), "Similar patches carry more weight.", 43, "i", BLUE)
    t(a, (540, 1226), "Color and texture help refine the prediction.", 38, "r", MUTED)
    return a


def endpage():
    a = pagepaper()
    t(a, (540, 91), "Scan the entire tracker", 73, "r")
    t(a, (540, 168), "github.com/ZemingL/Maskless", 44, "i", BLUE)
    a.paste(qrpx(918), (81, 200))
    t(a, (540, 1168), "1,492 bytes of Python · NumPy, SciPy and Pillow", 37, "r")
    t(a, (540, 1252), "Inspired by @Trinkle23897 and @MilesCranmer", 38, "i", BLUE)
    t(a, (540, 1310), "Footage adapted from DAVIS 2017 · CC BY-NC 4.0", 31, "r", MUTED)
    return a


def transition(a, b, n=13):
    for k in range(1, n + 1):
        yield fade(a, b, smooth(k / (n + 1)))


def timeline(figs):
    prev = None
    for g in figs:
        first = g.display(0)
        if prev is not None:
            yield from transition(prev, first, 12)
        for j in range(24 if g.num == 0 else 17):
            yield first
        for i in range(1, g.N):
            for f in [0, 0.5]:
                prev = g.display(i, f if i < g.N - 1 else 0)
                yield prev
    for card, hold in [(method_card(figs), 133), (report(), 237), (endpage(), 198)]:
        yield from transition(prev, card, 15)
        for j in range(hold):
            if hold == 237 and j < 47:
                prev = card.copy()
                stroke(prev, 213, 867, 878, BLUE, smooth(j / 46))
            elif hold != 237:
                prev = card
            yield prev


def preview(figs):
    # A silent animated WebP for Markdown readers. Each pair uses the same source index.
    frames = []
    durations = []
    for g in figs[:3]:
        for i in range(0, g.N, 2):
            frame = Image.new("RGB", (1060, 364), "white")
            for j, img in enumerate(g.visual(i)):
                frame.paste(
                    img.resize((526, 296), Image.Resampling.LANCZOS), (534 * j, 0)
                )
            t(frame, (263, 341), titles[g.num], 33, "r")
            t(
                frame,
                (797, 341),
                "Predicted mask" if i else "First-frame annotation",
                33,
                "i",
                BLUE if i else SEA,
            )
            frames.append(frame)
            durations.append(80 if i else 470)
    frames[0].save(
        dest / "preview.webp",
        format="WEBP",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        quality=75,
        method=4,
    )


def proof(figs):
    cards = [
        figs[0].display(15),
        figs[2].display(45),
        method_card(figs),
        report(),
        endpage(),
    ]
    for i, a in enumerate(cards):
        a.resize((540, 675), Image.Resampling.LANCZOS).save(HOME / f"proof{i}.png")
    assert zxingcpp.read_barcode(cards[-1]).bytes == src


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("proof", "video", "preview", "all"), default="all", nargs="?"
    )
    args = parser.parse_args()
    dest.mkdir(exist_ok=True)
    fonts()
    figs = [Figure(clip(name), i) for i, name in enumerate(names)]
    if args.mode == "proof":
        proof(figs)
    if args.mode in ("video", "all"):
        encode(figs)
    if args.mode in ("preview", "all"):
        preview(figs)


def encode(figs):
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1080x1350",
        "-framerate",
        "50",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "5",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-metadata",
        "title=Video segmentation in 1,492 bytes",
        "-metadata",
        "comment=Maskless. Selected DAVIS 2017 videos (Pont-Tuset et al., CC BY-NC 4.0), with predicted masks. Source frames at 25 fps. OSMN scores from DAVIS.",
        str(temp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for n, frame in enumerate(timeline(figs), 1):
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        assert proc.wait() == 0
    print(n, "frames", n / 50, "s", flush=True)
    info = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(temp)]
        )
    )["streams"]
    assert (
        len(info) == 1
        and info[0]["codec_name"] == "h264"
        and info[0]["pix_fmt"] == "yuv420p"
    )
    assert int(info[0]["nb_frames"]) == n and info[0]["avg_frame_rate"] == "50/1"
    for end in (2.96, 1.50, 0.08):
        b = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-ss",
                str(n / 50 - end),
                "-i",
                str(temp),
                "-frames:v",
                "1",
                "-vcodec",
                "png",
                "-f",
                "image2pipe",
                "-",
            ]
        )
        qr = zxingcpp.read_barcode(Image.open(io.BytesIO(b)))
        assert qr is not None and qr.bytes == src
        print("decoded", len(qr.bytes), "bytes at", n / 50 - end, flush=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", str(temp), "-f", "null", "-"],
        check=True,
    )

    temp.replace(final)
    print(final, final.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
