"""Render a 4:5 silent film from DAVIS frames and stored label maps.

The RGB stream and full-size predictions are read from disk. Only frame 00000
is allowed to load the annotation. Model execution and scoring are separate.
"""
from __future__ import annotations
import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".work"
W, H, FPS = 1080, 1350, 30
BACKGROUND = "#0c0e13"
PANEL = "#12151e"
FG = "#f7f8fb"
MUTED = "#a5b0c1"
LINE = "#323744"
ACCENT = "#bdff62"
HIGHLIGHTS = ("#bdff62", "#74d4ff", "#ff9978", "#dda2ff", "#ffde78", "#f2b3c6")
COLORS = np.array([[0, 0, 0]] + [[int(h[i:i+2], 16) for i in (1, 3, 5)]
                                  for h in HIGHLIGHTS], dtype=np.uint8)
DEV = {"blackswan", "bmx-trees", "libby"}
# Editorial copy. This list does not enter prediction or scoring.
CLIP_TITLES = {
    "libby": "Follow the dog.",
    "blackswan": "Trace the swan.",
    "bmx-trees": "Keep the rider and bike apart.",
    "dogs-jump": "Where tracking fails.",
    "gold-fish": "Five fish. One labeled frame.",
    "judo": "Watch the two athletes.",
    "horsejump-high": "Follow horse and rider.",
    "car-roundabout": "Follow the moving car.",
    "paragliding-launch": "Three masks. One take.",
    "breakdance": "Follow the spin.",
    "dance-twirl": "Follow the spin.",
    "parkour": "Follow the jump.",
}
ENGINE = "Python + NumPy + OpenCV DIS"
NOTE = "No pretrained weights"


def local(path):
    return path if path.is_absolute() else ROOT / path


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pred", type=Path, default=Path(".work/demo"))
    p.add_argument("--clips", nargs="+", default=["libby", "bmx-trees", "blackswan"])
    p.add_argument("--source", type=Path, help="actual Python tracker to measure")
    p.add_argument("--bytes", type=int, help="explicit payload size, excluding dependencies")
    p.add_argument("--score", type=float, help="J&F in percentage points")
    p.add_argument("--subset", choices=("heldout27", "val30"), default="heldout27")
    p.add_argument("--compare", nargs="*", default=["OSMN", "OSVOS"])
    p.add_argument("--out", type=Path, default=Path(".work/film/preview.mp4"))
    p.add_argument("--against", type=Path, help="show the matching earlier DIS output above the vote result")
    p.add_argument("--qr", type=Path, help="append a three-second full-source QR card")
    p.add_argument("--proof", action="store_true", help="only write a temporary contact sheet")
    p.add_argument("--duration", type=float, default=16, help="total duration in seconds")
    args = p.parse_args()
    args.pred, args.out = local(args.pred), local(args.out)
    if args.source:
        size = local(args.source).stat().st_size
        if args.bytes is not None and args.bytes != size:
            p.error("The byte count differs from --source.")
        args.bytes = size
    if args.bytes is not None and args.bytes <= 0:
        p.error("The byte count must be positive.")
    if args.score is not None and not 0 <= args.score <= 100:
        p.error("Use a percentage score from 0 to 100.")
    if len(args.clips) > 4 or len(set(args.clips)) != len(args.clips):
        p.error("Choose one to four distinct sequences.")
    if args.pred.name == "demo" and not set(args.clips) <= DEV:
        p.error("Pilot renders only use the three development clips.")
    if args.pred.name == "demo" and args.score is not None:
        p.error("Pilot frames cannot accompany a final benchmark claim.")
    if not 12 <= args.duration <= 30:
        p.error("Choose a duration from 12 to 30 seconds.")
    return args


@lru_cache(None)
def font(size, style="normal"):
    face, index, fallback = {
        "normal": ("HelveticaNeue.ttc", 10, "DejaVuSans.ttf"),
        "bold": ("HelveticaNeue.ttc", 1, "DejaVuSans-Bold.ttf"),
        "mono": ("Menlo.ttc", 0, "DejaVuSansMono.ttf"),
        "monoBold": ("Menlo.ttc", 1, "DejaVuSansMono-Bold.ttf"),
    }[style]
    try:
        return ImageFont.truetype("/System/Library/Fonts/" + face, size, index=index)
    except OSError:
        return ImageFont.truetype(fallback, size)


def put(draw, point, text, size, color=FG, style="normal", align="l", limit=0):
    while limit and size > 14 and font(size, style).getlength(text) > limit:
        size -= 1
    draw.text(point, text, fill=color, font=font(size, style), anchor=align + "m")


def rule(draw, y):
    draw.line((42, y, W - 42, y), fill=LINE, width=2)


def banner(im, size, number=None, total=None):
    d = ImageDraw.Draw(im)
    for x, y in ((0, 0), (1, 0), (0, 1)):
        d.rectangle((44 + x * 18, 41 + y * 18, 57 + x * 18, 54 + y * 18), fill=ACCENT)
    d.rectangle((62, 59, 75, 72), fill=FG)
    put(d, (91, 56), "Maskless", 38, style="bold")
    if number is not None:
        put(d, (540, 57), "FIRST FRAME LABELED", 22, MUTED, "mono", "m")
    if size:
        put(d, (1038, 57), f"{size:,} bytes", 31, ACCENT, "monoBold", "r")
    else:
        put(d, (1038, 57), "PILOT", 27, ACCENT, "monoBold", "r")
    rule(d, 106)
    rule(d, 1261)
    put(d, (42, 1305), ENGINE, 28, MUTED, "normal")
    put(d, (1038, 1305), NOTE, 28, ACCENT, "normal", "r")


def load_labels(path, shape):
    with Image.open(path) as im:
        if im.mode not in ("L", "P"):
            raise ValueError(f"Expected L/P label map in {path}, got {im.mode}")
        mask = np.array(im)
    if shape != mask.shape:
        raise ValueError(f"Expected {shape} for {path}, got {mask.shape}")
    return mask


class Clip:
    def __init__(self, args, name, number):
        self.name = name
        self.number = number
        self.count = len(args.clips)
        self.args = args
        self.frames = sorted((WORK / name / "JPEGImages").glob("*.jpg"))
        self.length = len(self.frames)
        if self.length < 2 or any(x.stem != f"{i:05}" for i, x in enumerate(self.frames)):
            raise ValueError(f"Missing or nonconsecutive RGB frames for {name}")
        with Image.open(self.frames[0]) as im:
            self.shape = im.height, im.width
        self.first = load_labels(WORK / name / "Annotations" / "00000.png", self.shape)
        self.first[self.first == 255] = 0
        self.n = int(self.first.max())
        if not 1 <= self.n <= len(HIGHLIGHTS):
            raise ValueError(f"Unsupported object count in first frame of {name}")
        self.maps = [args.pred / name / (x.stem + ".png") for x in self.frames]
        self.y = 264
        self.w = W
        self.h = min(642, round(W * self.shape[0] / self.shape[1]))
        self.w = round(self.h * self.shape[1] / self.shape[0])
        self.end = self.y + self.h
        self.mh = 294
        self.mw = round(self.mh * self.shape[1] / self.shape[0])
        self.mask_x = W - 42 - self.mw
        self.mask_y = (self.end + 1261 - self.mh) // 2
        self.background = Image.new("RGB", (W, H), BACKGROUND)
        banner(self.background, args.bytes, number, self.count)
        d = ImageDraw.Draw(self.background)
        title = CLIP_TITLES.get(name, "Track each object." if self.n > 1 else "Follow the object.")
        put(d, (40, 187), title, 76, FG, "bold", limit=998)
        put(d, (43, self.mask_y + 36), f"DAVIS 2017    {number:02}/{self.count:02}", 22, MUTED, "mono")
        put(d, (43, self.mask_y + 81), name, 37, FG, "bold", limit=self.mask_x-68)
        for k in range(self.n):
            x = 44 + k * 77
            d.rounded_rectangle((x, self.mask_y + 125, x+63, self.mask_y+168), radius=8,
                                fill=HIGHLIGHTS[k])
            put(d, (x+32, self.mask_y + 147), f"{k+1:02}", 22, BACKGROUND, "monoBold", "m")
        self.tile = Image.new("RGB", (self.mw, self.mh), PANEL)
        t = ImageDraw.Draw(self.tile)
        for x in range(0, self.mw, 27):
            for y in range(0, self.mh, 27):
                t.ellipse((x-1, y-1, x+1, y+1), fill="#38404d")
        self.tile = np.array(self.tile)

    @lru_cache(8)
    def assets(self, ix):
        rgb = cv2.imread(str(self.frames[ix]), cv2.IMREAD_COLOR)
        if rgb is None or rgb.shape[:2] != self.shape:
            raise ValueError(f"Invalid frame {self.frames[ix]}")
        labels = self.first if ix == 0 else load_labels(self.maps[ix], self.shape)
        if labels.max() > self.n:
            raise ValueError(f"Unexpected label ID in {self.maps[ix]}")
        rgb = cv2.cvtColor(cv2.resize(rgb, (self.w, self.h), interpolation=cv2.INTER_CUBIC),
                           cv2.COLOR_BGR2RGB)
        small = cv2.resize(labels, (self.mw, self.mh), interpolation=cv2.INTER_NEAREST)
        tile = self.tile.copy()
        tile[small > 0] = COLORS[small[small > 0]]
        label = cv2.resize(labels, (self.w, self.h), interpolation=cv2.INTER_NEAREST)
        # Background detail stays visible, including through partial occlusions.
        visual = cv2.addWeighted(rgb, .69, np.full_like(rgb, (9, 17, 28)), .31, 0)
        fg = label > 0
        visual[fg] = cv2.addWeighted(rgb, .63, COLORS[label], .37, 0)[fg]
        for k in range(1, self.n + 1):
            border = cv2.morphologyEx((label == k).astype(np.uint8), cv2.MORPH_GRADIENT,
                                      np.ones((3, 3), np.uint8))
            visual[border > 0] = COLORS[k]
        return rgb, visual, tile

    def image(self, ix, reveal=1):
        out = self.background.copy()
        raw, main, mask = self.assets(ix)
        d = ImageDraw.Draw(out)
        if reveal < 1:
            i, j = round(self.w*reveal), round(self.mw*reveal)
            main, mask = main.copy(), mask.copy()
            main[:, i:] = raw[:, i:]
            mask[:, j:] = self.tile[:, j:]
            main[:, i:i+3] = COLORS[1]
        out.paste(Image.fromarray(main), ((W-self.w)//2, self.y))
        out.paste(Image.fromarray(mask), (self.mask_x, self.mask_y))
        d.rectangle((0, self.end, W, self.end+5), fill=LINE)
        d.rectangle((0, self.end, round((ix+1)/self.length*W), self.end+5), fill=ACCENT)
        first = ix == 0
        label = ("Given mask" if first else "Predicted mask") + ("s" if self.n > 1 else "")
        put(d, (43, self.mask_y+218), label, 34, ACCENT if first else FG, "bold", limit=self.mask_x-70)
        put(d, (43, self.mask_y+269), f"FRAME  {ix+1:03} / {self.length:03}", 23, MUTED, "mono")
        return out


class Comparison(Clip):
    """Synchronize two real prediction directories on the same decoded frames."""
    def __init__(self, args, name, number):
        import copy
        super().__init__(args, name, number)
        prior = copy.copy(args)
        prior.pred = local(args.against)
        self.other = Clip(prior, name, number)
        self.ratings = json.loads((ROOT/"results/transport/summary.json").read_text())["validation"]
        measured = self.ratings["metrics"]["Vote"]["JF"]
        if args.subset != "val30" or args.score != measured:
            raise ValueError("Use the measured Vote score with the full validation set.")
        self.base = Image.new("RGB", (W,H), BACKGROUND)
        d = ImageDraw.Draw(self.base)
        put(d,(34,44),"Maskless",38,FG,"bold")
        put(d,(1040,44),name+"   /   DAVIS 2017",27,MUTED,"mono","r")
        rule(d,87)
        for key,txt,offset,color in (("DIS","DIS optical flow",0,MUTED),
                                     ("Vote","Patch votes  /  No optical flow",598,ACCENT)):
            rating = self.ratings["per_video"][key][name]
            put(d,(34,134+offset),txt,39,color,"bold",limit=736)
            put(d,(1040,134+offset),f"{rating:.1f} J&F",34,color,"monoBold","r")
        put(d,(34,1313),"ONE LABELED FRAME",25,FG,"mono")
        put(d,(1040,1313),f"{args.bytes:,} B   /   NUMPY + OPENCV",25,MUTED,"mono","r")

    def image(self, ix, reveal=1):
        out = self.base.copy()
        d = ImageDraw.Draw(out)
        w = 892
        for clip, top in ((self.other,177),(self,775)):
            frame, overlay, _ = clip.assets(ix)
            if reveal < 1:
                x = round(reveal*clip.w)
                overlay = overlay.copy()
                overlay[:,x:] = frame[:,x:]
                overlay[:,x:x+3] = COLORS[1]
            scaled = cv2.resize(overlay,(w,502), interpolation=cv2.INTER_AREA)
            out.paste(Image.fromarray(scaled),((W-w)//2,top))
            x0=(W-w)//2
            d.rectangle((x0,top+502,x0+w,top+505),fill=LINE)
            d.rectangle((x0,top+502,x0+round((ix+1)/self.length*w),top+505),fill=ACCENT)
        return out


def result(args, pictures):
    im = Image.new("RGB", (W, H), BACKGROUND)
    banner(im, args.bytes)
    d = ImageDraw.Draw(im)
    header = "One labeled frame." if args.score is None else "How well did it track?"
    put(d, (42, 201), header, 79, FG, "bold", limit=992)
    if args.score is None:
        put(d, (42, 300), "Then just the video.", 80, ACCENT, "bold", limit=990)
    else:
        scope = "27 videos   /   57 objects" if args.subset == "heldout27" else "30 videos   /   61 objects"
        put(d, (45, 294), "DAVIS 2017   /   "+scope, 29, MUTED, "mono", limit=980)
    n = len(pictures)
    width = (996 - 12 * (n-1)) // n
    height = min(286, round(width * 9/16))
    for k, pic in enumerate(pictures):
        w = min(width, int(height*16/9))
        x = 42 + k*(width+12) + (width-w)//2
        im.paste(pic.resize((w, height), Image.Resampling.LANCZOS), (x, 370))
    if args.score is None:
        for i, text in enumerate(["01   Read the first mask.", "02   Estimate motion.", "03   Propagate the labels."]):
            put(d, (43, 739+113*i), text, 52, FG, "normal")
        put(d, (43, 1159), "DAVIS 2017   /   SELECTED PILOT CLIPS", 24, MUTED, "mono")
        return im
    refs = json.loads((ROOT / "cnn" / "summary.json").read_text())[args.subset]
    is_vote = args.source and args.source.name == "vote.py"
    if is_vote:
        scope = "validation" if args.subset == "val30" else "excluding_pilot"
        refs["DIS"] = json.loads((ROOT/"results/transport/summary.json").read_text())[scope]["metrics"]["DIS"]
    vals = [("Vote" if is_vote else "Maskless", args.score)] + [(name, refs[name]["JF"]) for name in args.compare]
    if len(vals) > 5:
        raise ValueError("At most four references fit on the end card.")
    pos = 410 + height
    put(d, (43,pos), "J&F   /   HIGHER IS BETTER", 24, MUTED, "mono")
    step = min(128, (1066-pos)/len(vals))
    for i, (name, value) in enumerate(vals):
        y = round(pos+step*(i+.78))
        col = ACCENT if i == 0 else FG
        put(d, (42,y), name, 40, col, "bold", limit=215)
        d.rectangle((275, y-11, 864, y+11), fill=LINE)
        d.rectangle((275, y-11, 275+round(value*5.89), y+11), fill=col if not i else MUTED)
        put(d, (1038,y), f"{value:.2f}", 42, col, "monoBold", "r")
    put(d, (43,1132), "First-frame masks given. Predictions scored at 480p.", 30, FG, limit=990)
    note = "DIS is the earlier tracker. CNN scores from DAVIS." if is_vote else "Exploratory comparison. CNN scores from DAVIS."
    put(d, (43,1186), note, 28, MUTED, limit=990)
    return im


def scan_card(args):
    im = Image.new("RGB", (W, H), BACKGROUND)
    banner(im, args.bytes)
    d = ImageDraw.Draw(im)
    put(d, (42, 192), "Scan the source code.", 76, FG, "bold", limit=990)
    with Image.open(local(args.qr)) as source:
        side = source.width // 9 * (900 // (source.width // 9))
        pixels = source.convert("RGB").resize((side, side), Image.Resampling.NEAREST)
        im.paste(pixels, ((W-side)//2, 266+(900-side)//2))
    put(d, (540,1198), "Plain Python text   /   Requires NumPy and OpenCV", 30, MUTED, "normal", "m", 995)
    return im


def frame_index(i, n, length):
    intro = min(round(.74 * FPS), n // 4, n - length + 1)
    if i < intro:
        t = min(1., (i+1) / max(1., .58*intro))
        return 0, t*t*(3-2*t)
    return min(length - 1, 1 + int((length - 1) * (i - intro) / (n - intro))), 1.


def main():
    global ENGINE, NOTE
    args = parse()
    if args.source and args.source.name == "vote.py":
        ENGINE = "49 patch votes   /   No optical flow"
        NOTE = "No pretrained weights"
    cv2.setNumThreads(1)
    clip_type = Comparison if args.against else Clip
    clips = [clip_type(args, name, i+1) for i, name in enumerate(args.clips)]
    total = round(args.duration * FPS)
    ending = round((3.9 if args.score is not None else 2.7) * FPS)
    # Each prediction is shown at least once. Allocate the remaining time
    # to short holds on the first frame, then evenly across the clips.
    lengths = np.array([clip.length for clip in clips])
    scan = 3 * FPS if args.qr else 0
    spare = total - ending - scan - int(lengths.sum())
    if spare < 0:
        minimum = (ending + scan + int(lengths.sum())) / FPS
        raise ValueError(f"Choose fewer clips or increase --duration to at least {minimum:.2f} s.")
    counts = lengths + np.diff(np.rint(np.linspace(0, spare, len(clips)+1))).astype(int)
    for n, c in zip(counts, clips):
        shown = {frame_index(i, n, c.length)[0] for i in range(n)}
        assert shown == set(range(c.length))
    pics = [Image.fromarray(clip.assets(max(1, clip.length // 3))[1]) for clip in clips]
    card = result(args, pics)
    proof = WORK / "film" / "proof.jpg"
    proof.parent.mkdir(parents=True, exist_ok=True)
    thumb_w, thumb_h = 320, 400
    sheet = Image.new("RGB", ((1+len(clips))*thumb_w, 2*thumb_h), BACKGROUND)
    for k,c in enumerate(clips):
        for j,frame in enumerate((0,(c.length*2)//3)):
            sheet.paste(c.image(frame).resize((thumb_w,thumb_h), Image.Resampling.LANCZOS),
                        (k*thumb_w,j*thumb_h))
    sheet.paste(card.resize((thumb_w,thumb_h), Image.Resampling.LANCZOS), (len(clips)*thumb_w,0))
    sheet.paste(clips[-1].image(clips[-1].length-1).resize((thumb_w,thumb_h),Image.Resampling.LANCZOS),
                (len(clips)*thumb_w,thumb_h))
    sheet.save(proof, quality=95)
    if args.qr:
        scan_card(args).resize((400,500),Image.Resampling.LANCZOS).save(proof.with_name("scan.jpg"))
    print(proof, flush=True)
    if args.proof:
        return
    args.out.parent.mkdir(exist_ok=True, parents=True)
    dest = args.out.with_name(args.out.stem+".partial.mp4")
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt",
               "rgb24", "-s", f"{W}x{H}", "-framerate", str(FPS), "-i", "-", "-an",
               "-vcodec", "libx264", "-threads", "3", "-preset", "fast", "-crf", "16",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dest)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for clip, n in zip(clips, counts):
            print(clip.name, clip.length, "source frames", n, "output frames", flush=True)
            for i in range(n):
                proc.stdin.write(clip.image(*frame_index(i, n, clip.length)).tobytes())
        raw = card.tobytes()
        for _ in range(ending):
            proc.stdin.write(raw)
        if scan:
            raw = scan_card(args).tobytes()
            for _ in range(scan):
                proc.stdin.write(raw)
        proc.stdin.close()
        if proc.wait():
            sys.exit("FFmpeg failed")
    dest.replace(args.out)
    print(args.out)


if __name__ == "__main__":
    main()
