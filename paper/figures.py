"""Build the three manuscript figures from archived scores and saved label maps.

Run with python paper/figures.py from the repository root. For the plot alone,
pass --scores-only. The montage replays the local-only variant on dogs-jump.
"""

import argparse
from pathlib import Path

import numpy as np
from ablations import ROOT, variant
from analyze import stratify, video_rows
from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from bench import segment

OUTPUT = Path("paper/figures")
DATA = Path(".work")
INK = "#172639"
BLUE = "#194FA4"
QUIET = "#50647A"
RULE = "#D2DDE9"
PALETTE = np.array(
    [
        [244, 247, 251],
        [38, 104, 188],
        [226, 125, 44],
        [20, 151, 131],
        [158, 84, 171],
        [217, 69, 85],
    ],
    "B",
)


def page(name, title, h):
    c = Canvas(
        str(OUTPUT / f"{name}.pdf"),
        pagesize=(470, h),
        invariant=True,
        pageCompression=1,
    )
    c.setTitle(title)
    c.setAuthor("Zeming Liu")
    return c


def label(c, x, y, s, size=9, color=INK, align="center", bold=False):
    c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    c.setFillColor(HexColor(color))
    {"center": c.drawCentredString, "right": c.drawRightString, "left": c.drawString}[
        align
    ](x, y, s)


def frame(c, name, i, mode, x, y, w, h):
    if mode == "rgb":
        c.drawImage(str(DATA / name / "JPEGImages" / f"{i:05}.jpg"), x, y, w, h)
        return
    folder = {
        "truth": DATA / name / "Annotations",
        "full": DATA / "kernel" / name,
        "local": DATA / "paper" / "local-output" / name,
    }[mode]
    a = np.asarray(Image.open(folder / f"{i:05}.png"))
    rgb = Image.fromarray(PALETTE[np.where(a == 255, 0, a)])
    c.drawImage(ImageReader(rgb), x, y, w, h)


def montages():
    n = "gold-fish"
    w, h = 115.25, 64.8
    c = page("gold-fish", "Five identities from a single annotation", 149)
    for j, i in enumerate([0, 15, 33, 56]):
        x = j * (w + 3)
        frame(c, n, i, "rgb", x, 84, w, h)
        frame(c, n, i, "truth" if not i else "full", x, 16.5, w, h)
        label(
            c,
            x + w / 2,
            3.4,
            f"Frame {i}   /   " + ("prediction" if i else "input mask"),
            8.6,
            BLUE if i else INK,
        )
    c.save()

    n = "dogs-jump"
    segment((n, variant("local"), {}, 1, "paper/local-output"))
    c = page(n, "Object-level motion compatibility on dogs-jump", 150)
    for j, (mode, caption) in enumerate(
        [
            ("rgb", "Video"),
            ("truth", "Ground truth"),
            ("local", "Local votes only"),
            ("full", "Core"),
        ]
    ):
        x = j * (w + 3)
        label(c, x + w / 2, 141, caption, 9, BLUE if j == 3 else INK, bold=j == 3)
        for i, y in [(33, 68.1), (52, 0.5)]:
            frame(c, n, i, mode, x, y, w, h)
    c.save()


def plot():
    c = page("count", "DAVIS validation score difference by object count", 140)
    X = lambda v: 105 + (v + 45) * 3.79
    rows = video_rows(True)
    means = stratify(True)

    def line(x1, y1, x2, y2, color=RULE, width=0.5):
        c.setLineWidth(width)
        c.setStrokeColor(HexColor(color))
        c.line(x1, y1, x2, y2)

    label(c, 0, 130, "Objects", 8.5, QUIET, "left", True)
    label(c, 63, 130, "Videos", 8.5, QUIET, bold=True)
    label(c, 257, 130, "Refined minus OSMN  /  J&F points", 8.5, QUIET, bold=True)
    label(c, 469, 130, "Mean", 8.5, QUIET, "right", True)
    line(0, 123, 470, 123, INK, 0.7)
    for tick in range(-40, 31, 10):
        x = X(tick)
        line(x, 18, x, 123, QUIET if not tick else RULE, 0.9 if not tick else 0.4)
        label(c, x, 5, str(tick) if tick <= 0 else f"+{tick}", 8.3, QUIET)
    for j, n in enumerate((1, 2, 3, 5)):
        y = 109 - 26 * j
        data = sorted(a - b for _, count, a, b in rows if count == n)
        label(c, 16, y - 3.3, str(n), 9.4, INK, bold=True)
        label(c, 63, y - 3.3, str(len(data)), 9.3, QUIET)
        line(0, y - 13, 470, y - 13)
        off = []
        for diff in data:
            x = X(diff)
            shift = next(
                v
                for v in (0, 6, -6, 9, -9)
                if all((x - xx) ** 2 + (v - vv) ** 2 > 28 for xx, vv in off)
            )
            off.append((x, shift))
            c.setFillColor(HexColor("#597793"))
            c.circle(x, y + shift, 2.5, fill=1, stroke=0)
        mean = means[str(n)]["delta"]
        x = X(mean)
        c.setFillColor(HexColor(BLUE))
        c.setStrokeColor(HexColor("#FFFFFF"))
        c.setLineWidth(0.85)
        c.rect(x - 1.95, y - 9, 3.9, 18, stroke=1, fill=1)
        label(c, 469, y - 3.4, f"{mean:+.2f}", 9.6, BLUE, "right", True)
    c.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores-only", action="store_true")
    args = parser.parse_args()
    if Path.cwd() != ROOT:
        parser.error("Run from the repository root")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plot()
    if not args.scores_only:
        montages()
