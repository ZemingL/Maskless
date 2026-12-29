"""Render paired predictions and a real source QR with Pillow, NumPy and FFmpeg.

Example, from the project root after scoring the 30 DAVIS 2017 validation videos:
    python film/kernel_demo.py --score SCORE --record results/kernel.json --proof
Drop --proof to encode the 19-second H.264 film. Only mask 00000 is an annotation.
"""
import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / '.work'
SIZE = (1080, 1350)
FPS, TICKS, RESULTS, SCAN = 30, 570, 117, 90
INK, WHITE, DIM, RULE, MINT = '#0c1015', '#f5f7f9', '#a4afbc', '#303a45', '#65f1c0'
PALETTE = np.array([[0, 0, 0], [188, 255, 98], [116, 212, 255], [255, 153, 120],
                    [221, 162, 255], [255, 222, 120], [255, 135, 187]], np.uint8)


def local(path):
    return ROOT / path


@lru_cache(maxsize=48)
def font(size, style):
    mac, face, linux = {
        'title': ('HelveticaNeue.ttc', 1, 'DejaVuSans-Bold.ttf'),
        'body': ('HelveticaNeue.ttc', 10, 'DejaVuSans.ttf'),
        'mono': ('Menlo.ttc', 0, 'DejaVuSansMono.ttf')
    }[style]
    try:
        return ImageFont.truetype('/System/Library/Fonts/' + mac, size, index=face)
    except OSError:
        try:
            return ImageFont.truetype(linux, size)
        except OSError:
            return ImageFont.load_default(size)


def label(d, x, y, text, size, color=WHITE, style='body', anchor='l', limit=1000):
    while size > 15 and font(size, style).getlength(text) > limit:
        size -= 1
    d.text((x, y), text, font=font(size, style), fill=color, anchor=anchor+'m')


def page(tag):
    image = Image.new('RGB', SIZE, INK)
    d = ImageDraw.Draw(image)
    for i, j in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        x, y = 42+i*19, 31+j*19
        d.rectangle((x, y, x+14, y+14), fill=WHITE if i == j == 1 else MINT)
    label(d, 92, 49, 'Maskless', 39, WHITE, 'title')
    label(d, 1038, 49, tag, 26, DIM, 'mono', 'r', 684)
    d.line((42, 95, 1038, 95), fill=RULE, width=2)
    return image, d


def load_mask(path, expected):
    with Image.open(path) as image:
        if image.mode not in ('P', 'L') or image.size != expected:
            raise ValueError(f'Invalid label map {path}')
        return np.array(image)


def paint(rgb, labels):
    # Keep the edges thin and show disconnected regions and false positives.
    fg = labels != 0
    edges = np.zeros(labels.shape, bool)
    vertical = labels[1:] != labels[:-1]
    horizontal = labels[:, 1:] != labels[:, :-1]
    edges[1:] |= vertical
    edges[:-1] |= vertical
    edges[:, 1:] |= horizontal
    edges[:, :-1] |= horizontal
    image = (rgb * np.float32(.76)).astype('B')
    image[fg] = rgb[fg] * np.float32(.58) + PALETTE[labels[fg]] * np.float32(.42)
    ends = edges & fg
    image[ends] = PALETTE[labels[ends]]
    return image


def by_video(record, name):
    values = [r['JF'] * 100 for r in record['rows'] if r['sequence'] == name]
    if not values:
        raise ValueError(f'No score for {name}')
    return sum(values) / len(values)


class Pair:
    def __init__(self, args, name, number):
        self.name = name
        self.frames = sorted((WORK / name / 'JPEGImages').glob('*.jpg'))
        self.length = len(self.frames)
        if self.length < 2 or any(p.stem != f'{i:05}' for i, p in enumerate(self.frames)):
            raise ValueError(f'Expected sequential JPEG frames for {name}')
        with Image.open(self.frames[0]) as image:
            self.shape = image.size
        self.initial = load_mask(WORK / name / 'Annotations' / '00000.png', self.shape)
        self.initial[self.initial == 255] = 0
        self.objects = int(self.initial.max())
        if not 1 <= self.objects < len(PALETTE):
            raise ValueError(f'Choose a clip with 1 to {len(PALETTE)-1} objects')
        self.paths = [args.against / name, args.pred / name]
        self.template, d = page(f'{number:02}/{len(args.clips):02}   {name.upper()}')
        for y, title, subtitle, record, color in (
                (143, args.baseline_name, 'EARLIER VERSION', args.baseline, WHITE),
                (739, 'Kernel', 'NO OPENCV', args.record, MINT)):
            label(d, 42, y, title, 42, color, 'title')
            label(d, 531, y, subtitle, 24, color, 'mono', 'm')
            if record is not None and args.record is not None:
                label(d, 1038, y, f'{by_video(record, name):.1f} J&F', 30, color, 'mono', 'r')
        label(d, 1038, 1315, f'{args.size:,} B  /  PYTHON SOURCE', 24, MINT, 'mono', 'r')
        scale = min(996/self.shape[0], 500/self.shape[1])
        self.scaled = tuple(round(s*scale) for s in self.shape)

    @lru_cache(maxsize=2)
    def assets(self, index):
        path = self.frames[index]
        with Image.open(path) as image:
            rgb = np.asarray(image.convert('RGB'))
        pictures = []
        for folder in self.paths:
            mask = self.initial if index == 0 else load_mask(folder / (path.stem + '.png'), self.shape)
            if mask.max() > self.objects:
                raise ValueError(f'Invalid label in {folder}/{path.stem}.png')
            pictures.append(paint(rgb, mask))
        return rgb, pictures

    def draw(self, index, reveal=1.):
        frame = self.template.copy()
        d = ImageDraw.Draw(frame)
        raw, images = self.assets(index)
        for top, rendered in zip((182, 778), images):
            if reveal < 1:
                x = round(reveal * self.shape[0])
                rendered = rendered.copy()
                rendered[:, x:] = raw[:, x:]
                rendered[:, x:x+3] = PALETTE[1]
            image = Image.fromarray(rendered).resize(self.scaled, Image.Resampling.BILINEAR)
            x, y = (SIZE[0]-image.width)//2, top+(500-image.height)//2
            frame.paste(image, (x, y))
            stop = y+image.height
            d.rectangle((x, stop, x+image.width, stop+3), fill=RULE)
            d.rectangle((x, stop, x+round(image.width*(index+1)/self.length), stop+3), fill=MINT)
        text = 'FIRST FRAME  /  GIVEN MASK' if index == 0 else f'PREDICTED   {index+1:03} / {self.length:03}'
        label(d, 42, 1315, text, 24, DIM, 'mono')
        return frame


def comparison(args, pairs):
    out, d = page('DAVIS 2017   /   VALIDATION')
    label(d, 42, 195, 'One labeled frame.', 84, WHITE, 'title')
    label(d, 42, 295, '30 videos. 61 objects.', 78, MINT, 'title')
    width = (996-12*(len(pairs)-1))//len(pairs)
    h = min(236, round(width*9/16))
    for i, pair in enumerate(pairs):
        still = Image.fromarray(pair.assets(pair.length//2)[1][1])
        still.thumbnail((width, h), Image.Resampling.LANCZOS)
        out.paste(still, (42+i*(width+12)+(width-still.width)//2, 390+(h-still.height)//2))
    refs = json.loads((ROOT/'cnn/summary.json').read_text())['val30']
    scores = [('Kernel', args.score), (args.baseline_name, args.baseline['JF']),
              ('OSMN', refs['OSMN']['JF']), ('OSVOS', refs['OSVOS']['JF'])]
    label(d, 42, 675, 'J&F   /   HIGHER IS BETTER', 26, DIM, 'mono')
    for i, (name, score) in enumerate(scores):
        y = 755 + i*104
        color = MINT if i == 0 else WHITE
        label(d, 42, y, name, 40, color, 'title', limit=260)
        d.rectangle((330, y-12, 854, y+12), fill=RULE)
        d.rectangle((330, y-12, 330+round(524*score/100), y+12), fill=color if i == 0 else DIM)
        label(d, 1038, y, f'{score:.2f}', 40, color, 'mono', 'r')
    label(d, 42, 1193, 'Exploratory comparison on the full DAVIS validation set.', 32)
    label(d, 42, 1253, 'CNN scores from the DAVIS per-object tables.', 30, DIM)
    return out


def scan(args):
    out, d = page(f'{args.size:,} BYTES   /   SOURCE')
    label(d, 42, 196, 'Scan the Python code.', 79, WHITE, 'title')
    with Image.open(args.qr) as qr:
        if qr.width != qr.height:
            raise ValueError('Expected a square QR image')
        # film/qr.py renders at nine pixels per module, including the quiet zone.
        modules = qr.width//9 if qr.width % 9 == 0 else 1
        width = (905//modules)*modules
        rendered = qr.convert('RGB').resize((width, width), Image.Resampling.NEAREST)
        out.paste(rendered, ((SIZE[0]-width)//2, 272+(906-width)//2))
    label(d, 540, 1232, 'The QR contains the tracker source.', 36, MINT, 'title', 'm')
    label(d, 540, 1290, 'Python and installed dependencies are separate.', 29, DIM, 'body', 'm')
    return out


def frames(args, pairs, result, qr):
    lengths = np.array([pair.length for pair in pairs])
    spare = TICKS-RESULTS-SCAN-int(lengths.sum())
    if spare < 0:
        raise ValueError('Selected videos cannot fit without skipping frames. Choose shorter clips.')
    counts = lengths+np.diff(np.rint(np.linspace(0, spare, len(pairs)+1))).astype(int)
    for pair, count in zip(pairs, counts):
        hold = min(21, count-pair.length+1)
        for i in range(hold):
            t = min(1., (i+1)/max(1, hold*.68))
            yield pair.draw(0, t*t*(3-2*t)).tobytes()
        for i in range(count-hold):
            yield pair.draw(1+i*(pair.length-1)//(count-hold)).tobytes()
    for still, ticks in [(result, RESULTS), (qr, SCAN)]:
        rgb = still.tobytes()
        for _ in range(ticks):
            yield rgb


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clips', nargs='+', default=['gold-fish', 'parkour', 'soapbox'])
    p.add_argument('--source', type=local, default=ROOT/'kernel.py')
    p.add_argument('--pred', type=local, default=WORK/'kernel')
    p.add_argument('--against', type=local, default=WORK/'vote', help='Earlier vote or DIS mask directory')
    p.add_argument('--baseline', choices=['vote', 'motion'], help='Earlier implementation, inferred from the directory by default')
    p.add_argument('--qr', type=local, default=ROOT/'film/kernel.png')
    p.add_argument('--out', type=local, default=ROOT/'film/Kernel.mp4')
    p.add_argument('--score', type=float, required=True, help='Full DAVIS 2017 val J&F, 0 to 100')
    p.add_argument('--record', type=local, help='Optional full validation bench.py JSON for clip scores')
    p.add_argument('--proof', action='store_true')
    args = p.parse_args()
    if not 0 <= args.score <= 100 or len(args.clips) > 4 or len(set(args.clips)) != len(args.clips):
        p.error('Use a percentage and one to four distinct clips.')
    source = args.source.read_bytes()
    args.size = len(source)
    algorithm = args.baseline or args.against.name
    if algorithm not in ('vote', 'motion'):
        p.error('Specify --baseline vote or --baseline motion for a custom comparison directory.')
    args.baseline_name, earlier = {
        'vote': ('Patch voting', 'transport/vote.json'),
        'motion': ('DIS flow', 'motion.json')
    }[algorithm]
    args.baseline = json.loads((ROOT/'results'/earlier).read_text())
    if args.record:
        args.record = json.loads(args.record.read_text())
        if (args.record['sha256'] != hashlib.sha256(source).hexdigest()
                or abs(args.record['JF'] - args.score) > .005 or args.record['every'] != 1
                or {(r['sequence'], r['object']) for r in args.record['rows']} !=
                   {(r['sequence'], r['object']) for r in args.baseline['rows']}):
            p.error('Tracker, score or object set does not match the validation record.')
    pairs = [Pair(args, name, i+1) for i, name in enumerate(args.clips)]
    export(args, pairs, comparison(args, pairs), scan(args))


def export(args, pairs, result, qr):
    if args.proof:
        previews = [pair.draw(pair.length*2//3) for pair in pairs]+[result, qr]
        sheet = Image.new('RGB', (280*len(previews), 350), INK)
        for i, image in enumerate(previews):
            sheet.paste(image.resize((280,350), Image.Resampling.LANCZOS), (i*280, 0))
        path = WORK/'film'/(args.out.stem.lower()+'_proof.jpg')
        path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(path, quality=96)
        print(path)
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_name(args.out.stem+'.partial.mp4')
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
               '-s', '1080x1350', '-framerate', str(FPS), '-i', '-', '-an', '-c:v', 'libx264',
               '-threads', '3', '-crf', '16', '-preset', 'fast', '-pix_fmt', 'yuv420p',
               '-movflags', '+faststart', str(temp)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for data in frames(args, pairs, result, qr):
            proc.stdin.write(data)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('FFmpeg failed')
    temp.replace(args.out)
    print(args.out)


if __name__ == '__main__':
    main()
