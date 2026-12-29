"""Show unseen SegTrack v2 videos with human masks and frozen model predictions."""
import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from kernel_demo import (ROOT, WORK, WHITE, DIM, MINT, Pair, by_video, export,
                         label, load_mask, page, paint, scan)


class ExternalPair(Pair):
    def __init__(self, args, name, i):
        self.name = name
        meta = args.manifest[name]
        folder = WORK/'transfer'/'processed'/name
        self.frames = [folder/'frames'/filename for filename in meta['images']]
        self.length = len(self.frames)
        with Image.open(self.frames[0]) as image:
            self.shape = image.size
        self.truth = folder/'annotations'
        self.pred = WORK/'kernel-transfer'/name
        self.template, d = page(f"SEGTRACK V2    {i:02}/{len(args.clips):02}   {name.replace('_', ' ').upper()}")
        label(d, 42, 143, 'Human mask', 42, WHITE, 'title')
        label(d, 1038, 143, 'REFERENCE', 26, DIM, 'mono', 'r')
        label(d, 42, 739, 'Prediction', 42, MINT, 'title')
        label(d, 530, 739, 'NO RETRAINING', 23, MINT, 'mono', 'm')
        label(d, 1038, 739, f'{by_video(args.record,name):.1f} J&F', 30, MINT, 'mono', 'r')
        label(d, 1038, 1315, f'{args.size:,} B  /  NO OPENCV', 24, MINT, 'mono', 'r')
        scale = min(996/self.shape[0], 500/self.shape[1])
        self.scaled = tuple(round(side*scale) for side in self.shape)

    @lru_cache(maxsize=2)
    def assets(self, index):
        with Image.open(self.frames[index]) as im:
            rgb = np.asarray(im.convert('RGB'))
        key = f'{index:05}.png'
        truth = load_mask(self.truth/key, self.shape)
        pred = load_mask(self.pred/key, self.shape) if index else truth
        return rgb, [paint(rgb, truth), paint(rgb, pred)]


def summary(args):
    out, d = page('SEGTRACK V2    /    TRANSFER')
    label(d, 42, 202, 'Same code. New videos.', 78, WHITE, 'title', limit=980)
    label(d, 42, 302, 'One mask at the start of each clip.', 45, DIM)
    label(d, 42, 432, '14 VIDEOS    /    24 OBJECTS    /    976 FRAMES', 31, MINT, 'mono', limit=984)
    groups = args.record['groups']
    for i, (text, score) in enumerate([('All objects', args.record['JF']),
            ('Appearance change', groups['appearance_change']['JF']),
            ('Motion blur', groups['motion_blur']['JF']),
            ('Occlusion', groups['occlusion']['JF'])]):
        y = 581 + 133*i
        color = MINT if not i else WHITE
        label(d, 42, y, text, 46, color, 'title', limit=720)
        label(d, 1038, y, f'{score:.2f}', 50, color, 'mono', 'r')
    label(d, 42, 1160, 'J&F scored on each object. Groups overlap.', 34, DIM)
    label(d, 42, 1234, 'Project evaluation using SegTrack v2 annotations.', 32, DIM)
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--clips', nargs='+', default=['bird_of_paradise','drift','cheetah'])
    p.add_argument('--proof', action='store_true')
    args = p.parse_args()
    args.out = ROOT/'film/Transfer.mp4'
    args.record = json.loads((ROOT/'results/kernel/transfer.json').read_text())
    args.manifest = json.loads((WORK/'transfer/manifest.json').read_text())
    args.qr = ROOT/'film/kernel.png'
    src = (ROOT/'kernel.py').read_bytes()
    args.size = len(src)
    if hashlib.sha256(src).hexdigest() != args.record['sha256'] or args.record['stride'] != 1:
        p.error('Use the frozen program and its full-rate transfer evaluation.')
    pairs = [ExternalPair(args,name,i+1) for i,name in enumerate(args.clips)]
    export(args, pairs, summary(args), scan(args))
