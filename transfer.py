"""One-shot transfer and temporal stress tests on a separate video collection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from bench import read_frame
from external_data import load, names
from metrics import frame_scores

ROOT = Path(__file__).resolve().parent
GROUPS = {
    "motion_blur": "cheetah monkeydog hummingbird worm bmx",
    "appearance_change": "drift hummingbird frog bird_of_paradise",
    "deformation": "girl cheetah monkeydog hummingbird frog worm soldier monkey bmx",
    "occlusion": "cheetah penguin drift hummingbird bmx",
    "slow_motion": "frog worm",
    "interaction": "cheetah drift bmx",
}


def mask(path):
    with Image.open(path) as image:
        return np.array(image)


def test_video(job):
    source, name, stride, folder = job
    frames, labels = load(name)
    first = mask(labels[0])
    ids = np.unique(first[first > 0]).tolist()
    assert ids == list(range(1, len(ids)+1))
    env = {}
    exec(compile(source, '<tracker>', 'exec'), env)
    images = (read_frame(path) for path in frames[::stride])
    output = env['track'](images, first.copy())
    if folder:
        dest = ROOT/'.work'/folder/name
        dest.mkdir(exist_ok=True, parents=True)
    samples = []
    for ix, pred in zip(range(stride, len(frames), stride), output, strict=True):
        assert pred.dtype == np.uint8 and pred.shape == first.shape and pred.max() <= max(ids)
        if folder:
            Image.fromarray(pred).save(dest/f'{ix:05}.png')
        if ix < len(frames)-1:
            actual = mask(labels[ix])
            samples.append((ix, [frame_scores(actual, pred, obj) for obj in ids]))
    rows = {}
    for key, step in [('all', 1), ('even', 2)]:
        grid = [scores for ix, scores in samples if ix % step == 0]
        rows[key] = [dict(sequence=name, object=obj, J=j, F=f, JF=(j+f)/2, scored=len(grid),
                          frames=len(frames))
                     for obj,(j,f) in zip(ids, np.mean(grid, axis=0))]
    return rows


def summarize(rows):
    return dict(objects=len(rows), videos=len({r['sequence'] for r in rows}),
                **{m:round(100*float(np.mean([r[m] for r in rows])),4) for m in ('J','F','JF')})


def run(path, jobs, stride, folder):
    source = Path(path).read_bytes()
    with ProcessPoolExecutor(jobs) as pool:
        outputs = list(pool.map(test_video, [(source, name, stride, folder) for name in names()]))
    rows = [r for output in outputs for r in output['all']]
    even = [r for output in outputs for r in output['even']]
    assert len(outputs) == 14 and len(rows) == 24
    return dict(source=path, sha256=hashlib.sha256(source).hexdigest(), bytes=len(source),
                stride=stride, **summarize(rows), rows=rows, even_rows=even,
                matched_even=summarize(even),
                groups={g:summarize([r for r in rows if r['sequence'] in seq.split()])
                        for g,seq in GROUPS.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source')
    parser.add_argument('out')
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--stride',type=int,choices=(1,2),default=1)
    parser.add_argument('--save')
    args = parser.parse_args()
    record = run(args.source, args.jobs, args.stride, args.save)
    Path(args.out).write_text(json.dumps(record, indent=2)+'\n')
    print('J, F, J&F',record['J'],record['F'],record['JF'], 'matched even frames', record['matched_even'])
