"""Download and index SegTrack v2 with the authors' ImageSets manifest.

Source: https://web.engr.oregonstate.edu/~lif/SegTrack2/dataset.html
Use the 976 listed frames, in order, across all 14 sequences. Original
images stay byte-identical. An 8-bit grayscale annotation of at least 128
counts as foreground. For a pixel claimed by multiple objects, the largest
intensity wins, then the lowest original object number on an exact tie.
This is a project conversion to exclusive labels, not a native leaderboard
protocol. Empty masks remain in the series. Missing files are errors.
"""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image

URL = 'https://web.engr.oregonstate.edu/~lif/SegTrack2/SegTrackv2.zip'
DIGEST = '947bea619d956b382ff1118cd01b09c8b8e76127908bdf94409ff26b285ecf26'
ROOT = Path(__file__).resolve().parent / '.work' / 'transfer'
ARCHIVE = ROOT / 'SegTrackv2.zip'
PROCESSED = ROOT / 'processed'
MANIFEST = ROOT / 'manifest.json'


def _check(path):
    with path.open('rb') as stream:
        return sha256_stream(stream) == DIGEST


def sha256_stream(stream):
    digest = sha256()
    for data in iter(lambda: stream.read(1 << 20), b''):
        digest.update(data)
    return digest.hexdigest()


def _download():
    ROOT.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        part = ARCHIVE.with_suffix('.part')
        with urlopen(URL, timeout=90) as src, part.open('wb') as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        if not _check(part):
            raise ValueError('Unexpected SegTrack v2 archive checksum')
        part.replace(ARCHIVE)
    elif not _check(ARCHIVE):
        raise ValueError('Cached SegTrack v2 archive checksum mismatch')


def labels_from_masks(masks):
    values = np.stack(masks)
    result = np.where(values.max(axis=0) >= 128, values.argmax(axis=0) + 1, 0)
    return result.astype('B')


def prepare():
    _download()
    manifest = {}
    with ZipFile(ARCHIVE) as z:
        image_sets = 'SegTrackv2/ImageSets/'
        for seq in z.read(image_sets + 'all.txt').decode().split():
            name = seq.removeprefix('*')
            title, *stems = z.read(image_sets + name + '.txt').decode().split()
            if title != name + '/' or len(stems) != len(set(stems)):
                raise ValueError(f'Invalid manifest for {name}')
            groups = {}
            for entry in z.namelist():
                p = Path(entry)
                if p.suffix.lower() not in ('.png', '.bmp', '.jpg') or len(p.parts) < 4:
                    continue
                if p.parts[2] != name or p.parts[0] != 'SegTrackv2':
                    continue
                if p.parts[1] == 'JPEGImages':
                    label = 0
                elif p.parts[1] == 'GroundTruth':
                    label = int(p.parent.name) if len(p.parts) == 5 else 1
                else:
                    continue
                records = groups.setdefault(label, {})
                if p.stem in records:
                    raise ValueError(f'Duplicate {p}')
                records[p.stem] = entry
            count = len(groups) - 1
            if sorted(groups) != list(range(count + 1)) or count < 1:
                raise ValueError(f'Unexpected labels for {name}')
            folder = PROCESSED / name
            for sub in ('frames', 'annotations'):
                (folder/sub).mkdir(parents=True, exist_ok=True)
            record = dict(objects=count, stems=stems, images=[], empty=[], overlap_pixels=0)
            for ix, stem in enumerate(stems):
                # Every entry must have a source frame and all its masks.
                entry = groups[0][stem]
                filename = f'{ix:05}' + Path(entry).suffix.lower()
                frame = folder / 'frames' / filename
                frame.write_bytes(z.read(entry))
                record['images'].append(filename)
                with Image.open(frame) as rgb:
                    size = rgb.size
                masks = []
                for obj in range(1, count + 1):
                    with Image.open(BytesIO(z.read(groups[obj][stem]))) as ref:
                        if ref.size != size:
                            raise ValueError(f'Dimension mismatch in {name}/{stem}')
                        masks.append(np.asarray(ref.convert('L')))
                labels = labels_from_masks(masks)
                record['overlap_pixels'] += int(np.count_nonzero((np.stack(masks) >= 128).sum(0) > 1))
                for obj in range(1, count+1):
                    if not np.any(labels == obj):
                        if ix == 0:
                            raise ValueError(f'Unprompted object {name}/{obj}')
                        record['empty'].append([ix, obj])
                Image.fromarray(labels).save(folder / 'annotations' / f'{ix:05}.png')
            manifest[name] = record
    counts = (len(manifest), sum(len(v['images']) for v in manifest.values()),
              sum(v['objects'] for v in manifest.values()))
    if counts != (14, 976, 24):
        raise ValueError(f'Unexpected sequence/frame/object counts {counts}')
    MANIFEST.write_text(json.dumps(manifest, indent=2) + '\n')
    print('SegTrack v2 ready, sequences / frames / objects', counts)


def _manifest():
    if not MANIFEST.exists():
        raise FileNotFoundError('Run python external_data.py first')
    return json.loads(MANIFEST.read_text())


def names():
    return sorted(_manifest())


def load(name):
    records = _manifest()[name]['images']
    folder = PROCESSED / name
    frames = [folder / 'frames' / file for file in records]
    annotations = [folder / 'annotations' / f'{i:05}.png' for i in range(len(records))]
    if not all(p.is_file() for p in frames + annotations):
        raise FileNotFoundError(f'Missing SegTrack v2 data for {name}. Run python external_data.py')
    return frames, annotations


if __name__ == '__main__':
    prepare()
