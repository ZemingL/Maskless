"""Apply the compact tracker to a video file or a directory of JPEG frames."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from vote import track as vote_track


def frames(path):
    if path.is_dir():
        for filename in sorted(path.glob('*.jpg')):
            frame = cv2.imread(str(filename))
            if frame is None:
                raise ValueError(f'Unreadable frame {filename}')
            yield frame
        return
    stream = cv2.VideoCapture(str(path))
    try:
        while stream.isOpened():
            ok, frame = stream.read()
            if not ok:
                break
            yield frame
    finally:
        stream.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('initial_mask', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--void255', action='store_true', help='ignore 255 as in DAVIS')
    parser.add_argument('--tracker', choices=('vote', 'dis'), default='vote',
                        help='direct patch voting (default) or the earlier DIS tracker')
    args = parser.parse_args()
    track = vote_track
    if args.tracker == 'dis':
        from motion import track
    cv2.setNumThreads(1)
    with Image.open(args.initial_mask) as im:
        labels = np.array(im)
    if labels.ndim != 2 or labels.dtype != np.uint8:
        parser.error('Use a grayscale or indexed 8-bit mask')
    if args.void255:
        labels[labels == 255] = 0
    elif set(np.unique(labels)) == {0, 255}:
        labels //= 255
    if not 1 <= int(labels.max()) < 255 or not np.array_equal(
            np.unique(labels), np.arange(int(labels.max()) + 1)):
        parser.error('Supply background 0 and consecutive object IDs 1 to N')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Choose a new or empty output directory')
    args.output.mkdir(exist_ok=True, parents=True)

    def checked_frames():
        for i, image in enumerate(frames(args.video)):
            if image.shape[:2] != labels.shape:
                raise ValueError(f'Frame {i} and initial mask have different dimensions')
            yield image

    count = 0
    for count, mask in enumerate(track(checked_frames(), labels), 1):
        if not cv2.imwrite(str(args.output/f'{count:05}.png'), mask):
            raise OSError(f'Cannot write mask {count}')
    if not count:
        parser.error('Provide at least two readable frames')
    print(f'{count} predicted masks written to {args.output}')


if __name__ == '__main__':
    main()
