"""Apply Maskless to a JPEG directory or a video. Video decoding uses FFmpeg."""
import argparse
from contextlib import closing
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image


def __getattr__(name):
    # Keep the old import available without pulling it into the default run.
    if name == 'vote_track':
        from vote import track
        return track
    raise AttributeError(name)


def video_frames(path):
    """FFmpeg's binary PPM framing reports the actual width and height per image."""
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-i', str(path),
               '-map', '0:v:0', '-fps_mode', 'passthrough', '-threads', '1',
               '-c:v', 'ppm', '-pix_fmt', 'rgb24', '-f', 'image2pipe', 'pipe:1']
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        try:
            stream = proc.stdout
            while header := stream.readline():
                if header.strip() != b'P6':
                    raise ValueError('Invalid RGB frame header from FFmpeg')
                width, height = map(int, stream.readline().split())
                if min(width, height) <= 0 or stream.readline().strip() != b'255':
                    raise ValueError('Expected an 8-bit RGB frame from FFmpeg')
                size = height * width * 3
                pixels = stream.read(size)
                if len(pixels) != size:
                    raise ValueError('FFmpeg returned a truncated frame')
                rgb = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 3)
                yield rgb[:, :, ::-1].copy()
            if proc.wait():
                raise ValueError(f'FFmpeg failed to decode {path}')
        finally:
            if proc.poll() is None:
                proc.terminate()


def frames(path):
    if not path.is_dir():
        yield from video_frames(path)
        return
    for filename in sorted(path.iterdir()):
        if filename.suffix.lower() in ('.jpg', '.jpeg') and filename.is_file():
            with Image.open(filename) as image:
                yield np.asarray(image.convert('RGB'))[:, :, ::-1].copy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('initial_mask', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--void255', action='store_true', help='ignore 255 as in DAVIS')
    parser.add_argument('--tracker', choices=('kernel', 'refine', 'vote', 'dis'), default='kernel',
                        help='kernel (default), refine (preprint), or a historical OpenCV version')
    args = parser.parse_args(argv)
    if args.tracker == 'kernel':
        from kernel import track
    elif args.tracker == 'refine':
        from refine import track
    else:
        try:
            if args.tracker == 'vote':
                from vote import track
            else:
                from motion import track
        except ModuleNotFoundError as exc:
            if exc.name == 'cv2':
                parser.error('The historical trackers require OpenCV. Use --tracker kernel.')
            raise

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
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error('Choose a new or empty output directory')
    args.output.mkdir(exist_ok=True, parents=True)

    def checked_frames():
        with closing(frames(args.video)) as stream:
            for i, image in enumerate(stream):
                if image.shape[:2] != labels.shape:
                    raise ValueError(f'Frame {i} and initial mask have different dimensions')
                yield image

    count = 0
    try:
        with closing(checked_frames()) as stream:
            for count, mask in enumerate(track(stream, labels), 1):
                if mask.shape != labels.shape or mask.dtype != np.uint8:
                    raise ValueError(f'Invalid label map for frame {count}')
                Image.fromarray(mask).save(args.output/f'{count:05}.png')
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not count:
        parser.error('Provide at least two readable frames')
    print(f'{count} predicted masks written to {args.output}')


if __name__ == '__main__':
    main()
