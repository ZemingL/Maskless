"""Read a real MP4 frame using FFmpeg and compare its QR payload with source."""
from io import BytesIO
from pathlib import Path
import argparse
import subprocess

from PIL import Image
import zxingcpp

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
mode = parser.add_mutually_exclusive_group()
mode.add_argument('--transfer', action='store_true')
mode.add_argument('--kernel', action='store_true')
mode.add_argument('--vote', action='store_true')
args = parser.parse_args()
clip = root / ('film/Transfer.mp4' if args.transfer else 'film/Kernel.mp4' if args.kernel else 'film/Vote.mp4' if args.vote else 'film/Maskless.mp4')
source = root / ('kernel.py' if args.kernel or args.transfer else 'vote.py' if args.vote else 'motion.py')
frame = subprocess.check_output([
    'ffmpeg', '-nostdin', '-loglevel', 'error', '-ss', '17', '-i', str(clip),
    '-frames:v', '1', '-c:v', 'png', '-f', 'image2pipe', '-'])
with Image.open(BytesIO(frame)) as image:
    result = zxingcpp.read_barcode(image)
    if result is None or result.bytes != source.read_bytes():
        raise ValueError('Video QR did not match the original source')
    print(image.size, 'decoded', len(result.bytes), 'source bytes from MP4')
