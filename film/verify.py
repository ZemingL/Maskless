"""Read a real MP4 frame using FFmpeg and compare its QR payload with source."""
from io import BytesIO
from pathlib import Path
import argparse
import subprocess

from PIL import Image
import zxingcpp

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--vote', action='store_true')
vote = parser.parse_args().vote
clip = root / ('film/Vote.mp4' if vote else 'film/Maskless.mp4')
source = root / ('vote.py' if vote else 'motion.py')
frame = subprocess.check_output([
    'ffmpeg', '-nostdin', '-loglevel', 'error', '-ss', '17', '-i', str(clip),
    '-frames:v', '1', '-c:v', 'png', '-f', 'image2pipe', '-'])
with Image.open(BytesIO(frame)) as image:
    result = zxingcpp.read_barcode(image)
    if result is None or result.bytes != source.read_bytes():
        raise ValueError('Video QR did not match the original source')
    print(image.size, 'decoded', len(result.bytes), 'source bytes from MP4')
