"""Read a real MP4 frame using FFmpeg and compare its QR payload with source."""
from io import BytesIO
from pathlib import Path
import subprocess

from PIL import Image
import zxingcpp

root = Path(__file__).resolve().parents[1]
clip = root / 'film/Maskless.mp4'
frame = subprocess.check_output([
    'ffmpeg', '-nostdin', '-loglevel', 'error', '-ss', '17', '-i', str(clip),
    '-frames:v', '1', '-c:v', 'png', '-f', 'image2pipe', '-'])
with Image.open(BytesIO(frame)) as image:
    result = zxingcpp.read_barcode(image)
    if result is None or result.bytes != (root/'motion.py').read_bytes():
        raise ValueError('Video QR did not match the original source')
    print(image.size, 'decoded', len(result.bytes), 'source bytes from MP4')
