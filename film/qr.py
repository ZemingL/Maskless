"""Encode one script per QR in byte mode, then verify with an independent decoder."""
from pathlib import Path

from PIL import Image
import qrcode
import zxingcpp

root = Path(__file__).resolve().parents[1]
for name in ['track.py','motion.py','numpy_only/fused.py','vote.py','kernel.py']:
    src = root / name
    if not src.exists():
        continue
    code = src.read_bytes()
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M,
                       box_size=9, border=4)
    qr.add_data(code, optimize=0)
    qr.make(fit=True)
    dest = root / 'film' / (src.stem+'.png')
    qr.make_image().save(dest)
    with Image.open(dest) as img:
        assert zxingcpp.read_barcode(img).bytes == code
    print(name, len(code), 'bytes, verified QR version', qr.version, 'M')
