"""Place the entire preprint tracker in a single plain-text QR code."""

from pathlib import Path

import qrcode
import zxingcpp
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def main():
    payload = (ROOT / "refine.py").read_bytes()
    qr = qrcode.QRCode(
        error_correction=qrcode.constants.ERROR_CORRECT_M, box_size=9, border=4
    )
    qr.add_data(payload, optimize=0)
    qr.make(fit=True)
    path = ROOT / "paper/figures/refine.png"
    qr.make_image().save(path)
    with Image.open(path) as image:
        code = zxingcpp.read_barcode(image)
        assert code is not None and code.bytes == payload
    print(f"Read back all {len(payload):,} bytes, QR version {qr.version}-M.")


if __name__ == "__main__":
    main()
