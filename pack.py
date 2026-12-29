"""Lossless byte measurement. The MP4 and QR still carry the plain source."""
from pathlib import Path
import zlib

source = Path('motion.py').read_bytes()
payload = zlib.compress(source, level=9, wbits=-15)
assert zlib.decompress(payload, wbits=-15) == source
Path('film/motion.deflate').write_bytes(payload)
print(len(source), 'source bytes,', len(payload), 'raw DEFLATE bytes')
