"""Lossless byte measurement. The MP4 and QR still carry the plain source."""
from pathlib import Path
import zlib

for name in ['motion','vote','kernel']:
    source = Path(name+'.py').read_bytes()
    payload = zlib.compress(source, level=9, wbits=-15)
    assert zlib.decompress(payload, wbits=-15) == source
    Path('film/'+name+'.deflate').write_bytes(payload)
    print(name, len(source), 'source bytes,', len(payload), 'raw DEFLATE bytes')
