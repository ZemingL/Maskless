"""Download only the required ranges of the official 2017 480p archive."""
from sample import *
import sys
import time

def download(pair):
    q,kind=pair
    for retry in range(3):
        try:
            extract(pair)
            return
        except Exception as exc:
            if retry==2:
                raise
            print(q,kind,str(exc),flush=True)
            time.sleep(1+retry)

if __name__=='__main__':
    part('-2200000',data/'tail')
    split=sys.argv[1] if len(sys.argv)>1 else 'development'
    names=Path(split+'.txt').read_text().split()
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        list(pool.map(download,[(q,k) for q in names for k in ['JPEGImages','Annotations']]))
