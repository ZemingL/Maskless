from pathlib import Path
import zipfile,subprocess,io,concurrent.futures
from PIL import Image
import numpy as np
data=Path(__file__).resolve().parent/'.work'
data.mkdir(exist_ok=True)
url='https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip'
clips=('bmx-trees','blackswan','libby')
def part(span,dst):
 if not dst.exists():
  subprocess.run(['curl','-fsSL','--retry','2','--max-time','45','--max-filesize','16000000','-r',span,url,'-o',str(dst)+'.tmp'],check=True)
  Path(str(dst)+'.tmp').replace(dst)
def extract(pair):
 q,kind=pair
 folder=data/q/kind
 folder.mkdir(exist_ok=True,parents=True)
 z=zipfile.ZipFile(data/'tail')
 offset=832766765-2200000
 a=[i for i in z.infolist() if f'/{kind}/480p/{q}/' in i.filename and i.file_size>50]
 lo=min(i.header_offset for i in a)
 hi=max(i.header_offset+i.compress_size for i in a)+200
 f=data/(q+kind)
 part(f'{lo+offset}-{hi+offset}',f)
 z.fp.close()
 z.fp=io.BytesIO(f.read_bytes())
 for i in a:
  i.header_offset-=lo
  i._end_offset-=lo
  (folder/Path(i.filename).name).write_bytes(z.read(i))
 print(q,kind,len(a),flush=True)
if __name__=='__main__':
 part('-2200000',data/'tail')
 with concurrent.futures.ThreadPoolExecutor(5) as p:
  list(p.map(extract,[(q,k) for q in clips for k in ['JPEGImages','Annotations']]))
