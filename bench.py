"""DAVIS 2017 semi-supervised evaluation. No video names or future annotations enter the model."""
import argparse,os,sys,hashlib,json,time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from PIL import Image
from metrics import frame_scores
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'.work'


def read_frame(path):
    """Match the tracker's H x W x 3 uint8 BGR convention."""
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        return np.frombuffer(rgb.tobytes("raw", "BGR"), dtype=np.uint8).reshape(rgb.height, rgb.width, 3)


def split(name):return (ROOT/(name+'.txt')).read_text().split()
def segment(args):
    name,src,params,skip,save=args
    folder=DATA/name
    images=sorted((folder/'JPEGImages').glob('*.jpg'))
    anns=sorted((folder/'Annotations').glob('*.png'))
    assert len(images)>2 and [x.stem for x in images]==[x.stem for x in anns]
    def truth(i):
        with Image.open(anns[i]) as image:
            return np.array(image)
    a=truth(0);a[a==255]=0
    ids=[int(i) for i in np.unique(a) if i]
    env={}
    exec(compile(src,'<estimator>','exec'),env)
    t=time.monotonic()
    stream=env['track']((read_frame(f) for f in images),a.copy(),**params)
    scores=[]
    if save:
        path=DATA/save/name
        path.mkdir(exist_ok=True,parents=True)
    for i,m in enumerate(stream,1):
        assert m.shape==a.shape and m.dtype==np.uint8 and m.max()<=max(ids)
        if save: Image.fromarray(m).save(path/anns[i].name, compress_level=1)
        if i==len(anns)-1 or (i-1)%skip: continue
        y=truth(i)
        scores.append([frame_scores(y,m,l) for l in ids])
    assert i==len(images)-1
    values=np.array(scores)
    means=values.mean(0)
    return [dict(sequence=name,object=l,J=float(j),F=float(f),JF=float((j+f)/2),
                 frames=len(images),scored=len(scores),elapsed=round(time.monotonic()-t,3))
                 for l,(j,f) in zip(ids,means)]
def evaluate(code,params,names,workers=4,skip=1,save=None,verbose=True):
    src=Path(code).read_text()
    start=time.monotonic()
    args=[(name,src,params,skip,save) for name in names]
    with ProcessPoolExecutor(workers) as pool:
        rows=[]
        for sub in pool.map(segment,args):
            rows+=sub
            if verbose:print(sub[0]['sequence'],' '.join('%0.1f'%(100*r['JF']) for r in sub),flush=True)
    means={k:round(float(np.mean([r[k] for r in rows]))*100,4) for k in ('J','F','JF')}
    print('J/F/J&F',*means.values(),'N',len(rows),'seconds',round(time.monotonic()-start,1),params,flush=True)
    return dict(source=code,sha256=hashlib.sha256(src.encode()).hexdigest(),bytes=len(src.encode()),
                parameters=params,every=skip,**means,rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source');p.add_argument('out')
    p.add_argument('--params',type=json.loads,default={});p.add_argument('--split',default='development')
    p.add_argument('--every',type=int,default=1);p.add_argument('--jobs',type=int,default=4);p.add_argument('--save')
    a=p.parse_args()
    result=evaluate(a.source,a.params,split(a.split),a.jobs,a.every,a.save)
    Path(a.out).write_text(json.dumps(result,indent=2)+'\n')
