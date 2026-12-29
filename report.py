"""Audit each scored mask track. Bootstrap whole videos, weighting objects equally."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

def read(path):
    return json.loads(Path(path).read_text())

def load(name, expected):
    result=read('results/'+name+'.json')
    src=Path(result['source']).read_bytes()
    assert len(src)==result['bytes']
    assert hashlib.sha256(src).hexdigest()==result['sha256']
    assert result['every']==1 and not result['parameters']
    out={}
    for r in result['rows']:
        key=(r['sequence'],r['object'])
        assert key not in out and r['scored']==r['frames']-2
        out[key]=np.array([r['J'],r['F']])*100
    assert set(s for s,_ in out)==expected
    return out

def videos(name):
    return set(Path(name+'.txt').read_text().split())

def published():
    out=defaultdict(dict)
    with open('cnn/per_object.csv') as f:
        for r in csv.DictReader(f):
            method=r['method']
            key=(r['sequence'],int(r['object']))
            assert key not in out[method]
            out[method][key]=np.array([float(r['J']),float(r['F'])])*100
    return out

def rnd(v):
    return round(float(v),4)

def compare(rows,names,entry):
    keys=sorted(k for k in rows[entry] if k[0] in names)
    assert all(set(rows[entry])==set(x) for x in rows.values())
    assert {s for s,_ in keys}==names
    ordered=sorted(names)
    group=np.array([ordered.index(s) for s,_ in keys])
    weight=np.bincount(group)
    rng=np.random.default_rng(1903)
    index=rng.integers(len(ordered),size=(20000,len(ordered)))
    den=weight[index].sum(1)
    table={}
    per_video={}
    differences={}
    base=np.array([rows[entry][k].mean() for k in keys])
    for alg,values in rows.items():
        a=np.array([values[k] for k in keys])
        j,f=a.mean(0)
        table[alg]=dict(J=rnd(j),F=rnd(f),JF=rnd((j+f)/2))
        scores=a.mean(1)
        per_video[alg]={s:rnd(scores[group==i].mean()) for i,s in enumerate(ordered)}
        if alg==entry: continue
        delta=base-scores
        totals=np.bincount(group,weights=delta)
        ci=np.quantile(totals[index].sum(1)/den,[.025,.975])
        differences[alg]=dict(delta=rnd(delta.mean()),video_wins=int((totals>0).sum()),
            object_wins=int((delta>0).sum()),cluster_bootstrap_95=list(map(rnd,ci)))
    return dict(videos=len(ordered),objects=len(keys),metrics=table,entry=entry,
                differences=differences,per_video=per_video)

if __name__=='__main__':
    val=videos('validation')
    held=val-videos('rules')
    rep=videos('replication')
    assert len(held)==27 and len(val)==30 and len(rep)==45
    assert not rep & (val|videos('rules'))
    data={'Maskless':load('main',val),'NumPy':load('numpy',val),**published()}
    assert len(data['Maskless'])==61
    out={'heldout27':compare(data,held,'Maskless'),'val30':compare(data,val,'Maskless')}
    assert out['heldout27']['objects']==57
    for key,row in read('cnn/summary.json').items():
        for method,metrics in row.items():
            assert all(abs(m-out[key]['metrics'][method][k])<.0002 for k,m in metrics.items())
    if Path('results/motion.json').exists():
        data={'Motion':load('motion',val),**data}
        out['follow27']=compare(data,held,'Motion')
        out['follow30']=compare(data,val,'Motion')
    if Path('results/rep_motion.json').exists():
        out['replication']=compare({'Motion':load('rep_motion',rep),'Maskless':load('rep_main',rep)},rep,'Motion')
    for key,info in out.items():
        print(key,info['objects'],{k:v['JF'] for k,v in info['metrics'].items()})
        print(info['differences'].get('OSMN',info['differences'].get('Maskless')))
    Path('results/summary.json').write_text(json.dumps(out,indent=2)+'\n')
