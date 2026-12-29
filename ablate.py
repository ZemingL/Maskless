"""Remove one mechanism at a time, using only the original development split."""
import json
from pathlib import Path
from bench import evaluate, split

changes = {
    'flow_only': None,
    'no_area': ('n(u*clip((.85*s(m)+.15*t)/(s(n(u))+.1),.2,6))', 'n(u)'),
    'no_trace': ('maximum(b(q,23),.19*b(r,39))', 'b(q,23)'),
    'no_texture': ('p(A+H,k)*sqrt(p(D+E,j))', 'p(A+H,k)**1.5'),
    'no_updates': ('p(A+H,k)*sqrt(p(D+E,j))','p(A,k)*sqrt(p(D,j))'),
}
if __name__=='__main__':
    original=Path('track.py').read_text()
    results={}
    for name,edit in changes.items():
        path='experiments/warp.py'
        if edit:
            before,after=edit
            assert original.count(before)==1
            path='.work/'+name+'.py'
            Path(path).write_text(original.replace(before,after))
        print(name,flush=True)
        results[name]=evaluate(path,{},split('rules'),3,4,verbose=False)
        Path('results/ablations.json').write_text(json.dumps(results,indent=2)+'\n')
