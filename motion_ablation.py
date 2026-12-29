"""Hold flow resolution fixed to test the independent motion-likelihood contribution."""
from pathlib import Path
import json
from bench import evaluate,split

if __name__=='__main__':
    src=Path('motion.py').read_text()
    fine=';f.setFinestScale(0)'
    motion='*p(h(I),I)'
    assert src.count(fine)==src.count(motion)==1
    assert src.replace(fine,'')==Path('experiments/motion_1.py').read_text()
    candidates=json.loads(Path('results/candidates.json').read_text())
    data={'fine':candidates['2'],'default':candidates['1']}
    for tag,program in [('fine_no_motion',src.replace(motion,'')),
                        ('default_no_motion',src.replace(motion,'').replace(fine,''))]:
        name='.work/'+tag+'.py'
        Path(name).write_text(program)
        data[tag]=evaluate(name,{},split('rules'),2,4,verbose=False)
        Path('results/motion_ablation.json').write_text(json.dumps(data,indent=2)+'\n')
