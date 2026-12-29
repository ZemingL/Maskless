"""Use the original paired DAVIS aggregation on the replacement methods."""
import json
from pathlib import Path
from report import load, published, compare, videos

dest=Path('results/transport')
val=videos('validation')
more=videos('replication')
table={
    'Vote':load('transport/vote',val),
    'Appearance':load('transport/appearance',val),
    'Differential':load('transport/differential',val),
    'DIS':load('motion',val),
    **published()
}
summary={'validation':compare(table,val,'Vote'),
         'excluding_pilot':compare(table,val-videos('rules'),'Vote')}
if (dest/'rep_vote.json').exists():
    summary['replication']=compare({'Vote':load('transport/rep_vote',more),
                                    'DIS':load('rep_motion',more)},more,'Vote')
for key,row in summary.items():
    print(key, row['objects'], {k:v['JF'] for k,v in row['metrics'].items()})
    print('vs DIS', row['differences']['DIS'])
(dest/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
