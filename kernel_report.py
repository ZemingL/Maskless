"""Recompute paired scores and transfer robustness directly from saved object tracks."""
from pathlib import Path
import hashlib
import json

import numpy as np

from report import compare, load, published, read, videos
from external_data import names


def unpack(file, row_key='rows', stride=1):
    record = read('results/kernel/'+file+'.json')
    src = Path(record['source']).read_bytes()
    assert hashlib.sha256(src).hexdigest() == record['sha256']
    assert record['stride'] == stride and len(record[row_key]) == 24
    data = {}
    for item in record[row_key]:
        key = (item['sequence'], item['object'])
        step = 2 if row_key == 'even_rows' else stride
        assert item['scored'] == len(range(step, item['frames']-1, step))
        assert key not in data
        data[key] = 100*np.array([item['J'], item['F']])
    return data


def main():
    val = videos('validation')
    rep = videos('replication')
    transfer = set(names())
    assert len(rep) == 45 and not rep & (val | videos('rules'))
    assert len(val) == 30 and len(transfer) == 14
    val_rows = {'Kernel':load('kernel', val), 'Vote':load('transport/vote', val),
                'DIS':load('motion', val), **published()}
    assert len(val_rows['Kernel']) == 61
    output = {
        'validation':compare(val_rows, val, 'Kernel'),
        'excluding_pilot':compare(val_rows, val-videos('rules'), 'Kernel'),
        'replication':compare({'Kernel':load('kernel/replication', rep),
                               'Vote':load('transport/rep_vote', rep),
                               'DIS':load('rep_motion', rep)}, rep, 'Kernel'),
        'transfer':compare({'Kernel':unpack('transfer'), 'NumPy':unpack('numpy')}, transfer, 'Kernel'),
        'matched':compare({'Stride2':unpack('skip', stride=2),
                           'Stride1':unpack('transfer','even_rows')}, transfer,'Stride2')
    }
    for key, group in output.items():
        print(key, group['objects'], {k:row['JF'] for k,row in group['metrics'].items()})
        print('matched differences', {k:v for k,v in group['differences'].items()
                                       if k in ['OSMN','Vote','DIS','NumPy','Stride1']})
    output['attributes'] = read('results/kernel/transfer.json')['groups']
    Path('results/kernel/summary.json').write_text(json.dumps(output,indent=2)+'\n')


if __name__ == '__main__':
    main()
