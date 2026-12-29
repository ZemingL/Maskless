"""Remove the pooled offset cue while preserving direct mask votes and all other updates."""
import json
from pathlib import Path

from bench import evaluate, split


if __name__ == '__main__':
    source = Path('vote.py').read_text()
    assert source.count('*L**.6') == 1
    name = '.work/without_consensus.py'
    Path(name).write_text(source.replace('*L**.6', ''))
    record = evaluate(name, {}, split('rules'), workers=2, skip=4, verbose=False)
    Path('results/transport/local_only.json').write_text(json.dumps(record, indent=2)+'\n')
