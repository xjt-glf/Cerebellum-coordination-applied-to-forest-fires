"""Replay recorded answers into temporary directories and compare the full traces."""
import sys
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import torch
from . import fresh_four as experiment
from . import three_action as three, train
from .three_action_report import digest

def main():
    seed=int(sys.argv[1])
    path=experiment.ROOT
    config=json.loads((path/'preregister.json').read_text())
    assert all(digest(Path(__file__).with_name(name))==h for name,h in config['source_hashes'].items())
    assert digest(experiment.loop.SOURCE)==config['policy_file_sha256']
    plans=path/f'{seed}_plans.jsonl'
    with tempfile.TemporaryDirectory() as tmp:
        dst=Path(tmp)
        (dst/plans.name).write_bytes(plans.read_bytes())
        with patch.object(experiment,'ROOT',dst),patch.object(three,'ROOT',dst),patch.object(train,'ROOT',dst):
            experiment.main()
        for mode in experiment.MODES:
            key=f'{seed}-{mode}-{1005+experiment.SEEDS.index(seed)}'
            for f in (dst/'private'/key).glob('*.json'):
                original=json.loads((path/'private'/key/f.name).read_text())
                replay=json.loads(f.read_text())
                if f.name=='metrics.json':
                    for v in [original,replay]:
                        for field in ['seconds','timing']: v.pop(field,None)
                assert original==replay,(mode,f.name)
        for name in ['public_prompts.jsonl','responses.jsonl']:
            records=lambda p:[r for r in map(json.loads,p.read_text().splitlines()) if r['ticket'].startswith(str(seed)+'-')]
            assert records(path/name)==records(dst/name)
    print('Verified',seed,flush=True)
if __name__=='__main__':main()
