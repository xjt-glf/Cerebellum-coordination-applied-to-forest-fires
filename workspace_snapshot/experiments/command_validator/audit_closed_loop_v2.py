"""Exact replay of the development candidate and cold-start verifier probes."""
import hashlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import closed_loop_v2 as v2, followup, runner, diagnose_baselines as diag
from ..mac_gate import run
from ..mac_gate.runtime import actors, execute, restore_rng, rng_state


def main():
    torch.set_num_threads(1)
    root=v2.ROOT
    assert json.loads((root/'status.json').read_text())['phase']=='complete'
    config=json.loads((root/'config.json').read_text())
    source=Path(v2.__file__).read_bytes()
    assert hashlib.sha256(source).hexdigest()==config['source_sha256']
    (root/'source_final.py').write_bytes(source)
    for path,h in json.loads((v2.suite.ROOT/'policy_source_manifest.json').read_text())['files'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h,path
    low,high=actors();gate,validator=v2.suite.models()
    driver=SimpleNamespace(model=gate,validator=validator,cost=.001,updates=8)
    prompts={p['ticket']:p for p in v2.suite.jsonl(root/'public_prompts.jsonl')}
    replies={p['ticket']:p for p in v2.suite.jsonl(root/'responses.jsonl')}
    probes=[];verified=[]
    for m in v2.suite.jsonl(root/'private/metrics.jsonl'):
        with tempfile.TemporaryDirectory() as t,patch.object(v2,'ROOT',Path(t)),patch.object(run,'ROOT',Path(t)),patch.object(followup,'ROOT',Path(t)),patch.object(runner,'ROOT',Path(t)):
            e=v2.Episode(m['seed'],m['mode'],m['index'],low,high)
            while e.env.w.t<600:
                e.advance(driver)
                if e.pending:
                    pub=e.pending['public'];assert pub==prompts[pub['ticket']]
                    answer=replies[pub['ticket']]
                    e.respond(answer,driver)
            old=json.loads((root/'private'/m['key']/'eval_steps.json').read_text())
            assert e.fb.eval_steps==old
            old_requests=json.loads((root/'private'/m['key']/'requests.json').read_text())
            assert e.request_log==old_requests
            verified.append(dict(seed=m['seed'],physical_steps=len(old),replay_exact=True))
            e.env.close()
            # Same initial state, original delayed plan; only arrival acceptance changes.
            initial=v2.Episode(m['seed'],m['mode'],m['index'],low,high)
            initial.advance(driver);pub=initial.pending['public']
            assert pub['frame']['t']==0
            answer=replies[pub['ticket']];restore_rng(initial.rng)
            wait=old_requests[0]['wait'];orders,people,_=v2.local_execution(pub['frame'],False)
            execute(initial.env,orders,wait,people=people,phase='initial_wait')
            for kind in ['reject','accept']:
                probes.append(dict(seed=m['seed'],experiment='development_initial_veto',
                    **diag.branch(initial,kind,answer['plan'],horizon=200)))
            initial.env.close()
        print(json.dumps(verified[-1]),flush=True)
    (diag.ROOT/'development_initial_veto.json').write_text(json.dumps(probes,indent=2))
    result=dict(passed=True,episodes=verified,models_frozen=True,historical_policy_sources_unchanged=True,
        candidate_source_unchanged=True,requests=len(prompts),no_exclusions=True,
        limitations='Two post-hoc development seeds, no held-out generalization claim')
    run.atomic(root/'audit.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
