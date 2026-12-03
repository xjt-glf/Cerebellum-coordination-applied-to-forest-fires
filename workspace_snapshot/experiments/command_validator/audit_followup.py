"""Audit all predeclared follow-up arms and optionally replay saved assistant decisions."""
import argparse,json,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from ..mac_gate import run
from ..mac_gate.model import Gate,parameter_hash
from ..mac_gate.runtime import actors
from . import followup as f,runner as base
from .model import Validator,encode

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--replay',action='store_true');args=ap.parse_args()
    torch.set_num_threads(1);root=f.ROOT
    assert json.loads((root/'status.json').read_text())['phase']=='complete'
    records=[json.loads(s) for s in (root/'private/metrics.jsonl').read_text().splitlines()]
    assert len(records)==15 and {(m['seed'],m['mode']) for m in records}=={(s,k) for s in f.SEEDS for k in f.MODES}
    def indexed(name):return {r['ticket']:r for r in map(json.loads,(root/name).read_text().splitlines())}
    prompts=indexed('public_prompts.jsonl');responses=indexed('responses.jsonl')
    vp=indexed('public_verifications.jsonl');va=indexed('verification_responses.jsonl')
    assert set(prompts)==set(responses) and set(vp)==set(va)
    cache={};decisions=0
    for ticket,p in prompts.items():
        a=responses[ticket];assert p['context_sha256']==a['context_sha256']
        assert f.sha(dict(protocol_version=p['protocol_version'],frame=p['frame']))==p['context_sha256']
        old=cache.setdefault(p['context_sha256'],a['plan']);assert old==a['plan']
    for ticket,p in vp.items():
        a=va[ticket];assert p['context_sha256']==a['context_sha256']
        assert f.sha({k:v for k,v in p.items() if k not in ['ticket','context_sha256']})==p['context_sha256']
        assert a['decision'] in ['accept','reject'] and a['reason'].strip()
        assert not any(k in p for k in ['prob_accept','private_sample','paired_returns','burned_cells'])
    for m in records:
        d=root/'private'/m['key'];steps=json.loads((d/'eval_steps.json').read_text());rewards=json.loads((d/'reward_steps.json').read_text())
        qs=json.loads((d/'requests.json').read_text());rows=json.loads((d/'validator_transitions.json').read_text())
        assert [s['t'] for s in steps]==list(range(1,601)) and len(rewards)==600
        assert steps[-1]['burned']==m['burned_cells']
        assert np.isclose(np.mean([s['exploration'] for s in steps]),m['mean_exploration'])
        assert np.isclose(np.mean([s['coverage'] for s in steps]),m['cov_mean'])
        assert np.isclose(.5*(m['mean_exploration']+m['cov_mean']),m['fusion'])
        assert np.isclose(sum(s['reward'] for s in rewards),m['task_return'])
        assert len(qs)==m['requests'];assert sum(q['adopted'] for q in qs)==m['adopted']
        assert sum(q['validator_action']==0 for q in qs)==m['rejected']
        assert all(r['policy_hash']==f.EXPECTED_GATE for r in json.loads((d/'transitions.json').read_text()))
        for q in qs:assert q['response_sha256']==f.sha(responses[q['ticket']])
        for r in rows:
            q=next(q for q in qs if q['snapshot_t']==r['request_t']);p=prompts[q['ticket']]
            np.testing.assert_array_equal(encode(p['frame'],r['arrival_frame'],r['plan'],r['elapsed']),np.asarray(r['features'],np.float32))
            assert r['t']==r['request_t']+q['private_sample']['delay']
            assert r['action']==q['validator_action'] and 'paired_returns' not in r
            assert np.isclose(r['reward'],sum(s['reward'] for s in rewards[r['t']:r['end']]))
            if m['mode']=='assistant':
                a=va['v:'+q['ticket']];assert r['action']==int(a['decision']=='accept')
                assert r['prob_accept'] is None and r['reason']==a['reason']
            else:assert r['policy_hash']==f.EXPECTED_VALIDATOR
        if rows:assert rows[-1]['terminal'] and rows[-1]['end']==600
        decisions+=len(rows)
    gate=Gate(541);gate.load_state_dict(torch.load(base.GATE,map_location='cpu',weights_only=False)['model'])
    validator=Validator();validator.load_state_dict(torch.load(f.CHECKPOINT,map_location='cpu',weights_only=False)['model'])
    assert parameter_hash(gate)==f.EXPECTED_GATE and parameter_hash(validator)==f.EXPECTED_VALIDATOR
    replayed=0
    if args.replay:
        low,high=actors();driver=SimpleNamespace(model=gate,validator=validator,cost=.001,updates=8)
        with tempfile.TemporaryDirectory() as t,patch.object(run,'ROOT',Path(t)),patch.object(base,'ROOT',Path(t)),patch.object(f,'ROOT',Path(t)):
            for m in records:
                e=f.Episode(m['seed'],m['mode'],m['index'],low,high)
                while e.env.w.t<600:
                    e.advance(driver)
                    if e.pending:
                        p=e.pending['public'];assert p==prompts[p['ticket']];e.respond(responses[p['ticket']],driver)
                    if e.verify_pending:
                        p=e.verify_pending;assert p==vp[p['ticket']];e.verify(va[p['ticket']],driver)
                e.close_validator(terminal=True)
                assert e.fb.eval_steps==json.loads((root/'private'/m['key']/'eval_steps.json').read_text())
                old=json.loads((root/'private'/m['key']/'validator_transitions.json').read_text())
                assert [r['action'] for r in old]==[r['action'] for r in e.validator_rows]
                e.env.close();replayed+=1
                print(json.dumps(dict(replayed=replayed,total=15,seed=m['seed'],mode=m['mode'])),flush=True)
    result=dict(status='passed',episodes=len(records),physical_steps=600*len(records),validator_decisions=decisions,
        assistant_decisions=len(va),requests=len(prompts),unique_public_requests=len(cache),replayed=replayed,
        gate_unchanged=True,validator_unchanged=True,all_predeclared_seeds_included=True)
    (root/'audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
