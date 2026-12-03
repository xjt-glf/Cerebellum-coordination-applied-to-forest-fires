"""Independent numerical checks and exact frozen-test replay from saved replies."""
import argparse,hashlib,json,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from ..mac_gate import run
from ..mac_gate.model import Gate,parameter_hash
from ..mac_gate.runtime import actors
from . import runner
from .model import Validator,encode

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--replay-test',action='store_true');args=ap.parse_args()
    root=runner.ROOT;torch.set_num_threads(1)
    config=json.loads((root/'config.json').read_text())
    metrics=[json.loads(l) for l in (root/'private/metrics.jsonl').read_text().splitlines() if l]
    responses={r['ticket']:r for r in [json.loads(l) for l in (root/'responses.jsonl').read_text().splitlines() if l]}
    prompts={r['ticket']:r for r in [json.loads(l) for l in (root/'public_prompts.jsonl').read_text().splitlines() if l]}
    counts=dict(episodes=len(metrics),physical_steps=0,validator_decisions=0,paired_training_branches=0,test_replayed=0)
    for m in metrics:
        p=root/'private'/m['key'];steps=json.loads((p/'eval_steps.json').read_text());rewards=json.loads((p/'reward_steps.json').read_text())
        assert [s['t'] for s in steps]==list(range(1,601));assert len(rewards)==600
        assert steps[-1]['burned']==m['burned_cells']
        assert np.isclose(np.mean([s['coverage'] for s in steps]),m['cov_mean'])
        assert np.isclose(np.mean([s['exploration'] for s in steps]),m['mean_exploration'])
        assert np.isclose(.5*(m['cov_mean']+m['mean_exploration']),m['fusion'])
        assert np.isclose(sum(s['reward'] for s in rewards),m['task_return'])
        rows=json.loads((p/'validator_transitions.json').read_text());requests=json.loads((p/'requests.json').read_text())
        gate=json.loads((p/'transitions.json').read_text());assert all(r['policy_hash']==config['gate_hash'] for r in gate)
        assert len(requests)==m['requests']
        assert sum(r['validator_action']==0 for r in requests)==m['rejected']
        assert sum(r['adopted'] for r in requests)==m['adopted']
        for q in requests:
            pub=prompts[q['ticket']];answer=responses[q['ticket']]
            assert pub['context_sha256']==answer['context_sha256']
            exact=dict(protocol_version=pub['protocol_version'],frame=pub['frame'])
            assert hashlib.sha256(run.dumps(exact).encode()).hexdigest()==pub['context_sha256']
            assert hashlib.sha256(run.dumps(answer).encode()).hexdigest()==q['response_sha256']
            if not q['accepted']:assert q['validator_action'] is None and not q['adopted']
        for row in rows:
            q=next(q for q in requests if q['snapshot_t']==row['request_t'])
            pub=prompts[q['ticket']]
            np.testing.assert_array_equal(encode(pub['frame'],row['arrival_frame'],row['plan'],row['elapsed']),np.asarray(row['features'],np.float32))
            assert row['t']==row['request_t']+q['private_sample']['delay']
            assert row['action']==q['validator_action']
            assert np.isclose(row['reward'],sum(s['reward'] for s in rewards[row['t']:row['end']]))
            assert row['duration']==row['end']-row['t']
            if m['phase']=='train':
                assert len(row['paired_returns'])==2
                assert row['paired_metrics'][0]['end']==row['paired_metrics'][1]['end']==min(600,row['t']+80)
                counts['paired_training_branches']+=2
            else:
                assert 'paired_returns' not in row,'counterfactual results must not be available at evaluation'
                if config.get('final_model_hash'):assert row['policy_hash']==config['final_model_hash']
        if rows:assert rows[-1]['terminal'] and rows[-1]['end']==600
        counts['physical_steps']+=600;counts['validator_decisions']+=len(rows)
    logs=[json.loads(l) for l in (root/'training_updates.jsonl').read_text().splitlines() if l]
    for i,log in enumerate(logs):
        assert log['initial_logprob_error']<1e-5 and log['before_hash']!=log['after_hash']
        if i:assert logs[i-1]['after_hash']==log['before_hash']
        for m in [m for m in metrics if m['phase']=='train' and m['update']==i]:
            rows=json.loads((root/'private'/m['key']/'validator_transitions.json').read_text())
            assert all(r['policy_hash']==log['before_hash'] for r in rows)
    if args.replay_test:
        c=torch.load(runner.GATE,map_location='cpu',weights_only=False);gate=Gate(541);gate.load_state_dict(c['model'])
        ck=torch.load(root/'validator_frozen.pt',map_location='cpu',weights_only=False);validator=Validator();validator.load_state_dict(ck['model'])
        assert parameter_hash(gate)==config['gate_hash']
        assert parameter_hash(validator)==config.get('final_model_hash',logs[-1]['after_hash'])
        if config.get('post_ppo_refinement'):
            assert config['post_ppo_refinement']['original_hash']==logs[-1]['after_hash']
        driver=SimpleNamespace(model=gate,validator=validator,cost=.001,updates=len(logs));low,high=actors()
        with tempfile.TemporaryDirectory() as temp,patch.object(run,'ROOT',Path(temp)),patch.object(runner,'ROOT',Path(temp)):
            for m in [m for m in metrics if m['phase']=='test']:
                e=runner.Episode(m['seed'],m['mode'],m['index'],low,high)
                while e.env.w.t<600:
                    e.advance(driver)
                    if e.pending:
                        pub=e.pending['public'];assert pub==prompts[pub['ticket']]
                        e.respond(responses[pub['ticket']],driver)
                e.close_validator(terminal=True)
                original=json.loads((root/'private'/m['key']/'eval_steps.json').read_text())
                assert original==e.fb.eval_steps
                oldrows=json.loads((root/'private'/m['key']/'validator_transitions.json').read_text())
                assert [r['action'] for r in oldrows]==[r['action'] for r in e.validator_rows]
                counts['test_replayed']+=1;e.env.close()
    counts.update(status='passed',ppo_updates=len(logs),gate_unchanged=True)
    (root/'audit.json').write_text(json.dumps(counts,indent=2));print(json.dumps(counts))

if __name__=='__main__':main()
