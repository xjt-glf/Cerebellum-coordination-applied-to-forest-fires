"""First policy-improvement sweep: terminal returns under frozen always-local continuation."""
import cloudpickle
import sys
from concurrent.futures import ProcessPoolExecutor

import torch
from ..fire_gate.protocol import read
from ..fire_gate.planner import key, visible
from ...mac_gate.runtime import rng_state, restore_rng
from .core import ROOT, OLD_PANELS, new_env, perform, state, write_once


def collect(args):
    seed,arm=args
    torch.set_num_threads(1)
    panel=(seed-19220413)//5
    band=(seed-19220413)%5
    archive=OLD_PANELS[panel]/'test'/'runs'/f'{seed}_{arm}'
    private=archive/'private'/read(archive/'result.json')['key']
    original=read(private/'eval_steps.json')
    prompts={r['frame']['t']:r for r in map(__import__('json').loads,(archive/'public_prompts.jsonl').read_text().splitlines())}
    plans={r['ticket']:r['plan'] for r in map(__import__('json').loads,(archive/'responses.jsonl').read_text().splitlines())}
    samples={r['snapshot_t']:r['private_sample'] for r in read(private/'requests.json')}
    e=new_env(seed,band)
    for row in read(private/'transitions.json'):
        t=e.env.w.t
        assert t==row['t']
        f=e.public()
        action=row['action'];plan=sample=None
        if action:
            p=prompts[t];h=key(visible(f))
            assert h==p['context_sha256']
            plan=plans[p['ticket']]
            sample=e.net.sample(f,f['delay_prediction'])
            assert sample==samples[t]
            target=ROOT/'branches'/f'{seed}_{arm}_{t:03d}.json'
            if t<560 and not target.exists():
                serialized=cloudpickle.dumps(e)
                initial_rng=rng_state()
                returns=[]
                for proposed in [0,1,2]:
                    if proposed==1 and not e.can_hold():
                        returns.append(None)
                        continue
                    trial=cloudpickle.loads(serialized);restore_rng(initial_rng)
                    perform(trial,f,proposed,plan,sample)
                    # With an always-local continuation, these are genuine Q^local returns.
                    if trial.env.w.t<600:
                        trial.background(600-trial.env.w.t)
                    assert trial.env.w.t==600
                    returns.append(dict(burn=trial.previous_burn,coverage=sum(v['coverage'] for v in trial.fb.eval_steps)/600))
                    trial.env.close()
                restore_rng(initial_rng)
                write_once(target,dict(seed=seed,arm=arm,t=t,band=band,hash=h,x=state(f),returns=returns))
        perform(e,f,action,plan,sample)
        assert e.previous_burn==original[e.env.w.t-1]['burned']
    assert e.fb.eval_steps==original
    e.env.close()
    write_once(ROOT/'replays'/f'{seed}_{arm}.json',dict(steps=600,matched=True))
    return seed,arm


if __name__=='__main__':
    (ROOT/'branches').mkdir(exist_ok=True,parents=True)
    (ROOT/'replays').mkdir(exist_ok=True,parents=True)
    pairs=[(s,arm) for arm in ['old','reference'] for s in range(19220413,19220423)]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for item in pool.map(collect,pairs):print(item,flush=True)
