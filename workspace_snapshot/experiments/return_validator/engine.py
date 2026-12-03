"""Run the frozen request policy and intervene only after a successful delivery."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch

from .common import ROOT, GATE_SHA, gate, obtain, atomic
from ..joint_control.return_gate.core import new_env, perform
from ..joint_control import three_action_model
from ..joint_control.fire_gate.protocol import arrival
from ..mac_gate.latency import timing
from ..mac_gate.runtime import rng_state, valid_plan
from ..command_validator.compact_value import features as command_geometry


def encode(request, current, command):
    elapsed = current['t'] - request['t']
    pair = command_geometry(request, current, command, elapsed)
    pred = request['delay_prediction']
    def observed(f):
        return [f['progress'][0], f['progress'][3], min(sum(c[2] for c in f['F'])/200, 3),
                len(f['F'])/10, np.mean([p[4] > 10 for p in f['P']]),
                np.mean([u[3]/600 for u in f['U']])]
    now = np.array(observed(current))
    delta = now - observed(request)
    x = np.r_[elapsed/50, (elapsed-pred['mean'])/50, current['t']/600, now, delta,
              pair[0,:25], pair[1,:25], pair[1]-pair[0]].astype(np.float32)
    assert np.isfinite(x).all()
    return x


def finish(e, f, a):
    e.finish_cycle(dict(t=f['t'],action=a),0)
    e.rng = rng_state()


def apply_return(e, f, a, plan, duration, accept):
    now = e.env.w.t
    e.last_returned = now
    if accept:
        e.adopted += 1
        e.has_llm = True
        e.last_adopted = now
        e.last_result = 1
        e.execute(plan['uavs'],duration,plan['people'],'three_formal')
    else:
        e.last_rejected = now
        e.rejected += 1
        e.last_result = 0
        before = len(e.execution_log)
        e.background(duration,phase='rejected')
        seg = e.execution_log[before:]
        assert len(seg)==1 and seg[0]['source']=='local_rl' and seg[0]['duration']==duration
    assert e.env.w.t == min(600, now + 20)
    finish(e, f, a)


def cycle(e, policy, verifier, tag, rows, on_return=None):
    f = e.public()
    a = policy.decide(f)['action_index']
    t = f['t']
    if a == 0:
        perform(e,f,0)
        rows.append(dict(t=t,gate=a,end=e.env.w.t))
        return
    h, plan = obtain(f,f'{tag}_{t}')
    valid_plan(plan,e.env)
    sample = e.net.sample(f,f['delay_prediction'])
    tm = (timing if e.natural_delay else arrival)(t,sample['delay'],sample['failure'])
    e.wait_action = three_action_model.ACTIONS[a]
    e.requests += 1
    e.last_request = t
    e.background(tm['wait'], f, phase='waiting')
    row = dict(t=t,gate=a,hash=h,status=tm['status'],wait=tm['wait'],sample=sample)
    if tm['accepted']:
        current = e.peek()
        elapsed = current['t'] - t
        assert elapsed == sample['delay'] == tm['wait']
        x = encode(f,current,plan)
        accept, info = verifier(x)
        row.update(arrival=current['t'],elapsed=elapsed,accept=int(accept),x=x.tolist(),**info)
        if tag.startswith('formal_'):
            row['public_arrival'] = {k:current[k] for k in ('t','progress','F','R','P','U','rl')}
        if on_return is not None:
            on_return(e,f,a,plan,tm['formal_steps'],row)
        apply_return(e,f,a,plan,tm['formal_steps'],accept)
    else:
        e.failed += 1
        e.last_returned = e.env.w.t
        e.last_result = 2
        if tm['formal_steps']:
            e.background(tm['formal_steps'],phase='failed')
        finish(e,f,a)
    rows.append(dict(row,end=e.env.w.t))


def accept_all(x):
    return True, {}


def run(seed, band, rep, verifier, tag, dest=None, on_return=None):
    torch.set_num_threads(1)
    e = new_env(seed,band,rep)
    policy = gate()
    rows = []
    try:
        while e.env.w.t < 600:
            cycle(e,policy,verifier,tag,rows,on_return)
        steps = e.fb.eval_steps
        assert len(steps)==600 and e.previous_burn==steps[-1]['burned']
        assert e.adopted+e.rejected+e.failed==e.requests
        result=dict(seed=seed,band=band,repeat=rep,initial=e.environment_initial_sha256,
                    gate_sha256=GATE_SHA,burn=e.previous_burn,initial_burn=e.initial_burn,
                    coverage=float(np.mean([s['coverage'] for s in steps])),
                    exploration=float(np.mean([s['exploration'] for s in steps])),
                    requests=e.requests,adopted=e.adopted,rejected=e.rejected,failed=e.failed)
        if dest is not None:
            dest.mkdir(parents=True,exist_ok=True)
            atomic(dest/'steps.json',steps)
            atomic(dest/'decisions.json',rows)
            atomic(dest/'execution.json',e.execution_log)
            atomic(dest/'result.json',result)
        return result, rows
    finally:
        e.env.close()
