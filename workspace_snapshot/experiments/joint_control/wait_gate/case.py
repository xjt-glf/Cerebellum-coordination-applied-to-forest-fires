"""Post-evaluation paired interventions at the first divergent gate choice."""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from . import common
from .collect import decision
from ..fire_gate import planner
from ..fire_gate.episode import Episode, act
from ..fire_gate.protocol import Banded, atomic, read
from .. import three_action_model as model
from ...mac_gate.runtime import actors, rng_state, valid_plan

CASES = {19220418: (0, 2), 19220419: (67, 1)}
OUT = common.OUT
STAGE = 'case_diagnosis'


def experiment(seed, intervene, retry=False):
    torch.set_num_threads(1)
    planner.OUT = OUT
    target, alternative = CASES[seed]
    original = common.private_folder(OUT / 'test' / 'runs' / f'{seed}_old')
    steps = read(original / 'eval_steps.json')
    expected = {v['t']: v for v in read(original / 'transitions.json')}
    requests = {v['snapshot_t']: v for v in read(original / 'requests.json')}
    g = model.Gate()
    g.load_state_dict(torch.load(common.BASE, map_location='cpu', weights_only=False)['model'])
    g.eval()
    e = Episode(seed, 'old', 1, *actors())
    e.net = Banded(seed + 70000, common.HELDOUT[seed])
    log = []
    if retry:
        assert intervene and seed == 19220418
        prior = read(OUT / STAGE / '19220418_1.json')['events']
        reference = common.private_folder(OUT / 'test' / 'runs' / '19220418_reference')
        reference_request = next(v for v in read(reference / 'requests.json') if v['snapshot_t'] == 24)
    while e.env.w.t < 600:
        frame, draw = decision(e, g)
        t = e.env.w.t
        if t <= target or not intervene:
            assert draw == expected[t]['action'] and e.fb.eval_steps == steps[:t]
        if t == target:
            assert draw != alternative
        action = alternative if intervene and t == target else draw
        if retry and t == 24:
            assert draw == prior[1]['draw'] == 0 and log == prior[:1]
            action = 1
        plan = sample = obs_hash = None
        if action:
            obs_hash, plan = planner.obtain(frame, f'{seed}_{int(intervene)}_{t}', STAGE)
            valid_plan(plan, e.env)
            sample = e.net.sample(frame, frame['delay_prediction'])
            if (not intervene or t <= target) and t in requests:
                assert obs_hash == requests[t]['hash'] and sample == requests[t]['private_sample']
        if retry and t == 24:
            assert obs_hash == reference_request['hash'] and sample == reference_request['private_sample']
        timing = act(e, frame, action, plan, sample)
        e.finish_cycle(dict(t=t, action=action), 0)
        e.rng = rng_state()
        log.append(dict(t=t, draw=draw, action=action, public_hash=obs_hash, sample=sample, timing=timing))
    assert len(e.fb.eval_steps) == 600
    if not intervene:
        assert e.fb.eval_steps == steps
    atomic(OUT / STAGE / f'{seed}_{2 if retry else int(intervene)}.json',
           dict(seed=seed,pivot=target,override=intervene,retry_at_24=retry,events=log,
                burned=e.previous_burn,exploration=sum(s['exploration'] for s in e.fb.eval_steps)/600,
                coverage=sum(s['coverage'] for s in e.fb.eval_steps)/600))
    e.env.close()


if __name__ == '__main__':
    root = OUT / STAGE
    for child in ['answers', 'inbox']:
        (root / child).mkdir(parents=True, exist_ok=True)
    for src in (OUT / 'test' / 'answers').iterdir():
        dest = root / 'answers' / src.name
        if not dest.exists():
            os.link(src, dest)
    if '--retry' in sys.argv:
        experiment(19220418, True, retry=True)
        sys.exit(0)
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(experiment,s,b) for s in CASES for b in [False, True]]
        for future in futures:
            future.result()
