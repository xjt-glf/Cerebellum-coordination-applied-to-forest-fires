"""Collect paired outcomes when a return could duplicate or interrupt a crew deployment."""
from concurrent.futures import ProcessPoolExecutor
import cloudpickle
import torch
from . import repeated_plan, precision_option, geometry
from .future_pairs import reseed_after
from .runtime import ROOT, read, atomic, configure
from .. import engine, common
from ...joint_control.return_gate.core import new_env
from ...mac_gate.runtime import rng_state, restore_rng

TRAIN = tuple(range(18328001, 18328025))
STORE = ROOT / 'precision_extra_training'


def jobs():
    return [(s, b) for i, s in enumerate(TRAIN) for b in (-1, i % 5)]


def eligible(x):
    return precision_option.opportunity(x) or repeated_plan.eligible(x)


def run(job):
    seed, band = job
    path = STORE / f'{seed}_{band}'
    path.mkdir(parents=True, exist_ok=True)
    if (path/'case.json').exists():
        return
    assert seed not in common.SEEDS
    torch.set_num_threads(1)
    configure()
    engine.encode = geometry.encode
    env = new_env(seed, band, 0)
    gate = common.gate()
    anchor = []

    def capture(e, frame, action, command, duration, row):
        if eligible(row['x']):
            anchor.append((cloudpickle.dumps((e, rng_state())), frame, action, command, duration, row))

    try:
        while not anchor and env.env.w.t <= 240:
            engine.cycle(env, gate, engine.accept_all, f'deploy_scan_{seed}_{band}', [], capture)
    finally:
        env.env.close()
    if not anchor:
        atomic(path/'case.json', dict(seed=seed, band=band, eligible=False))
        return
    assert len(anchor) == 1
    blob, frame, action, command, duration, row = anchor[0]
    at = row['arrival']
    gains = []
    for salt in (0, 1, 2):
        burns = []
        for adopt in (True, False):
            done = path/f'{salt}_{int(adopt)}.json'
            if not done.exists():
                e, state = cloudpickle.loads(blob)
                try:
                    restore_rng(state)
                    if salt:
                        reseed_after(e.net, at, salt)
                    engine.apply_return(e, frame, action, command, duration, adopt)
                    while e.env.w.t < 600:
                        engine.cycle(e, gate, engine.accept_all, f'deploy_{seed}_{band}_{salt}_{int(adopt)}', [])
                    assert len(e.fb.eval_steps) == 600
                    atomic(done, dict(burn=e.previous_burn))
                finally:
                    e.env.close()
            burns.append(read(done)['burn'])
        gains.append(burns[0] - burns[1])
    atomic(path/'case.json', dict(seed=seed, band=band, eligible=True, arrival=at, hash=row['hash'],
                                  x=row['x'], gains=gains))


if __name__ == '__main__':
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(run, jobs()))
