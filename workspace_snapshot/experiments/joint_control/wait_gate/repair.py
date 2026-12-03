"""Refit the original pairs after normalizing coordinate representation only."""
import csv
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import cloudpickle
import numpy as np
import torch

from . import common, run
from .selector import WaitSelector, inputs
from ..fire_gate import episode, planner
from ..fire_gate.protocol import atomic, read

ORIGINAL = common.OUT
CORRECTED = ORIGINAL / 'coordinate_repair'


def canonical_frame(frame):
    candidates = {}
    for choice, orders in frame['wait_candidates'].items():
        normalized = []
        for order in orders:
            target = order.get('target')
            normalized.append(dict(order, target=list(target)) if target is not None else order)
        candidates[choice] = normalized
    return dict(frame, wait_candidates=candidates)


class CanonicalWaitSelector(WaitSelector):
    def select(self, frame, probs, original_action, seed, cycle):
        return super().select(canonical_frame(frame), probs, original_action, seed, cycle)


def prepare():
    CORRECTED.mkdir(exist_ok=True)
    for name in ['answers', 'inbox', 'runs']:
        (CORRECTED / 'test' / name).mkdir(parents=True, exist_ok=True)
    development = CORRECTED / 'development' / 'runs'
    development.mkdir(parents=True, exist_ok=True)
    for src in (ORIGINAL / 'test' / 'answers').iterdir():
        dest = CORRECTED / 'test' / 'answers' / src.name
        if not dest.exists():
            os.link(src, dest)
    for seed in common.HELDOUT:
        for arm in common.ARMS:
            if arm == 'policy':
                continue
            dest = CORRECTED / 'test' / 'runs' / f'{seed}_{arm}'
            if not dest.exists():
                dest.symlink_to(os.path.relpath(ORIGINAL / 'test' / 'runs' / dest.name, dest.parent), target_is_directory=True)
    anchors = read(ORIGINAL / 'protocol.json')['anchors']
    training_changes = []
    for seed, steps in anchors.items():
        for step in steps:
            name = f'{seed}_{step}'
            _, frame, *_ = cloudpickle.loads((ORIGINAL / 'snapshots' / (name + '.pkl')).read_bytes())
            row = read(ORIGINAL / 'development' / 'runs' / (name + '.json'))
            corrected = inputs(canonical_frame(frame))
            assert np.allclose(inputs(frame), row['features'])
            assert all(a == b for i, (a, b) in enumerate(zip(corrected, row['features'])) if i != 5)
            training_changes.append(dict(seed=seed,t=step,raw=row['features'][5],canonical=corrected[5]))
            atomic(development / (name + '.json'), dict(row, features=corrected))
    with (CORRECTED / 'feature_audit.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=training_changes[0])
        writer.writeheader()
        writer.writerows(training_changes)
    atomic(CORRECTED / 'protocol.json', dict(read(ORIGINAL / 'protocol.json'),
        repair='Normalize tuple/list coordinates in the wait-order comparison. Original fits and all controls retained. Same seeds are a paired software regression check.'))
    if not (CORRECTED / 'fit.json').exists():
        run.OUT = CORRECTED
        run.freeze({int(s): steps for s, steps in anchors.items()})


def evaluate(seed):
    torch.set_num_threads(1)
    episode.OUT = planner.OUT = CORRECTED
    episode.TEST = common.HELDOUT
    saved = torch.load(CORRECTED / 'policy_2.pt', map_location='cpu', weights_only=False)
    selector = CanonicalWaitSelector(saved['wait_head'], saved['base_hash'])
    assert saved['policy_hash'] == selector.policy_hash
    episode.play('test', seed, 'policy', 2, wait_selector=selector)


if __name__ == '__main__':
    if len(sys.argv) > 1:
        evaluate(int(sys.argv[1]))
    else:
        prepare()
        def launch(seed):
            with (CORRECTED / f'job_{seed}.log').open('w') as f:
                subprocess.run([sys.executable, '-m', __spec__.name, str(seed)], stdout=f, stderr=subprocess.STDOUT, check=True)
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(launch, common.HELDOUT))
