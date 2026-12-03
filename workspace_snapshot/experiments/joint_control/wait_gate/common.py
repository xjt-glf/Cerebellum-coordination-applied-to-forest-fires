"""Data partition and experiment registration for conditional wait-policy improvement."""
import json
import os
from ..fire_gate import planner
from ..fire_gate.protocol import REPO, OLD, OUT as PREVIOUS, TEST as DEVELOPMENT, atomic, digest, read

OUT = REPO/'output/wait_gate_terminal_v1'
BASE = OLD/'policy_2.pt'
HELDOUT = {19220418+i:i for i in range(5)}
THRESHOLDS = [60,160,255,375]
ARMS = ['rl','h3','reference','old','policy']

def development_folder(seed):
    return PREVIOUS/'test'/'runs'/f'{seed}_old'

def private_folder(folder):
    return folder/'private'/read(folder/'result.json')['key']

def register():
    OUT.mkdir(exist_ok=True)
    for stage in ['development','test']:
        for sub in ['answers','inbox','runs']:
            (OUT/stage/sub).mkdir(exist_ok=True,parents=True)
    (OUT/'snapshots').mkdir(exist_ok=True)
    anchors={}
    for seed in DEVELOPMENT:
        requests=read(private_folder(development_folder(seed))/'requests.json')
        anchors[seed]=[next(r['snapshot_t'] for r in requests if r['snapshot_t']>=t) for t in THRESHOLDS]
        assert len(set(anchors[seed]))==len(THRESHOLDS)
    cfg=dict(anchors=anchors,development=DEVELOPMENT,heldout=HELDOUT,arms=ARMS,
        source_checkpoint_sha256=digest(BASE),horizon=600,timeout=50,local_window=20,
        objective='terminal cumulative fire-affected cells',continuation='frozen original PPO samples at all subsequent decision points',
        selector='bounded, regularized fitted Monte Carlo return difference; conditional exponential policy improvement, temperature 12 cells, maximum log-odds change 1.5',
        request_control='original PPO categorical draw fixes the request versus local decision at every identical state',
        seeds_fixed_before_training=True,planner='blind independent in-session decisions, reused only on identical public observation hashes',
        source_hashes={p.name:digest(p) for p in (REPO/'workspace_snapshot/experiments/joint_control/wait_gate').glob('*.py') if p.name in ['common.py','collect.py','selector.py']})
    path=OUT/'protocol.json'
    if path.exists():
        assert read(path)==json.loads(json.dumps(cfg))
    else:
        atomic(path,cfg)
    # Historical plans are direct assistant orders. Held-out evaluation has a separate empty answer store.
    for src in (PREVIOUS/'test'/'answers').iterdir():
        dest=OUT/'development'/'answers'/src.name
        if not dest.exists():os.link(src,dest)
    return anchors

def configure_planner():
    planner.OUT=OUT
