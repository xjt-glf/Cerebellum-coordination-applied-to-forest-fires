"""Four-arm paired evaluation of a frozen gate under the twenty-step contract."""
import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from . import gate20 as gate, request_value as rv, three_action as three, train
from .three_action_report import digest
from ..mac_gate import run
from ..mac_gate.runtime import actors, local_candidate, RUNTIME

SOURCE = gate.ROOT
OUT = SOURCE.parent / 'gate20_four_arm_19220406_08'
SEEDS = [19220406, 19220407, 19220408]
ARMS = ('rl', 'h3', 'reference', 'policy')
PROFILE = -2


def register():
    OUT.mkdir(exist_ok=True)
    for name in ['runs','inbox','answers']:
        (OUT/name).mkdir(exist_ok=True)
    ck = SOURCE/'policy_2.pt'
    protocol = dict(seeds=SEEDS, arms=ARMS, profile=PROFILE, horizon=600,
                    allocation_interval=gate.WINDOW, gate_protocol=gate.VERSION,
                    gate_checkpoint=str(ck.relative_to(train.REPO)), checkpoint_sha256=digest(ck),
                    runtime_manifest_sha256=digest(RUNTIME/'manifest.json'),
                    source_sha256={p.name:digest(p) for p in map(Path,[__file__,gate.__file__,three.__file__])},
                    primary='strictly fewer terminal fire-affected cells than always request',
                    local='RL and H3 task labels through the same goal resolver, autonomous personnel',
                    planner='Same in-session assistant plans from each immutable public request snapshot; identical context reuses answer.',
                    seed_selection='Next three consecutive fresh development seeds, fixed before simulation; all retained.')
    manifest = OUT/'protocol.json'
    if manifest.exists():
        assert gate.read(manifest) == protocol
    else:
        run.atomic(manifest, protocol)
    frozen = OUT/'policy_2.pt'
    if not frozen.exists():
        shutil.copyfile(ck, frozen)
    assert digest(frozen) == protocol['checkpoint_sha256']


def rollout(seed, arm):
    gate.ROOT = OUT
    if arm in ('reference','policy'):
        gate.run_episode(seed, arm, PROFILE, 2)
        return
    torch.set_num_threads(1)
    dest=OUT/'runs'/f'{seed}_{arm}'
    (dest/'private').mkdir(parents=True,exist_ok=True)
    if (dest/'result.json').exists():
        return
    three.ROOT=train.ROOT=dest
    three.VERSION=gate.VERSION
    e=gate.Episode(seed,arm,1,*actors())
    e.net=rv.service(seed+70000,PROFILE)
    kind='H' if arm=='h3' else 'R'
    while e.env.w.t<600:
        t=e.env.w.t
        orders=local_candidate(e.env,e.high,kind)
        duration=min(gate.WINDOW,600-t)
        e.execution_log.append(dict(t=t,duration=duration,source=arm,orders=orders))
        e.execute(orders,duration,phase=arm)
        e.finish_cycle(dict(t=t,action=0,policy_hash=arm),0)
    result=e.finish()
    result['profile']=PROFILE
    run.atomic(dest/'result.json',result)


def launch():
    register()
    jobs=[subprocess.Popen([sys.executable,'-m',__spec__.name,'episode',str(s),a])
          for s in SEEDS for a in ARMS]
    for job in jobs:
        if job.wait():
            raise RuntimeError(f'Failed rollout: {job.args}')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest='cmd',required=True)
    sub.add_parser('run')
    ep=sub.add_parser('episode')
    ep.add_argument('seed',type=int,choices=SEEDS)
    ep.add_argument('arm',choices=ARMS)
    args=parser.parse_args()
    if args.cmd=='run':
        launch()
    else:
        rollout(args.seed,args.arm)
