"""Replay the cached always-call baselines through the unmodified three-action scheduler."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import sys
import torch
from .weak_link_three import OUT
from . import request_value as rv, three_action as three, planning_loop as loop, train, three_action_model as model
from ..mac_gate import run
from ..mac_gate.runtime import actors


def replay(seed):
    torch.set_num_threads(1)
    g=model.Gate();d=SimpleNamespace(gate=g,updates=0);low,high=actors()
    records=[]
    for k in [0,-2]:
        src=rv.ROOT/'development'/f'{seed}_always_{k}'
        summary=json.loads((src/'result.json').read_text())
        history=[json.loads(line) for line in (src/'responses.jsonl').read_text().splitlines()]
        steps=json.loads((src/'private'/summary['key']/'eval_steps.json').read_text())
        with tempfile.TemporaryDirectory() as td:
            three.ROOT=train.ROOT=Path(td);three.VERSION=loop.VERSION
            e=loop.Episode(seed,'reference_audit',1008+rv.DEV.index(seed),low,high)
            e.net=rv.service(seed+70000,k)
            assert e.environment_initial_sha256==summary['initial_state_sha256']
            for ans in history:
                e.advance(d);pub=e.pending['public'];assert pub['context_sha256']==ans['context_sha256']
                e.respond(dict(ans,ticket=pub['ticket']),d)
            if e.env.w.t<600:e.advance(d)
            assert e.env.w.t==600 and e.fb.eval_steps==steps
            records.append(dict(seed=seed,profile=k,steps=len(steps),matching_requests=len(history)))
            e.env.close()
    run.atomic(OUT/f'baseline_audit_{seed}.json',records)


if __name__=='__main__':replay(int(sys.argv[1]))
