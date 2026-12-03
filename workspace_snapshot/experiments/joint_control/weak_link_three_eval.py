"""Deploy the trained three-action policy through the original PPO episode scheduler."""
import json
import sys
import time
from types import SimpleNamespace

import torch
from . import request_value as rv, three_action as three, three_action_model as model, planning_loop as loop, train
from .weak_link_three import OUT
from ..mac_gate import run
from ..mac_gate.runtime import actors
from ..mac_gate.model import parameter_hash


def main(seed,profile):
    torch.set_num_threads(1)
    shared=rv.ROOT/'development'
    dest=shared/f'{seed}_gate3_{profile}';dest.mkdir(parents=True,exist_ok=True)
    (dest/'private').mkdir(exist_ok=True)
    three.ROOT=train.ROOT=dest;three.VERSION=loop.VERSION
    if (dest/'result.json').exists():return
    for name in ['responses.jsonl','public_prompts.jsonl']:(dest/name).write_text('')
    low,high=actors()
    ck=torch.load(OUT/'gate.pt',map_location='cpu',weights_only=False)
    assert ck['actions']==['L','QH','QR']
    g=model.Gate();g.load_state_dict(ck['model']);g.eval()
    assert parameter_hash(g.policy)==ck['policy_hash']
    d=SimpleNamespace(gate=g,updates=5)
    e=loop.Episode(seed,f'gate3_{profile}',1008+rv.DEV.index(seed),low,high)
    e.net=rv.service(seed+70000,profile)
    # Use the original scheduling, waiting and receipt procedures with no overrides.
    while e.env.w.t<600:
        e.advance(d)
        if e.pending:
            p=e.pending['public'];h=p['context_sha256'];answer=shared/'answers'/h
            if not answer.exists():
                run.atomic(shared/'inbox'/p['ticket'],p)
                while not answer.exists():time.sleep(.2)
            a=json.loads(answer.read_text());assert a['hash']==h
            e.respond(dict(ticket=p['ticket'],context_sha256=h,plan=a['plan']),d)
            (shared/'inbox'/p['ticket']).unlink(missing_ok=True)
    m=e.finish()
    assert m['policy_hash']==ck['policy_hash']
    run.atomic(dest/'result.json',m)


if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]))
