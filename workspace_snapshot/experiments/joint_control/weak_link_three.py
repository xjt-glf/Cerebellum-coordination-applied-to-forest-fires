"""Same-state three-action policy improvement for a partially observed bursty link."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from . import request_value as rv, three_action as three, three_action_model as model, planning_loop as loop, train
from ..mac_gate import run
from ..mac_gate.runtime import actors

OUT=rv.ROOT/'three_action'


def rollout_reward(r,request):
    return -r['burn']+12*r['coverage']+2*r['exploration']-3*r['depletion']-.1*request


def collect(seed):
    torch.set_num_threads(1)
    root,index=rv.source(seed)
    plans={r['ticket']:r for r in map(json.loads,(root/'responses.jsonl').read_text().splitlines())}
    paired={}
    for group in ('forks','link'):
        for r in json.loads((rv.ROOT/f'{group}_{seed}.json').read_text()):
            if r['offset']<=0:paired[r['mode'],r['t'],r['offset']]=r
    low,high=actors()
    gate=model.Gate();gate.load_state_dict(torch.load(loop.SOURCE,map_location='cpu',weights_only=False)['model'])
    driver=SimpleNamespace(gate=gate,updates=4);data={}
    with tempfile.TemporaryDirectory() as tmp:
        three.ROOT=train.ROOT=Path(tmp);three.VERSION=loop.VERSION
        for mode in ('reference_eval','policy_eval'):
            e=loop.Episode(seed,mode,index,low,high)
            last=max(t for m,t,k in paired if m==mode)
            while e.env.w.t<=last:
                e.advance(driver)
                if not e.pending:break
                p=e.pending['public'];f=p['frame'];a=plans[p['ticket']]
                assert a['context_sha256']==p['context_sha256']
                for k in [0,-1,-2]:
                    key=(mode,f['t'],k);uk=(p['context_sha256'],k)
                    if key not in paired or uk in data:continue
                    v=paired[key];assert v['context']==p['context_sha256']
                    state=copy.deepcopy(f);state['delay_prediction']=rv.service(seed+70000,k).public(f)
                    qr=rv.branch(e,f,a['plan'],k,True,wait_action='QR') if e.has_llm else v['request']
                    metrics=[v['local'],v['request'] if e.has_llm else None,qr]
                    data[uk]=dict(seed=seed,t=f['t'],context=uk[0],profile=k,x=model.features(state).tolist(),
                        mask=[True,e.has_llm,True],outcomes=metrics,
                        q=[rollout_reward(z,i!=0) if z else 0. for i,z in enumerate(metrics)])
                e.respond(a,driver)
            e.env.close()
    run.atomic(OUT/f'three_{seed}.json',list(data.values()))
    print(seed,len(data),flush=True)


if __name__=='__main__':
    import sys
    collect(int(sys.argv[1]))
