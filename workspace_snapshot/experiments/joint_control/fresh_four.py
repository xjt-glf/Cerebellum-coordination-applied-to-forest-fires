"""Three prespecified, interactive, public-snapshot four-arm rollouts."""
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import planning_loop as loop, four_arm as four, three_action as three, train
from .three_action_model import Gate
from .three_action_report import digest
from ..mac_gate import run
from ..mac_gate.model import parameter_hash
from ..mac_gate.runtime import actors, RUNTIME

ROOT = train.REPO / 'output/planning_loop_fresh_four_20261118'
SEEDS = [19200011, 19200012, 19200013]
MODES = ['rl_eval','h3_eval','reference_eval','policy_eval']


class Episode(loop.Episode, four.Episode):
    """Use the shared receipt/survey code and the original baseline scheduling."""


def compact(p):
    f = p['frame']
    groups = defaultdict(list)
    for person, m in zip(f['P'], f['missions']):
        assert person[0] == m['id']
        key = (person[5], person[6], str(m['waypoints']), str(person[7]))
        groups[key].append((person[0], round(person[1]), round(person[2]), person[4]))
    return dict(id=p['ticket'],t=f['t'],delay=round(f['delay_prediction']['p90']),F=f['F'],
        U=[[u[0],*map(round,u[1:4]),u[4],u[10]] for u in f['U']],
        people=[[list(k),v] for k,v in groups.items()],
        survey=sorted(f['R'],key=lambda r:r[1],reverse=True)[:6])


def parse(line):
    air, personnel, review = line.strip().split('|')
    uavs = []
    for s in air.split():
        field,*v=s.split(','); nums=list(map(int,v))
        u={'task':{'e':'explore','r':'relay','c':'charge'}[field]}
        if len(nums)==2: u['target']=nums
        if len(nums)==1: u['rescuer_id']=nums[0]
        uavs.append(u)
    assert len(uavs)==4
    people=[]
    for s in personnel.split():
        ids,task,x,y,*extra=s.split(',')
        d=dict(person_ids=[int(i) for i in ids.split('.')],task={'n':'contain','m':'move','h':'hold'}[task],
               target=[int(x),int(y)],valid_for_ticks=250)
        if task=='n': d['approach_sector']=extra[0] if extra else 'any'
        elif extra: d['waypoints']=[list(map(int,extra[j:j+2])) for j in range(0,len(extra),2)]
        people.append(d)
    return dict(uavs=uavs,people=people,review=review.strip())


def main():
    torch.set_num_threads(1)
    three.ROOT=train.ROOT=ROOT
    three.VERSION=loop.VERSION
    (ROOT/'private').mkdir(parents=True,exist_ok=True)
    prereg=dict(seeds=SEEDS,modes=MODES,index=[1005,1006,1007],horizon=600,version=loop.VERSION,
        policy_file_sha256=digest(loop.SOURCE), runtime_manifest_sha256=digest(RUNTIME/'manifest.json'),
        source_hashes={p.name:digest(p) for p in map(Path,[__file__,loop.__file__,four.__file__,three.__file__,train.__file__])},
        planner='Same in-session assistant; own public snapshot only; identical full context reuses plan. All successful legal returns accepted.')
    path=ROOT/'preregister.json'
    if path.exists(): assert json.loads(path.read_text())==prereg
    else: run.atomic(path,prereg)
    low,high=actors()
    ck=torch.load(loop.SOURCE,map_location='cpu',weights_only=False)
    gate=Gate();gate.load_state_dict(ck['model']);driver=SimpleNamespace(gate=gate,updates=4)
    assert parameter_hash(gate)==ck['model_hash']
    seed=int(sys.argv[1]);index=1005+SEEDS.index(seed)
    history=ROOT/f'{seed}_plans.jsonl'
    recorded=[json.loads(s) for s in history.read_text().splitlines()] if history.exists() else []
    cache={a['context_sha256']:a['plan'] for a in recorded}
    existing={a['ticket']:a for a in recorded}
    eps=[Episode(seed,m,index,low,high) for m in MODES]
    assert eps[1].kind=='H' and eps[0].kind!='H'
    assert len({e.environment_initial_sha256 for e in eps})==1
    for e in eps[:2]:
        e.advance(driver);e.finish()
    while True:
        batch={}
        for e in eps[2:]:
            if e.done: continue
            e.advance(driver)
            if e.pending:
                p=e.pending['public'];h=p['context_sha256']
                # Skip repeated identical contexts and preserve exact plans on replay.
                if h not in cache: batch[h]=p
            else: assert e.env.w.t==600; e.finish()
        if all(e.done for e in eps): break
        if batch:
            for p in batch.values(): print(json.dumps(compact(p),separators=(',',':')),flush=True)
            print('ANSWER',len(batch),flush=True)
            for h in batch:
                line=sys.stdin.readline()
                if not line: raise EOFError('Awaiting planner input')
                cache[h]=parse(line)
        for e in eps[2:]:
            if e.pending:
                p=e.pending['public']
                a=dict(ticket=p['ticket'],context_sha256=p['context_sha256'],plan=cache[p['context_sha256']])
                if a['ticket'] not in existing: run.append(history,a)
                else: assert a==existing[a['ticket']]
                e.respond(a,driver)
    assert parameter_hash(gate)==ck['model_hash']
    print('DONE',seed,[(e.mode, json.loads((ROOT/'private'/e.key/'metrics.json').read_text())['burned_cells']) for e in eps],flush=True)


if __name__=='__main__': main()
