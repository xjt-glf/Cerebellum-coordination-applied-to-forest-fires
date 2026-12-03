"""Twenty-step three-action gate. Training and paired evaluation share this scheduler."""
import argparse
import copy
import csv
import json
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from . import planning_loop as loop, request_value as rv, three_action as three, three_action_model as model, train
from .three_action_report import digest
from ..mac_gate import run
from ..mac_gate.model import parameter_hash
from ..mac_gate.runtime import actors, local_candidate

ROOT=train.REPO/'output/gate20_ppo_20261118'
VERSION='gate20_raw_rl_hold_current_v1'
TRAIN=[19120401,19120402,19120403,19120404]
DEV=[19220401,19220402,19220403,19220404,19220405]
WINDOW=20


class Episode(loop.Episode):
    local_window=WINDOW

    def can_hold(self):
        # After any executed plan (including local RL) there is something to continue.
        return self.env.w.t>0

    def wait_orders(self,frame,hold):
        if hold and self.can_hold():
            return [o.to_dict() for o in self.env.w.orders],list(range(len(self.env.w.orders)))
        return copy.deepcopy(frame['rl']),[]

    def background(self,n,frame=None,phase='local'):
        hold=phase=='waiting' and self.wait_action=='QH'
        remaining=min(n,600-self.env.w.t)
        while remaining:
            if hold:
                orders=[o.to_dict() for o in self.env.w.orders]
                duration=remaining
            else:
                orders=frame['rl'] if frame is not None else local_candidate(self.env,self.high)
                duration=min(self.local_window,remaining)
            self.execution_log.append(dict(t=self.env.w.t,duration=duration,phase=phase,
                controller='QH' if hold else 'QR',source='hold_existing' if hold else 'local_rl',
                orders=copy.deepcopy(orders)))
            self.execute(orders,duration,phase=phase,hold=hold)
            remaining-=duration
            frame=None


def read(path):
    return json.loads(path.read_text())


def register():
    ROOT.mkdir(parents=True,exist_ok=True)
    for sub in ['inbox','answers','runs']:(ROOT/sub).mkdir(exist_ok=True)
    cfg=dict(protocol=VERSION,actions=model.ACTIONS,local_gate_horizon=20,rl_assignment_window=20,
             waiting='QR uses local RL until return/failure; QH holds plan active at request',
             cold='QH masked before the first executed plan',formal_window=20,timeout=40,
             training_seeds=TRAIN,development_seeds=DEV,train_link_profiles=[-1,-2,-2,-2],dev_link_profile=-2,
             initial_encoder=digest(loop.SOURCE),initial_actor_head='zero logits; legal actions sampled; cold QH mass folds into QR',
             algorithm='On-policy clipped PPO; two paired 600-step batches of two training scenes each; final checkpoint frozen before development',
             primary='strictly fewer final fire-affected cells than always on each paired development seed',
             planner='in-session assistant reviews current public snapshot; same full context uses the same response')
    p=ROOT/'protocol.json'
    if p.exists():assert read(p)==cfg
    else:run.atomic(p,cfg)


def checkpoint(gate,optimizer,version):
    path=ROOT/f'policy_{version}.pt'
    torch.save(dict(model=gate.state_dict(),optimizer=optimizer.state_dict(),version=version,
        protocol=VERSION,actions=model.ACTIONS,policy_hash=parameter_hash(gate.policy)),path)
    return path


def initial():
    gate=model.Gate()
    gate.load_state_dict(torch.load(loop.SOURCE,map_location='cpu',weights_only=False)['model'])
    with torch.no_grad():
        gate.policy.actor.weight.zero_()
        gate.policy.actor.bias.zero_()
    optimizer=torch.optim.Adam([p for p in gate.policy.parameters() if p.requires_grad],lr=.001)
    if not (ROOT/'policy_0.pt').exists():checkpoint(gate,optimizer,0)
    return gate,optimizer


def run_episode(seed,arm,profile,version):
    torch.set_num_threads(1)
    dest=ROOT/'runs'/f'{seed}_{arm}'
    (dest/'private').mkdir(exist_ok=True,parents=True)
    if (dest/'result.json').exists():return
    three.ROOT=train.ROOT=dest
    three.VERSION=VERSION
    for name in ['public_prompts.jsonl','responses.jsonl']:(dest/name).write_text('')
    ck=torch.load(ROOT/f'policy_{version}.pt',map_location='cpu',weights_only=False)
    assert ck['protocol']==VERSION and ck['actions']==model.ACTIONS
    gate=model.Gate();gate.load_state_dict(ck['model']);gate.eval()
    driver=SimpleNamespace(gate=gate,updates=version)
    e=Episode(seed,arm,1,*actors())
    e.net=rv.service(seed+70000,profile)
    while e.env.w.t<600:
        e.advance(driver)
        if e.pending:
            p=e.pending['public'];h=p['context_sha256'];file=ROOT/'answers'/h
            ticket=ROOT/'inbox'/p['ticket']
            if not file.exists():
                run.atomic(ticket,p)
                while not file.exists():time.sleep(.15)
            answer=read(file);assert answer['hash']==h
            e.respond(dict(ticket=p['ticket'],context_sha256=h,plan=answer['plan']),driver)
            ticket.unlink(missing_ok=True)
    result=e.finish()
    assert result['policy_hash']==ck['policy_hash']
    result.update(profile=profile,checkpoint_version=version)
    run.atomic(dest/'result.json',result)


def batch(seeds,profiles,version):
    jobs=[]
    for seed,profile in zip(seeds,profiles,strict=True):
        for arm in ['reference','policy']:
            jobs.append(subprocess.Popen([sys.executable,'-m',__spec__.name,'episode',str(seed),arm,str(profile),str(version)]))
    for job in jobs:
        if job.wait()!=0:raise RuntimeError(f'Rollout failed: {job.args}')


def trajectory(seed,arm):
    dest=ROOT/'runs'/f'{seed}_{arm}'
    m=read(dest/'result.json');data=dest/'private'/m['key']
    return SimpleNamespace(seed=seed,rows=read(data/'transitions.json'),reward_steps=read(data/'reward_steps.json'),
                           env=SimpleNamespace(w=SimpleNamespace(t=m['t'])))


def run_all():
    torch.set_num_threads(1);torch.manual_seed(20261118)
    register();gate,optimizer=initial()
    for i in range(2):
        path=ROOT/f'policy_{i+1}.pt'
        if path.exists():
            ck=torch.load(path,map_location='cpu',weights_only=False)
            gate.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer']);continue
        seeds=TRAIN[2*i:2*i+2]
        batch(seeds,[-1,-2] if i==0 else [-2,-2],i)
        pairs=[(trajectory(s,'policy'),trajectory(s,'reference')) for s in seeds]
        log=model.update(gate,optimizer,pairs,i)
        run.atomic(ROOT/f'ppo_update_{i+1}.json',log)
        checkpoint(gate,optimizer,i+1)
    batch(DEV,[-2]*len(DEV),2)
    summarize()


def summarize():
    rows=[]
    for seed in DEV:
        pair={}
        for arm in ['reference','policy']:
            dest=ROOT/'runs'/f'{seed}_{arm}';m=read(dest/'result.json')
            path=dest/'private'/m['key']
            transitions=read(path/'transitions.json');req=read(path/'requests.json')
            execution=read(path/'execution_log.json');steps=read(path/'eval_steps.json')
            assert len(steps)==m['t']==600 and steps[-1]['burned']==m['burned_cells']
            assert sum(r['duration'] for r in transitions)==600
            for r in transitions:
                if r['action']==0:assert r['duration']==min(WINDOW,600-r['t'])
            prompts={p['ticket']:p['frame'] for p in map(json.loads,(dest/'public_prompts.jsonl').read_text().splitlines())}
            for r in req:
                t=r['snapshot_t'];frame=prompts[r['ticket']]
                wait=[x for x in execution if t<=x['t']<t+r['wait'] and x['phase']=='waiting']
                assert sum(x['duration'] for x in wait)==r['wait']
                assert all(x['controller']==r['choice'] for x in wait)
                assert wait[0]['orders']==frame['wait']
                if r['choice']=='QH':assert len(wait)==1 and wait[0]['source']=='hold_existing'
                else:assert all(x['source']=='local_rl' and x['duration']<=20 for x in wait)
            pair[arm]=m
        g=pair['policy'];b=pair['reference']
        assert g['initial_state_sha256']==b['initial_state_sha256']
        rows.append(dict(seed=seed,gate_burn=g['burned_cells'],always_burn=b['burned_cells'],
            delta=g['burned_cells']-b['burned_cells'],gate_requests=g['requests'],always_requests=b['requests'],
            L=g['action_counts'][0],QH=g['action_counts'][1],QR=g['action_counts'][2],
            gate_coverage=g['cov_mean'],always_coverage=b['cov_mean'],gate_exploration=g['mean_exploration'],
            always_exploration=b['mean_exploration'],gate_fusion=g['fusion'],always_fusion=b['fusion']))
    with (ROOT/'comparison.csv').open('w') as out:
        w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    delta=[r['delta'] for r in rows]
    run.atomic(ROOT/'summary.json',dict(wins=sum(x<0 for x in delta),ties=delta.count(0),
        losses=sum(x>0 for x in delta),mean_delta=float(np.mean(delta)),rows=rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    subs=parser.add_subparsers(dest='command',required=True)
    for cmd in ['run','report']:subs.add_parser(cmd)
    ep=subs.add_parser('episode')
    ep.add_argument('seed',type=int);ep.add_argument('arm',choices=['policy','reference'])
    ep.add_argument('profile',type=int);ep.add_argument('version',type=int)
    args=parser.parse_args()
    if args.command=='run':run_all()
    elif args.command=='report':summarize()
    else:run_episode(args.seed,args.arm,args.profile,args.version)
