"""Estimate the advantage of requesting now with paired simulator rollouts."""
import argparse
import copy
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cloudpickle
import numpy as np
import torch
from torch import nn

from . import planning_loop as loop, three_action as three, train
from . import three_action_model as model
from .three_action_report import digest
from ..mac_gate import run
from ..mac_gate.latency import Latency, timing
from ..mac_gate.runtime import actors, restore_rng

ROOT=train.REPO/'output/request_value_gate_v1'
TRAIN=[19200008,19200009,19200011,19200012,19200013]
DEV=list(range(19200014,19200019))
OFFSETS=[0,10]
HORIZON=120


class Service(Latency):
    """Extra inference service time, in integer physical steps; same private draws."""
    def __init__(self, seed, extra):
        super().__init__(seed)
        self.extra=extra

    def public(self, frame):
        p=super().public(frame)
        if self.extra:
            for key in ['mean','p50','p90']:
                p[key]+=self.extra
            rng=np.random.default_rng(813789)
            queue=(rng.random(4096)<1/6)*12
            compute=np.maximum(1,6+queue+rng.normal(0,1,4096))
            gateway=p['gateway']
            z=p['distances'][gateway]/50 if gateway is not None else 0.
            delay=np.ceil(1+2*z*z+2*p['network_queue']+rng.exponential(.25,(2,4096)).sum(0)+compute)
            p['p_timeout']=float(np.mean(delay+self.extra>40))
        return p

    def sample(self,frame,prediction):
        s=super().sample(frame,prediction)
        s['compute']+=self.extra
        s['delay']+=self.extra
        return s


class BurstyLink(Latency):
    """Correlated excess transmission time in a partially observed two-state link."""
    def __init__(self, seed, severity):
        super().__init__(seed)
        self.severity=severity
        gen=np.random.default_rng(seed+113573)
        self.bad=np.zeros(601,dtype=bool)
        self.bad[0]=gen.random()<.05/.115
        for t in range(1,601):
            self.bad[t]=gen.random()<(.935 if self.bad[t-1] else .05)

    def additional(self,distance,bad):
        return 1+.012*distance+self.severity*(10+.075*distance)*bad

    def public(self,frame):
        p=super().public(frame);t=frame['t'];age=t%10
        last=float(self.bad[t-age])
        stationary=.05/.115
        prob=stationary+(last-stationary)*(.885**age)
        rng=np.random.default_rng(813789)
        queue=(rng.random(4096)<1/6)*12
        compute=np.maximum(1,6+queue+rng.normal(0,1,4096))
        distance=p['distances'][p['gateway']] if p['gateway'] is not None else 0.
        base=1+2*(distance/50)**2+2*p['network_queue']+rng.exponential(.25,(2,4096)).sum(0)+compute
        delays=np.ceil(base+self.additional(distance,(rng.random(4096)<prob)))
        p.update(mean=float(delays.mean()),p50=float(np.quantile(delays,.5)),p90=float(np.quantile(delays,.9)),
                 p_timeout=float((delays>40).mean()),link_last_bad=bool(last),link_bad_probability=prob,
                 prediction='last_announced_link_and_queue_stationary_compute_prior')
        return p

    def sample(self,frame,prediction):
        s=super().sample(frame,prediction)
        extra=self.additional(prediction['distances'][s['gateway']],self.bad[frame['t']])
        s['network']=float(s['network']+extra)
        s['delay']=int(np.ceil(s['network']+s['compute']))
        return s


def service(seed, profile):
    return BurstyLink(seed,-profile) if profile<0 else Service(seed,profile)


def inputs(f):
    p=f['P']; u=f['U']; d=f['delay_prediction']; a=f['acceptance_feedback']
    fronts=[c for c in f['F'] if any(v is not None for v in c[3:])]
    working=[m for m in f['missions'] if m['window']>=5 and m['progress']>.5]
    sizes=[c[2] for c in fronts]; counts=[]; arrivals=[]
    for c in fronts:
        tips=[v for v in c[3:] if v is not None]
        distances=[min(np.hypot(v[0]-person[1],v[1]-person[2]) for v in tips) for person in p]
        arrivals.append(min(distances)/100)
        counts.append(sum(distance<=12 and person[4]<=5 for distance,person in zip(distances,p)))
    age=a['adopted_age']
    return np.array([f['t']/600, float(a['adopted']==0), min(120,age if age is not None else 120)/120,
        d['mean']/40,d['p90']/40,d['p_timeout'],f['progress'][0],f['progress'][3],
        len(fronts)/5,sum(sizes)/500, max(sizes,default=0)/200,
        sum(x==0 for x in counts)/5,np.mean(arrivals) if arrivals else 0,
        sum(person[5]=='auto' for person in p)/10,sum(person[6]=='blocked' for person in p)/10,
        len(working)/10,sum(person[4]>10 for person in p)/10,
        sum(m['outcome']=='coverage_fallback' and m['outcome_age']<=40 for m in f['missions'])/10,
        sum(v[3]<200 for v in u)/4,min(v[6] for v in u)/600,
        float(bool(fronts))*d['mean']/40, (len(working)/10)*d['mean']/40],np.float32)


def timing_inputs(f):
    """Projected queue relief over the optional five-step wait, from public announcements."""
    d=f['delay_prediction'];age=d['announcement_age']
    pnet=1/6+(float(d['network_queue']>0)-1/6)*(.88**age)
    net_relief=(pnet-1/6)*(1-.88**5)*12
    bad=d.get('link_bad_probability',0.)
    link_relief=(bad-.05/.115)*(1-.885**5) if 'link_bad_probability' in d else 0.
    return np.r_[inputs(f),np.float32([age/10,pnet,bad,net_relief/6,link_relief*2])]


def register():
    ROOT.mkdir(exist_ok=True)
    cfg=dict(training_seeds=TRAIN,development_seeds=DEV,profiles_extra_service_steps=OFFSETS,
        fork_horizon=HORIZON,horizon=600,anchor_times=[0,70,140,210,280,350,420,490],
        branches=['one request with recorded own-context plan','protected local RL'],
        continuation='protected local RL for equal remaining physical horizon',
        reward='minus incremental fire cells + 12 * mean coverage + 2 * mean exploration - 3 * additional depleted UAVs - 0.1 per request',
        gate='regress centered rollout return difference, deterministic request when predicted advantage positive, otherwise local RL for 5 steps',
        eval='in-session assistant on own public snapshot; accept all legal responses; equal planners and protocol; old-plan wait/cold RL',
        primary='natural delay, strict fewer final fire cells versus always; high-delay scores separate',policy_initial_sha256=digest(loop.SOURCE))
    path=ROOT/'design.json'
    if path.exists():assert json.loads(path.read_text())==cfg
    else:run.atomic(path,cfg)


def source(seed):
    first=seed in TRAIN[:2]
    root=loop.ROOT if first else train.REPO/'output/planning_loop_fresh_four_20261118'
    index=(1002+TRAIN.index(seed)) if first else (1005+TRAIN[2:].index(seed))
    return root,index


def branch(e,frame,plan,extra,request,postpone=0,wait_action=None):
    sim=cloudpickle.loads(cloudpickle.dumps(e))
    restore_rng(sim.rng)
    sim.net=service(e.seed+70000,extra)
    t=frame['t']; end=min(t+HORIZON,600)
    f=copy.deepcopy(frame); f['delay_prediction']=sim.net.public(f)
    if postpone:
        sim.background(min(postpone,end-t),f)
        f=sim.peek()
    if request and f['delay_prediction']['available']:
        s=sim.net.sample(f,f['delay_prediction'])
        tm=timing(f['t'],s['delay'],s['failure'])
        sim.wait_action=wait_action or ('QH' if sim.has_llm else 'QR')
        f['wait']=copy.deepcopy(f['wait_candidates'][sim.wait_action])
        sim.background(tm['wait'],f,phase='waiting')
        if tm['accepted']:
            sim.has_llm=True
            sim.last_adopted=sim.env.w.t
            sim.execute(plan['uavs'],tm['formal_steps'],plan['people'],'fork_formal')
        else:sim.background(tm['formal_steps'],phase='failed')
    sim.background(end-sim.env.w.t, None if request else f)
    rows=sim.fb.eval_steps[t:end]
    result=dict(burn=rows[-1]['burned']-e.previous_burn,coverage=float(np.mean([r['coverage'] for r in rows])),
                exploration=float(np.mean([r['exploration'] for r in rows])),depletion=len(sim.env.depleted)-len(e.env.depleted))
    sim.env.close()
    return result


def collect(seed, stressed=False, timed=False):
    torch.set_num_threads(1)
    root,index=source(seed)
    plans={r['ticket']:r for r in map(json.loads,(root/'responses.jsonl').read_text().splitlines())}
    earlier={}
    if timed:
        for prefix in ['forks','link']:
            for r in json.loads((ROOT/f'{prefix}_{seed}.json').read_text()):
                earlier[r['context'],r['offset']]=r
    low,high=actors();gate=model.Gate();gate.load_state_dict(torch.load(loop.SOURCE,map_location='cpu',weights_only=False)['model'])
    driver=SimpleNamespace(gate=gate,updates=4); rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        three.ROOT=train.ROOT=Path(tmp);three.VERSION=loop.VERSION
        for mode in ['reference_eval','policy_eval']:
            e=loop.Episode(seed,mode,index,low,high)
            thresholds=iter(range(0,491,70));target=next(thresholds,None)
            while target is not None and e.env.w.t<600:
                e.advance(driver)
                if not e.pending:break
                p=e.pending['public'];f=p['frame'];a=plans[p['ticket']]
                assert a['context_sha256']==p['context_sha256']
                if f['t']>=target:
                    target=next(thresholds,None)
                    if not timed:local=branch(e,f,a['plan'],0,False)
                    for extra in ([0,-1,-2] if timed else [-1,-2] if stressed else OFFSETS):
                        if timed:
                            req=earlier[p['context_sha256'],extra]['request']
                            local=branch(e,f,a['plan'],extra,True,postpone=5)
                        else:req=branch(e,f,a['plan'],extra,True)
                        state=copy.deepcopy(f);state['delay_prediction']=service(seed+70000,extra).public(f)
                        advantage=local['burn']-req['burn']+12*(req['coverage']-local['coverage'])+2*(req['exploration']-local['exploration'])-3*(req['depletion']-local['depletion'])-(0. if timed else .1)
                        rows.append(dict(seed=seed,mode=mode,t=f['t'],offset=extra,context=p['context_sha256'],
                            x=inputs(state).tolist(),adv=float(advantage),local=local,request=req))
                e.respond(a,driver)
            e.env.close()
    prefix='timed' if timed else 'link' if stressed else 'forks'
    run.atomic(ROOT/f'{prefix}_{seed}.json',rows)
    print(seed,len(rows),flush=True)


class Value(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(22,20),nn.Tanh(),nn.Linear(20,1))
    def forward(self,x):return self.net(x).squeeze(-1)


def fit():
    torch.set_num_threads(1); rows=[]
    for seed in TRAIN:
        for group in ['forks','link']:
            rows.extend(r for r in json.loads((ROOT/f'{group}_{seed}.json').read_text()) if r['offset']<=0)
    rows=list({(r['context'],r['offset']):r for r in rows}.values())
    def train_one(data):
        torch.manual_seed(59); net=Value()
        x=torch.tensor([r['x'] for r in data]); y=torch.tensor([r['adv'] for r in data]).clip(-35,35)
        mu=x.mean(0);sd=x.std(0).clamp_min(.15)
        opt=torch.optim.AdamW(net.parameters(),lr=.008,weight_decay=.03)
        for epoch in range(220):
            loss=torch.nn.functional.smooth_l1_loss(net((x-mu)/sd),y,beta=2)
            opt.zero_grad();loss.backward();opt.step()
        return net,mu,sd
    cv=[]
    for seed in TRAIN:
        net,mu,sd=train_one([r for r in rows if r['seed']!=seed])
        hold=[r for r in rows if r['seed']==seed]; y=np.array([r['adv'] for r in hold])
        pred=net((torch.tensor([r['x'] for r in hold])-mu)/sd).detach().numpy()
        cv.append(dict(seed=seed,n=len(y),request_share=float((pred>0).mean()),gain_vs_request=float(np.where(pred>0,0,-y).mean())))
    net,mu,sd=train_one(rows)
    torch.save(dict(model=net.state_dict(),mean=mu,scale=sd),ROOT/'candidate.pt')
    run.atomic(ROOT/'training.json',dict(unique_examples=len(rows),cv=cv,training_steps=220,
        algorithm='paired finite-horizon rollout policy improvement; Huber action-value difference regression',hash=digest(ROOT/'candidate.pt')))
    print(cv,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['register','collect','stress','timed','fit']);ap.add_argument('seed',nargs='?',type=int)
    a=ap.parse_args()
    if a.action=='register':register()
    elif a.action in ('collect','stress','timed'):collect(a.seed,a.action=='stress',a.action=='timed')
    else:fit()
