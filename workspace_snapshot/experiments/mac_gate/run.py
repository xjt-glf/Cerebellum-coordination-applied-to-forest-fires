"""Persistent file-inbox online learning. The program never generates LLM plans."""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import cloudpickle
import numpy as np
import torch

from .runtime import (ROOT, VERSION, actors, CausalEnv, Feedback, execute, local_candidate,
    old_wait_plan, rng_state, restore_rng, seed_all, valid_plan)
from .latency import Latency, timing
from .model import Gate, features, features_relational, parameter_hash, update

PROTOCOL = '''MAC ONLINE GATE PLANNER v1. Use only this ticket's frozen PUBLIC frame.
The gate has already chosen to request; you only generate a complete joint plan.
Actual future delay, true fire map and undelivered person positions are hidden.
delay_prediction is synthetic and uncertain. During delay the displayed wait UAV
orders run. Arriving legal plans execute for 20 steps. Personnel missions persist
across local UAV strategy switches until replaced, completed, expired or lost link.
Covered people can receive new commands; uncovered people autonomously use their
own private maps. People with no command and no known fire stand still. You may
proactively move them to places without known fire. Direct person sharing <10;
live UAVs share globally; person-UAV radius12; base radius15. No power=no UAV link.
UAV energy600, cost2.5/step, movement<=1 per axis/step, sensing square radius4.
People move .5/step. Pads [(10,10),(10,90),(90,90),(90,10),(10,50),(50,10),(50,90),(90,50)].
Coordinates 0..99 are reachable. Keep useful personnel paths and charge completion.
Consider fire suppression, coverage AND exploration, including relay relief.
U=[id,x,y,E,[task,target,person],distance,return_margin,on_pad,E_gain,target_unknown,links].
P=[id,last_x,last_y,connected,telemetry_age,task,state,last_target,TTL,pending].
F=[cx,cy,known_active_size,healthy_approach_W,E,S,N]. All known clusters are listed.
R=[tile_id,unknown_count,candidate_x,candidate_y,gain9x9], tile_id=5*xbin+ybin.
progress=[known_fraction,new_known,interval_mean_coverage,current_coverage].
Output {ticket,context_sha256,plan:{uavs:[4 orders in ID order],people:[],review:"..."}}.
UAV task explore/patrol needs target; relay needs target or rescuer_id; charge can
name a pad. Personnel: person_ids,task(move/contain/hold/retreat/auto),target,
optional approach_sector(any/west/east/south/north),valid_for_ticks<=3000.
Do not reset unchanged people missions unnecessarily; empty people preserves them.
No scripted answer generation; the in-session assistant reviews each actual frame.
'''


def dumps(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(',',':'))


def atomic(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(dumps(obj));tmp.replace(path)


def append(path,obj):
    with Path(path).open('a') as f:f.write(dumps(obj)+'\n')


class Episode:
    def __init__(self,seed,kind,index,low,high):
        self.seed,self.kind,self.index=seed,kind,index
        self.key=hashlib.sha256(f'macgate-v1:{seed}:{kind}:{index}'.encode()).hexdigest()[:10]
        seed_all(seed);self.env=CausalEnv(seed,4,low)
        self.high=high;self.fb=Feedback();self.fb.last_energy=np.array([u.e for u in self.env.e.uavs])
        self.env._audit_hook=self.hook
        self.net=Latency(seed+70000)
        self.requests=0;self.last_request=None;self.last_choice=None;self.has_llm=False
        self.pending=None;self.rows=[];self.request_log=[];self.reward_steps=[]
        self.previous_burn=int((self.env.e.grid['burning_state']>0).sum())
        self.initial_burn=self.previous_burn;self.previous_depleted=0
        self.rng=rng_state();self.cycle=0;self.done=False
        self.sample_rng=torch.Generator().manual_seed(seed+887+index)

    def hook(self,env):
        self.fb.hook(env);s=self.fb.eval_steps[-1]
        delta=s['burned']-self.previous_burn
        dead=len(env.depleted)-self.previous_depleted
        components=dict(fusion=.5*(s['coverage']+s['exploration'])/600,
                        fire=-.5*delta/500,depletion=-float(dead),
                        disconnect=-.1*float((env.lost>20).mean())/600)
        self.reward_steps.append(dict(t=env.w.t,reward=sum(components.values()),**components))
        self.previous_burn=s['burned'];self.previous_depleted=len(env.depleted)

    def public(self,cost):
        rl=local_candidate(self.env,self.high,'H' if self.kind=='H' else 'R')
        wait=old_wait_plan(self.env,rl,self.has_llm)[0] if self.kind=='A' else copy.deepcopy(rl)
        f=self.fb.frame(self.env,rl,wait)
        # Do not expose old pending command objects, only its known presence.
        for p in f['P']:p[9]=bool(p[9])
        f['gate_history']=[self.last_choice,None if self.last_request is None else self.env.w.t-self.last_request,self.requests]
        f['request_cost']=cost;f['delay_prediction']=self.net.public(f)
        return f

    def advance(self,driver):
        restore_rng(self.rng)
        while self.env.w.t<600 and self.pending is None:
            f=self.public(driver.cost)
            x=features_relational(f) if driver.model.encoder[0].in_features==541 else features(f)
            mask=[True,f['delay_prediction']['available']]
            with torch.no_grad():
                logits,value=driver.model(torch.tensor(x)[None],torch.tensor([mask]))
                dist=torch.distributions.Categorical(logits=logits)
                if self.kind in ['R','H']:a=0
                elif self.kind in ['A','B']:a=int(mask[1])
                elif self.kind in ['student_deterministic','student_relational','ppo_eval']:a=int(logits.argmax(-1)[0])
                else:a=int(torch.multinomial(logits.softmax(-1)[0],1,generator=self.sample_rng))
                lp=float(dist.log_prob(torch.tensor([a])));v=float(value[0])
            row=dict(t=self.env.w.t,features=x.tolist(),mask=mask,action=a,log_prob=lp,value=v,
                     policy_version=driver.updates,policy_hash=parameter_hash(driver.model))
            if a==0:
                execute(self.env,f['rl'],20,people=[],phase='local_preserve_people')
                self.finish_cycle(row,0);continue
            self.requests+=1;self.last_request=self.env.w.t
            ticket=f'{self.key}-{self.cycle:03d}'
            context=dict(protocol_version='mac-planner-v1',frame=f)
            sha=hashlib.sha256(dumps(context).encode()).hexdigest()
            public=dict(ticket=ticket,context_sha256=sha,**context)
            # Draw private delay before response. No private event enters public JSON.
            sample=self.net.sample(f,f['delay_prediction'])
            self.pending=dict(public=public,row=row,sample=sample,created=time.monotonic())
            append(ROOT/'public_prompts.jsonl',public)
        self.rng=rng_state()

    def finish_cycle(self,row,fee):
        end=self.env.w.t;row.update(end=end,duration=end-row['t'],terminal=end==600,
            reward=sum(s['reward'] for s in self.reward_steps[row['t']:end])-fee,
            request_cost=fee)
        self.rows.append(row);self.cycle+=1;self.last_choice='QR' if row['action'] else 'L'

    def respond(self,response,driver):
        restore_rng(self.rng);p=self.pending;public=p['public']
        assert response['ticket']==public['ticket'] and response['context_sha256']==public['context_sha256']
        plan=response['plan'];valid_plan(plan,self.env)
        f=public['frame'];s=p['sample'];tm=timing(f['t'],s['delay'],s['failure'])
        left=tm['wait'];wait=f['wait'];first=True
        while left:
            if not first:
                rl=local_candidate(self.env,self.high)
                wait=old_wait_plan(self.env,rl,self.has_llm)[0] if self.kind=='A' else rl
            n=min(20,left);execute(self.env,wait,n,people=[],phase='waiting_preserve_people')
            left-=n;first=False
        if self.env.w.t<600:
            if tm['accepted']:
                execute(self.env,plan['uavs'],tm['formal_steps'],people=plan.get('people',[]),phase='llm_formal')
                self.has_llm=True
            else:
                execute(self.env,local_candidate(self.env,self.high),tm['formal_steps'],people=[],phase='return_fallback')
        rec=dict(ticket=public['ticket'],snapshot_t=f['t'],prediction=f['delay_prediction'],
                 private_sample=s,**tm,end=self.env.w.t,response_wall_seconds=time.monotonic()-p['created'],
                 response_sha256=hashlib.sha256(dumps(response).encode()).hexdigest())
        self.request_log.append(rec)
        append(ROOT/'responses.jsonl',response)
        self.finish_cycle(p['row'],driver.cost);self.pending=None;self.rng=rng_state()

    def finish(self):
        assert self.env.w.t==600 and len(self.fb.eval_steps)==600
        m=self.env.metrics();m.update(kind=self.kind,key=self.key,index=self.index,requests=self.requests,
            initial_burn=self.initial_burn,mean_exploration=float(np.mean([s['exploration'] for s in self.fb.eval_steps])),
            total_reward=sum(r['reward'] for r in self.rows),decisions=len(self.rows),
            accepted=sum(r['accepted'] for r in self.request_log),environment_version=VERSION)
        m['fusion']=.5*(m['cov_mean']+m['mean_exploration'])
        path=ROOT/'private'/self.key;path.mkdir(exist_ok=True)
        for name,obj in [('metrics',m),('transitions',self.rows),('requests',self.request_log),
                         ('eval_steps',self.fb.eval_steps),('reward_steps',self.reward_steps),
                         ('personnel_events',self.env.e.personnel_controller.events)]:
            atomic(path/f'{name}.json',obj)
        self.done=True;self.env.close();return m


class Driver:
    def __init__(self):
        self.low,self.high=actors();self.cost=.001;self.updates=0
        self.train_seeds=[19004000,19004001,19004002]
        self.test_seed=19005000;self.metrics=[];self.update_logs=[];self.phase='train'
        ep=Episode(self.train_seeds[0],'train',0,self.low,self.high)
        # Dimension is determined from a disposable clone, without altering episode history.
        clone=cloudpickle.loads(cloudpickle.dumps(ep));dim=len(features(clone.public(self.cost)))
        torch.manual_seed(20261107);self.model=Gate(dim);self.optimizer=torch.optim.Adam(self.model.parameters(),lr=3e-4)
        self.episodes=[ep];self.dim=dim
        self.save_model('initial')
        atomic(ROOT/'config.json',dict(environment_version=VERSION,train_seeds=self.train_seeds,test_seed=self.test_seed,
            architecture=f'MLP {dim}-128-64 / actor2 critic1',actions=['L','QR'],cost=self.cost,
            gamma_physical=1.,lambda_physical=.997,epochs=4,lr=.0003,clip=.2,entropy=.02,
            fixed_horizon=600,formal_window=20,timeout=40,updates_target=3,batch='one full episode per update; feasibility only',
            planner='in-session assistant, explicit reviewed JSON; no automatic fallback',
            evaluation='frozen final categorical policy; one new scene, exploratory, no checkpoint selection',
            source_commit='53ee9a21820b7f58b999d198087d4cba18c60f7a',device='cpu',
            limitations=['legacy frozen lowlevel truth-derived features','small sample','single training initialization',
                         'same assistant implements and plans; context not independently blinded','cycle gate, not per-step']))

    def save_model(self,name):
        torch.save(dict(model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),dim=self.dim,
            updates=self.updates,torch_rng=torch.get_rng_state(),version=VERSION,
            parameter_hash=parameter_hash(self.model)),ROOT/f'gate_{name}.pt')

    def save(self):
        tmp=ROOT/'private/driver.tmp'
        with tmp.open('wb') as f:cloudpickle.dump(self,f)
        tmp.replace(ROOT/'private/driver.pkl')

    def advance(self):
        # Responses are strictly tied to an immutable public hash; no generated fallback.
        for e in self.episodes:
            if e.pending:
                path=ROOT/'inbox'/f"{e.pending['public']['ticket']}.json"
                if path.exists():
                    e.respond(json.loads(path.read_text()),self)
                    path.rename(ROOT/'processed'/path.name)
        for e in sorted(self.episodes,key=lambda e:(e.env.w.t,e.key)):
            if not e.done and not e.pending:e.advance(self)
        for e in self.episodes:
            if not e.done and e.env.w.t==600:
                m=e.finish();self.metrics.append(m);append(ROOT/'private/metrics.jsonl',m)
        if self.phase=='train' and all(e.done for e in self.episodes):
            e=self.episodes[0]
            assert {r['policy_version'] for r in e.rows}=={self.updates}
            log=update(self.model,self.optimizer,e.rows);self.updates+=1
            log['update']=self.updates;self.update_logs.append(log);append(ROOT/'training_updates.jsonl',log)
            self.save_model(f'update_{self.updates:03d}');self.save_model('last')
            if self.updates<len(self.train_seeds):
                self.episodes=[Episode(self.train_seeds[self.updates],'train',self.updates,self.low,self.high)]
            else:
                self.phase='evaluation'
                self.episodes=[Episode(self.test_seed,k,100+i,self.low,self.high) for i,k in enumerate(['R','H','A','B','gate'])]
            for e in self.episodes:e.advance(self)
            for e in self.episodes:
                if e.env.w.t==600 and not e.done:
                    m=e.finish();self.metrics.append(m);append(ROOT/'private/metrics.jsonl',m)
        if self.phase=='evaluation' and all(e.done for e in self.episodes):self.phase='complete'
        pending=[e.pending['public'] for e in self.episodes if e.pending]
        atomic(ROOT/'pending.json',pending)
        status=dict(phase=self.phase,ppo_updates=self.updates,optimizer_steps=4*self.updates,
            completed_episodes=len(self.metrics),completed_physical_steps=600*len(self.metrics),
            responses=sum(1 for _ in (ROOT/'responses.jsonl').open()) if (ROOT/'responses.jsonl').exists() else 0,
            pending=[dict(ticket=p['ticket'],t=p['frame']['t']) for p in pending])
        atomic(ROOT/'status.json',status);self.save()
        return status


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--start',action='store_true');ap.add_argument('--pending',action='store_true')
    args=ap.parse_args();torch.set_num_threads(1)
    if args.pending:
        print((ROOT/'pending.json').read_text());return
    if args.start:
        assert not (ROOT/'private/driver.pkl').exists(),'Existing run: resume without --start'
        for p in ['private','inbox','processed']:(ROOT/p).mkdir(parents=True,exist_ok=True)
        (ROOT/'planner_protocol.txt').write_text(PROTOCOL)
        driver=Driver()
    else:
        with (ROOT/'private/driver.pkl').open('rb') as f:driver=cloudpickle.load(f)
    print(dumps(driver.advance()))


if __name__=='__main__':main()
