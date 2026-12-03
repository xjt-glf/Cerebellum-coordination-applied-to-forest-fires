"""File-backed interactive pilot. Only explicit inbox answers drive Codex arms."""
import argparse
import copy
import gzip
import hashlib
import json
import time
from pathlib import Path
import cloudpickle
import numpy as np
import torch
from .core import (ARMS,SEEDS,PROTOCOL,VERSION,CausalEnv,Feedback,dump,seed_all,
    rng_state,restore_rng,frozen_actor,load,local_candidate,auto_orders,execute,
    old_wait_plan,valid_plan,cycle_times,schedule)

def atomic_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(dump(obj));tmp.replace(path)

class Run:
    def __init__(self,root,seed,arm,key,low,high):
        self.root,self.seed,self.arm,self.key=Path(root),seed,arm,key
        seed_all(seed)
        self.env=CausalEnv(seed,4,low,trajectory=str(self.root/'private'/f'trace_{key}.jsonl.gz'))
        self.high=high;self.fb=Feedback()
        self.fb.last_energy=np.array([u.e for u in self.env.e.uavs],float)
        self.env._audit_hook=self.fb.hook
        self.seq=schedule(arm,seed);self.index=0;self.requests=0;self.has_llm=False
        self.last_request=None;self.last_choice=None;self.pending=None;self.cycles=[]
        self.rng=rng_state();self.initial_hash=hashlib.sha256(
            self.env.e.grid.tobytes()+np.asarray([(u.x,u.y) for u in self.env.e.uavs]).tobytes()).hexdigest()

    def save(self):
        self.rng=rng_state();trace=self.env.trace
        self.env.trace=None
        try:
            p=self.root/'private'/f'checkpoint_{self.key}.pkl';tmp=p.with_suffix('.tmp')
            with tmp.open('wb') as f:cloudpickle.dump(self,f)
            tmp.replace(p)
        finally:self.env.trace=trace

    def advance(self):
        restore_rng(self.rng)
        while self.env.w.t<600 and self.pending is None:
            t=self.env.w.t;rl=local_candidate(self.env,self.high,'H' if self.arm=='H' else 'R')
            choice='G' if self.arm=='E' else self.seq[self.index]
            if choice=='L':
                execute(self.env,rl,20,auto_orders(self.env),'local')
                self.cycles.append(dict(t=t,end=self.env.w.t,choice='L',waiting_steps=0,
                    formal_start=t,formal_steps=self.env.w.t-t,source='H3' if self.arm=='H' else 'RL'))
                self.index+=1;self.last_choice='L';self.save();continue
            wait,fallback=(old_wait_plan(self.env,rl,self.has_llm) if self.arm=='A' else (copy.deepcopy(rl),[]))
            frame=self.fb.frame(self.env,rl,wait)
            frame['gate_history']=[self.last_choice,None if self.last_request is None else t-self.last_request,self.requests]
            role='gate' if self.arm=='E' else 'request'
            ticket=f'{self.key}-{self.index:03d}'
            public=dict(ticket=ticket,role=role,frame=frame)
            self.pending=dict(public=public,rl=rl,wait=wait,fallback=fallback,published_wall=time.time())
            with (self.root/'public_prompts.jsonl').open('a') as f:
                f.write(dump(dict(**public,sha256=hashlib.sha256(dump(public).encode()).hexdigest()))+'\n')
            self.save()

    def respond(self,response):
        restore_rng(self.rng)
        p=self.pending;env=self.env;t=env.w.t
        gate=response.get('gate') if self.arm=='E' else 'QR'
        if gate not in ['L','QR']:raise ValueError('Gate must choose L or QR')
        if self.arm=='E' and not response.get('reason'):raise ValueError('Gate reason required')
        rec=dict(ticket=p['public']['ticket'],t=t,choice=gate,response=response,
                 response_wall_seconds=time.time()-p['published_wall'])
        if gate=='L':
            execute(env,p['rl'],20,auto_orders(env),'local')
            rec.update(formal_start=t,end=env.w.t,waiting_steps=0,formal_steps=env.w.t-t,source='RL')
        else:
            self.requests+=1;self.last_request=t
            plan=response.get('plan');accepted=True;error=None
            try:valid_plan(plan,env)
            except (ValueError,TypeError,KeyError,AttributeError) as e:accepted=False;error=str(e)
            times=cycle_times(t,'Q',accepted=accepted)
            had_llm=self.has_llm
            waiting_people=auto_orders(env) if self.arm!='A' or not had_llm else []
            execute(env,p['wait'],times['wait'],waiting_people,'waiting')
            arrival=env.w.t
            if arrival<600:
                if accepted:execute(env,plan['uavs'],20,plan.get('people',[]),'llm_formal');self.has_llm=True
                else:execute(env,local_candidate(env,self.high),20,auto_orders(env),'invalid_return_fallback')
            rec.update(requested_t=t,returned_t=arrival,formal_start=arrival,end=env.w.t,
                waiting_steps=arrival-t,formal_steps=env.w.t-arrival,accepted=accepted and arrival<600,
                result_available=arrival==t+10,terminal_interrupted=arrival>=600,
                failure=error,source='LLM' if accepted else 'RL',
                waiting_source='old_with_local_fallback' if self.arm=='A' and had_llm else 'RL',
                old_invalid_fallback_uavs=p['fallback'],plan_age=arrival-t)
        self.cycles.append(rec);self.last_choice=gate;self.index+=1
        with (self.root/'decisions.jsonl').open('a') as f:f.write(dump(dict(key=self.key,**rec))+'\n')
        self.pending=None;self.save()

    def finish(self):
        restore_rng(self.rng)
        m=self.env.metrics()
        m.update(key=self.key,arm=self.arm,environment_version=VERSION,requests=self.requests,
                 accepted=sum(c.get('accepted',False) for c in self.cycles),
                 failures=sum(c.get('accepted') is False for c in self.cycles),
                 local_cycles=sum(c['choice']=='L' for c in self.cycles),
                 waiting_steps=sum(c['waiting_steps'] for c in self.cycles),
                 explored_time_mean=float(np.mean([s['exploration'] for s in self.fb.eval_steps])))
        m['fusion']=.5*(m['cov_mean']+m['explored_time_mean'])
        assert m['t']==600 and len(self.fb.eval_steps)==600
        if self.arm in ['A','B']:assert self.requests==20
        if self.arm in ['C','D']:assert self.requests==12 and m['local_cycles']==12
        if self.arm in ['R','H']:assert self.requests==0 and m['local_cycles']==30
        with (self.root/'metrics.jsonl').open('a') as f:f.write(dump(m)+'\n')
        atomic_json(self.root/f'cycles_{self.key}.json',self.cycles)
        atomic_json(self.root/f'personnel_{self.key}.json',self.env.e.personnel_controller.events)
        with (self.root/f'eval_{self.key}.jsonl').open('w') as f:
            for s in self.fb.eval_steps:f.write(dump(s)+'\n')
        self.env.close()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--resume',action='store_true');args=ap.parse_args();root=args.out.resolve()
    torch.set_num_threads(1)
    if args.resume:
        runs=[]
        for p in sorted((root/'private').glob('checkpoint_*.pkl')):
            with p.open('rb') as f:r=cloudpickle.load(f)
            r.env.trace=gzip.open(root/'private'/f'trace_{r.key}.jsonl.gz','at');runs.append(r)
    else:
        root.mkdir(parents=True,exist_ok=False);(root/'private').mkdir();(root/'inbox').mkdir();(root/'processed').mkdir()
        (root/'planner_protocol.txt').write_text(PROTOCOL)
        low=frozen_actor();high=load('research_outputs/allocator_actor_obs_v3.pt')
        runs=[]
        for seed in SEEDS:
            for arm in ARMS:
                key=hashlib.sha256(f'pilot-final:{seed}:{arm}'.encode()).hexdigest()[:6]
                r=Run(root,seed,arm,key,low,high);r.save();runs.append(r)
        assert all(len({r.initial_hash for r in runs if r.seed==seed})==1 for seed in SEEDS)
        atomic_json(root/'private'/'run_manifest.json',[dict(key=r.key,seed=r.seed,arm=r.arm,
            initial_hash=r.initial_hash,schedule=r.seq) for r in runs])
    last_public=None
    while any(r.env.w.t<600 for r in runs):
        changed=False
        for r in sorted(runs,key=lambda r:(r.env.w.t,r.key)):
            if r.env.w.t>=600:continue
            if r.pending:
                ticket=r.pending['public']['ticket'];path=root/'inbox'/f'{ticket}.json'
                if path.exists():
                    response=json.loads(path.read_text());r.respond(response)
                    path.rename(root/'processed'/path.name);changed=True
            if r.pending is None:r.advance();changed=True
        public=sorted([r.pending['public'] for r in runs if r.pending],key=lambda x:(x['frame']['t'],x['ticket']))
        if dump(public)!=last_public:
            atomic_json(root/'pending.json',public);last_public=dump(public)
            status=dict(completed=sum(r.env.w.t==600 for r in runs),total=len(runs),
                        pending=[dict(ticket=x['ticket'],t=x['frame']['t'],role=x['role']) for x in public])
            atomic_json(root/'status.json',status);print(dump(status),flush=True)
        if not changed:time.sleep(.25)
    for r in runs:r.finish()
    atomic_json(root/'status.json',dict(completed=len(runs),total=len(runs),pending=[]))
    print('COMPLETE: 21 episodes; final evaluation is now available.',flush=True)

if __name__=='__main__':main()
