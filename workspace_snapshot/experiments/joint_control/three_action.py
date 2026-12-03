"""Real full-episode three-action PPO; assistant-only public-snapshot planner."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import cloudpickle
import numpy as np
import torch

from . import audit, revision, train
from .three_action_model import Gate, ACTIONS, features, update
from ..mac_gate import run
from ..mac_gate.runtime import actors, execute, rng_state, restore_rng, valid_plan, RUNTIME
from ..mac_gate.model import parameter_hash
from ..mac_gate.latency import timing

ROOT=train.REPO/'output/three_action_gate_20261117'
VERSION='three_action_v1_accept_all_fire_coverage'
TRAIN=list(range(19100000,19100008))
EVAL=[19200003,19200004,19030000]
BATCH=2
PROTOCOL=train.PROTOCOL+'''
THREE-ACTION TRAINING v1 (supersedes any learned-verifier wording):
The verifier accepts EVERY legal successful response. Gate choices are L, QH, QR.
The wait field is the ACTUALLY SELECTED waiting control. Both groups have the same
planning rights, information limits, frozen low-level actor and personnel rules.
Coverage remains important even after known fires become contained: preserve or
replace useful relays and do not assume charge-pad proximity implies a base link.
No private training return, true fire state, future sampled delay or other branch's
future observation may be used to write this plan. Use only this public snapshot.
'''


def stream_state(env):
    return audit.canonical(dict(global_rng=rng_state(),wrapper_rng=env.w._rng.getstate(),
        wrapper_numpy=env.w._nprng.get_state(),goal_rng=env.rt.goals.rng.getstate()))


class Episode(train.Episode):
    # Historical v1 cadence. The versioned 20-step protocol overrides these hooks.
    local_window=train.LOCAL_WINDOW

    def can_hold(self):
        return self.has_llm

    def wait_orders(self,frame,hold):
        return train.ex.background_orders(self.env,frame,self.has_llm,always_old=hold)

    def __init__(self,seed,mode,index,low,high):
        super().__init__(seed,mode,index,low,high,training=mode=='policy_train')
        self.key=f'{seed}-{mode}-{index}';self.wait_action='QR';self.rng_checks=0
        self.environment_initial_sha256=hashlib.sha256(json.dumps(audit.canonical(dict(
            grid=self.env.e.grid,wind=self.env.e.wind_direction,
            people=[(p.x,p.y,p.map_info) for p in self.env.e.rescuers],
            uavs=[(u.x,u.y,u.e,u.map_info) for u in self.env.e.uavs])),sort_keys=True).encode()).hexdigest()

    def hook(self,env):
        self.fb.hook(env);s=self.fb.eval_steps[-1]
        delta=s['burned']-self.previous_burn;dead=len(env.depleted)-self.previous_depleted
        comp=dict(fire=-delta/100.,coverage=-.5*(1-s['coverage'])/600,
            exploration=.025*s['exploration']/600,depletion=-.5*float(dead),
            disconnect=-.1*float((env.lost>20).mean())/600)
        self.reward_steps.append(dict(t=env.w.t,reward=sum(comp.values()),**comp))
        self.previous_burn=s['burned'];self.previous_depleted=len(env.depleted)

    def public(self,cost=train.COST):
        f=super().public(cost)
        qh,protected=self.wait_orders(f,True)
        qr,_=self.wait_orders(f,False)
        f['wait_candidates']=dict(QH=qh,QR=qr);f['wait']=qh
        f['execution_contracts']=[[int(self.env.ages[i]),i in protected,
            self.env.w.t-self.last_adopted if self.last_adopted is not None else 600] for i in range(4)]
        return f

    def execute(self,orders,n,people=None,phase='',hold=False):
        before=stream_state(self.env)
        execute(self.env,orders,n,people=people or [],phase=phase,hold=hold)
        # Current fire physics and argmax executor are deterministic after init.
        # Fail loudly if a future change consumes an unseparated dynamic RNG.
        assert before==stream_state(self.env),'Unexpected dynamic RNG consumption'
        self.rng_checks+=1

    def background(self,n,frame=None,phase='local'):
        first=True
        while n and self.env.w.t<600:
            f=frame if first and frame is not None else self.peek()
            hold=phase=='waiting' and self.wait_action=='QH'
            orders,protected=train.ex.background_orders(self.env,f,self.has_llm,always_old=hold)
            k=min(train.LOCAL_WINDOW,n,600-self.env.w.t)
            self.execution_log.append(dict(t=self.env.w.t,duration=k,phase=phase,
                controller='QH' if hold else 'QR',protected=protected,orders=copy.deepcopy(orders)))
            self.execute(orders,k,phase=f'three_{phase}');n-=k;first=False

    def finish_cycle(self,row,fee):
        super().finish_cycle(row,fee);self.last_choice=ACTIONS[row['action']]

    def advance(self,driver):
        restore_rng(self.rng)
        while self.env.w.t<600 and self.pending is None:
            f=self.public();x=features(f);available=f['delay_prediction']['available']
            mask=[True,available and self.can_hold(),available]
            with torch.no_grad():
                logits,value=driver.gate(torch.tensor(x)[None],torch.tensor([mask]))
                dist=torch.distributions.Categorical(logits=logits)
                if self.mode.startswith('reference'):a=1 if mask[1] else 2 if mask[2] else 0
                else:a=int(torch.multinomial(dist.probs[0],1,generator=self.sample_rng))
            row=dict(t=self.env.w.t,features=x.tolist(),mask=mask,action=a,
                log_prob=float(dist.log_prob(torch.tensor([a]))),value=float(value[0]),
                probabilities=dist.probs[0].tolist(),policy_hash=parameter_hash(driver.gate.policy),policy_version=driver.updates)
            if a==0:
                self.background(min(self.local_window,600-self.env.w.t),f);self.finish_cycle(row,0);continue
            self.requests+=1;self.last_request=self.env.w.t;self.wait_action=ACTIONS[a]
            f=copy.deepcopy(f);f['wait']=copy.deepcopy(f['wait_candidates'][self.wait_action])
            _,protected=self.wait_orders(f,a==1)
            f['execution_contracts']=[[int(self.env.ages[i]),i in protected,
                self.env.w.t-self.last_adopted if self.last_adopted is not None else 600] for i in range(4)]
            context=dict(protocol_version=VERSION,frame=f)
            pub=dict(ticket=f'{self.key}-{self.cycle:03d}',context_sha256=train.sha(context),**context)
            self.pending=dict(public=pub,row=row,sample=self.net.sample(f,f['delay_prediction']))
            run.append(ROOT/'public_prompts.jsonl',pub)
        self.rng=rng_state()

    def respond(self,answer,driver):
        restore_rng(self.rng);p=self.pending;pub=p['public'];f=pub['frame']
        assert answer['ticket']==pub['ticket'] and answer['context_sha256']==pub['context_sha256']
        plan=answer['plan'];assert plan.get('review','').strip();valid_plan(plan,self.env)
        tm=timing(f['t'],p['sample']['delay'],p['sample']['failure'])
        self.background(tm['wait'],f,phase='waiting')
        if tm['accepted']:
            self.close_validator();arrival=self.peek()
            self.validator_rows.append(dict(t=self.env.w.t,request_t=f['t'],elapsed=tm['wait'],action=1,
                arrival_frame=arrival,plan=plan,request_sha256=pub['context_sha256']))
            self.last_returned=self.env.w.t;self.last_adopted=self.env.w.t;self.last_result=1
            self.adopted+=1;self.has_llm=True
        else:
            self.failed+=1;self.last_result=2;self.last_returned=self.env.w.t
        if self.env.w.t<600:
            if tm['accepted']:self.execute(plan['uavs'],tm['formal_steps'],plan.get('people',[]),'three_formal')
            else:self.background(tm['formal_steps'],phase='failed')
        self.request_log.append(dict(ticket=pub['ticket'],snapshot_t=f['t'],choice=self.wait_action,
            prediction=f['delay_prediction'],private_sample=p['sample'],**tm,adopted=tm['accepted'],
            end=self.env.w.t,response_sha256=train.sha(answer)))
        run.append(ROOT/'responses.jsonl',answer)
        self.finish_cycle(p['row'],train.COST);self.pending=None;self.rng=rng_state()

    def finish(self):
        m=super().finish();m.update(environment_version=VERSION,rng_checks=self.rng_checks,
            initial_state_sha256=self.environment_initial_sha256,
            action_counts=np.bincount([r['action'] for r in self.rows],minlength=3).tolist(),
            policy_hash=self.rows[0]['policy_hash'])
        run.atomic(ROOT/'private'/self.key/'metrics.json',m);return m


class Driver:
    def __init__(self):
        self.low,self.high=actors();torch.manual_seed(202611171)
        ck=torch.load(revision.ROOT/'frozen.pt',map_location='cpu',weights_only=False)
        old=revision.Decoupled('gate');old.load_state_dict(ck['gate'])
        self.gate=Gate(old.policy.state_dict())
        self.optimizer=torch.optim.Adam([p for p in self.gate.policy.parameters() if p.requires_grad],lr=.001)
        self.updates=0;self.phase='training';self.scene=0;self.finished=[];self.metrics=[];self.cache={}
        config=dict(version=VERSION,training_seeds=TRAIN,evaluation_seeds=EVAL,
            horizon=600,batch_policy_episodes=BATCH,target_ppo_updates=len(TRAIN)//BATCH,
            actions=ACTIONS,acceptance='All legal successful returns',
            reward='-new_fire/100 -.5*(1-coverage)/600 +.025*exploration/600 -.5*new_depletion -.1*long_disconnect_fraction/600 - .0001/request',
            selection='Freeze last checkpoint before evaluation; no tuning on these outcomes',
            coverage_guardrail='Report mean coverage loss versus reference; target no worse than 5 percentage points',
            method='PPO using full policy return minus time-matched paired-reference return as action-independent baseline',
            not_counterfactual='Reference starts at same initial scene, not the policy current state; no exact Q(s,a) claim',
            actor='Frozen old state and mission encoders; train risk encoder and 3-action head; independent critic',
            deployment='Seeded categorical, same as training; no forced periodic requests or verifier rejection',
            rng='Scene RNG initialized by scene seed; deterministic physics/executor guarded on every execute; latency keyed by scene/time/gateway; separate policy torch.Generator',
            planning='Same assistant, same protocol and effort; public immutable request frames only',
            source_gate_sha256=ck['gate_hash'],runtime_manifest_sha256=hashlib.sha256((RUNTIME/'manifest.json').read_bytes()).hexdigest(),
            source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('three_action*.py')})
        run.atomic(ROOT/'preregister.json',config);(ROOT/'planner_protocol.txt').write_text(PROTOCOL)
        self.save_checkpoint('initial');self.start_batch()

    def save_checkpoint(self,name):
        torch.save(dict(model=self.gate.state_dict(),optimizer=self.optimizer.state_dict(),updates=self.updates,
            policy_hash=parameter_hash(self.gate.policy),model_hash=parameter_hash(self.gate),version=VERSION),ROOT/f'{name}.pt')

    def start_batch(self):
        if self.phase=='training':
            seeds=TRAIN[self.updates*BATCH:(self.updates+1)*BATCH]
            self.episodes=[Episode(s,mode,100+TRAIN.index(s),self.low,self.high) for s in seeds for mode in ['policy_train','reference_train']]
        else:
            seed=EVAL[self.scene]
            self.episodes=[Episode(seed,m,900+self.scene,self.low,self.high) for m in ['policy_eval','reference_eval']]
        for s in set(e.seed for e in self.episodes):
            assert len({e.environment_initial_sha256 for e in self.episodes if e.seed==s})==1

    def events(self):
        ps=[e.pending['public'] for e in self.episodes if e.pending]
        if not ps:return []
        t=min(p['frame']['t'] for p in ps)
        return [p for p in ps if p['frame']['t']==t]

    def respond(self,e,a):
        h=a['context_sha256'];assert h not in self.cache or self.cache[h]==a['plan']
        e.respond(a,self);self.cache[h]=a['plan']

    def advance(self,answers):
        visible={p['ticket']:p for p in self.events()}
        for a in answers:
            assert visible[a['ticket']]['context_sha256']==a['context_sha256']
            e=next(e for e in self.episodes if e.pending and e.pending['public']['ticket']==a['ticket']);self.respond(e,a)
        while self.phase!='complete':
            for e in self.episodes:
                if not e.done and not e.pending:e.advance(self)
                if not e.done and e.env.w.t==600:
                    m=e.finish();m['phase']=self.phase;self.metrics.append(m);run.append(ROOT/'private/metrics.jsonl',m)
            if all(e.done for e in self.episodes):
                self.finished.extend(self.episodes)
                if self.phase=='training':
                    pairs=[(self.episodes[i],self.episodes[i+1]) for i in range(0,len(self.episodes),2)]
                    log=update(self.gate,self.optimizer,pairs,self.updates);self.updates+=1
                    run.append(ROOT/'training_updates.jsonl',log);self.save_checkpoint(f'update_{self.updates:03d}');self.save_checkpoint('last')
                    if self.updates==len(TRAIN)//BATCH:
                        self.save_checkpoint('frozen');self.phase='evaluation';self.scene=0
                else:
                    self.scene+=1
                    if self.scene==len(EVAL):self.phase='complete';break
                self.start_batch();continue
            reused=False
            for pub in self.events():
                h=pub['context_sha256']
                if h in self.cache:
                    e=next(e for e in self.episodes if e.pending and e.pending['public']['ticket']==pub['ticket'])
                    self.respond(e,dict(ticket=pub['ticket'],context_sha256=h,plan=self.cache[h]));reused=True
            if not reused:break
        run.atomic(ROOT/'pending.json',self.events())
        logpath=ROOT/'training_updates.jsonl'
        logs=list(map(json.loads,logpath.read_text().splitlines())) if logpath.exists() else []
        status=dict(phase=self.phase,ppo_updates=self.updates,optimizer_steps=sum(x['optimizer_steps'] for x in logs),
            completed_policy_training=sum(m['mode']=='policy_train' for m in self.metrics),
            completed_reference_training=sum(m['mode']=='reference_train' for m in self.metrics),
            completed_evaluation=sum(m['phase']=='evaluation' for m in self.metrics),
            completed_steps=600*len(self.metrics),pending=len(self.events()),new_training=True)
        run.atomic(ROOT/'status.json',status)
        p=ROOT/'private/driver.pkl';tmp=p.with_suffix('.tmp');tmp.write_bytes(cloudpickle.dumps(self));tmp.replace(p)
        return status


def main():
    torch.set_num_threads(1);train.ROOT=ROOT
    ap=argparse.ArgumentParser();ap.add_argument('--start',action='store_true');ap.add_argument('--answers');a=ap.parse_args()
    (ROOT/'private').mkdir(parents=True,exist_ok=True)
    if a.start:
        assert not (ROOT/'private/driver.pkl').exists();d=Driver()
    else:d=cloudpickle.loads((ROOT/'private/driver.pkl').read_bytes())
    visible={p['ticket']:p for p in d.events()};answers=[]
    if a.answers:
        for ticket,plan in json.loads(Path(a.answers).read_text()).items():
            answers.append(dict(ticket=ticket,context_sha256=visible[ticket]['context_sha256'],plan=plan))
    print(run.dumps(d.advance(answers)))


if __name__=='__main__':main()
