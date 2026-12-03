"""Persistent end-to-end on-policy training; the assistant authors every LLM plan."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import cloudpickle
import numpy as np
import torch

from ..mac_gate import run
from ..mac_gate.latency import timing
from ..mac_gate.runtime import actors,execute,local_candidate,rng_state,restore_rng,valid_plan,RUNTIME
from ..mac_gate.model import parameter_hash
from ..command_validator import runner as old_runner,followup as old_followup
from . import execution as ex
from .models import Gate,Validator,gate_features,validator_features,ppo_update,GATE_DIM,VALIDATOR_DIM

REPO=Path(__file__).resolve().parents[3]
ROOT=REPO/'output/joint_control_ppo_20261116'
TRAIN=list(range(19040000,19040016))
VALID=[19041000,19041001]
TEST=[19042000,19030001]  # One new seed, then a user-requested known-failure regression seed.
LOCAL_WINDOW=5
COST=.0001

PROTOCOL=run.PROTOCOL+'''
JOINT CONTROL v3 EXECUTION CONTRACT (supersedes older completion wording):
Completed move/retreat/contain and all expired commands automatically release to
private-map autonomy on the next physical step. Explicit hold persists until its
expiry. Loss of link still cancels a personnel mission immediately. No-fire local
autonomy stays still. Full waypoint lists end at target; a missing final target
is appended if it fits within eight points. These rules apply to every arm.
missions contains delivered order age, remaining polyline length, 20-step net
distance progress, net displacement, stalled flag, last acknowledgement and all
remaining waypoint coordinates. Stale packets do not reveal current positions.
Negative/near-zero progress over 20 steps flags oscillating or stalled movement;
the local executor clears its cached path, but the brain must decide any reroute.
Background control preserves unfinished accepted sensing targets for at most100
steps, necessary charging and observable active escorts; uncommitted UAVs use RL.
The always-request comparator waits with valid old orders. No rule forces the
learned gate to request or the learned validator to accept. Both are trained PPO.
Give each plan full and equal planning effort. Fire suppression is the primary
objective; coverage and exploration remain secondary. Use realistic routes,
account for stale observations and predicted latency, and stage relay relief.
UAV charge pads are resolved by the frozen executor; do not assume a named pad
or a near-pad position implies charging has completed. Check actual energy gain.
Never inspect private outcomes, sampled future latency or true fire maps to plan.
'''


def sha(obj):return hashlib.sha256(run.dumps(obj).encode()).hexdigest()


class Episode(run.Episode):
    def __init__(self,seed,mode,index,low,high,training=False):
        super().__init__(seed,'joint_v3',index,low,high)
        self.mode=mode;self.training=training;ex.install(self.env)
        self.last_adopted=None;self.last_rejected=None;self.last_returned=None
        self.adopted=0;self.rejected=0;self.failed=0;self.last_result=-1
        self.validator_rows=[];self.execution_log=[]
        self.validator_rng=torch.Generator().manual_seed(seed+91377+index)
        self.rng=rng_state()

    def hook(self,env):
        self.fb.hook(env);s=self.fb.eval_steps[-1]
        delta=s['burned']-self.previous_burn;dead=len(env.depleted)-self.previous_depleted
        comp=dict(fire=-delta/100.,fusion=.025*(s['coverage']+s['exploration'])/600,
            depletion=-.5*float(dead),disconnect=-.05*float((env.lost>20).mean())/600)
        self.reward_steps.append(dict(t=env.w.t,reward=sum(comp.values()),**comp))
        self.previous_burn=s['burned'];self.previous_depleted=len(env.depleted)

    def public(self,cost=COST):
        f=super().public(cost);t=self.env.w.t
        f['acceptance_feedback']=dict(adopted_age=None if self.last_adopted is None else t-self.last_adopted,
            rejected_age=None if self.last_rejected is None else t-self.last_rejected,
            returned_age=None if self.last_returned is None else t-self.last_returned,
            adopted=self.adopted,rejected=self.rejected,failed=self.failed,last_result=self.last_result)
        f['missions']=ex.delivered_missions(self.env)
        orders,protected=ex.background_orders(self.env,f,self.has_llm,always_old=self.mode=='always_llm')
        f['wait']=orders
        f['execution_contracts']=[[int(self.env.ages[i]),i in protected,t-self.last_adopted if self.last_adopted is not None else 600] for i in range(4)]
        return f

    def peek(self):
        initial=rng_state()
        try:return cloudpickle.loads(cloudpickle.dumps(self)).public()
        finally:restore_rng(initial)

    def background(self,n,frame=None,phase='local'):
        first=True
        while n and self.env.w.t<600:
            f=frame if first and frame is not None else self.peek()
            orders,protected=ex.background_orders(self.env,f,self.has_llm,always_old=self.mode=='always_llm')
            k=min(LOCAL_WINDOW,n,600-self.env.w.t)
            self.execution_log.append(dict(t=self.env.w.t,duration=k,phase=phase,protected=protected))
            execute(self.env,orders,k,people=[],phase=f'v3_{phase}')
            n-=k;first=False

    def advance(self,driver):
        restore_rng(self.rng)
        while self.env.w.t<600 and self.pending is None:
            frame=self.public();x=gate_features(frame);mask=[True,frame['delay_prediction']['available']]
            with torch.no_grad():
                logits,value=driver.gate(torch.tensor(x)[None],torch.tensor([mask]))
                dist=torch.distributions.Categorical(logits=logits)
                if self.mode=='always_llm':action=int(mask[1])
                else:action=int(torch.multinomial(dist.probs[0],1,generator=self.sample_rng))
            row=dict(t=self.env.w.t,features=x.tolist(),mask=mask,action=action,
                log_prob=float(dist.log_prob(torch.tensor([action]))),value=float(value[0]),
                probability=float(dist.probs[0,1]),policy_hash=parameter_hash(driver.gate),policy_version=driver.updates)
            if not action:
                self.background(min(LOCAL_WINDOW,600-self.env.w.t),frame)
                self.finish_cycle(row,0);continue
            self.requests+=1;self.last_request=self.env.w.t
            context=dict(protocol_version=ex.VERSION,frame=frame)
            pub=dict(ticket=f'{self.key}-{self.cycle:03d}',context_sha256=sha(context),**context)
            self.pending=dict(public=pub,row=row,sample=self.net.sample(frame,frame['delay_prediction']))
            run.append(ROOT/'public_prompts.jsonl',pub)
        self.rng=rng_state()

    def close_validator(self,terminal=False):
        if self.validator_rows and 'reward' not in self.validator_rows[-1]:
            r=self.validator_rows[-1];end=self.env.w.t
            r.update(end=end,duration=end-r['t'],terminal=terminal,
                reward=sum(s['reward'] for s in self.reward_steps[r['t']:end]))

    def respond(self,answer,driver):
        restore_rng(self.rng);p=self.pending;pub=p['public'];frame=pub['frame']
        assert answer['ticket']==pub['ticket'] and answer['context_sha256']==pub['context_sha256']
        plan=answer['plan'];assert plan.get('review','').strip();valid_plan(plan,self.env)
        tm=timing(frame['t'],p['sample']['delay'],p['sample']['failure'])
        self.background(tm['wait'],frame,phase='waiting')
        decision=None;prob=None;arrival=None
        if tm['accepted']:
            self.close_validator();arrival=self.peek()
            x=validator_features(frame,arrival,plan,tm['wait'])
            with torch.no_grad():
                logits,value=driver.validator(torch.tensor(x)[None]);dist=torch.distributions.Categorical(logits=logits)
                prob=float(dist.probs[0,1])
                decision=1 if self.mode=='always_llm' else int(torch.multinomial(dist.probs[0],1,generator=self.validator_rng))
            self.validator_rows.append(dict(t=self.env.w.t,request_t=frame['t'],elapsed=tm['wait'],
                features=x.tolist(),action=decision,prob_accept=prob,
                log_prob=float(dist.log_prob(torch.tensor([decision]))),value=float(value[0]),
                policy_hash=parameter_hash(driver.validator),policy_version=driver.updates,
                request_sha256=pub['context_sha256'],arrival_frame=arrival,plan=plan))
            self.last_returned=self.env.w.t;self.last_result=decision
            if decision:
                self.last_adopted=self.env.w.t;self.adopted+=1;self.has_llm=True
            else:self.last_rejected=self.env.w.t;self.rejected+=1
        else:
            self.failed+=1;self.last_result=2;self.last_returned=self.env.w.t
        if self.env.w.t<600:
            if decision==1:execute(self.env,plan['uavs'],tm['formal_steps'],people=plan.get('people',[]),phase='v3_formal')
            else:self.background(tm['formal_steps'],phase='rejected_or_failed')
        rec=dict(ticket=pub['ticket'],snapshot_t=frame['t'],prediction=frame['delay_prediction'],
            private_sample=p['sample'],**tm,validator_action=decision,prob_accept=prob,
            adopted=decision==1,end=self.env.w.t,response_sha256=sha(answer))
        self.request_log.append(rec);run.append(ROOT/'responses.jsonl',answer)
        self.finish_cycle(p['row'],COST);self.pending=None;self.rng=rng_state()

    def finish(self):
        assert self.env.w.t==600 and len(self.fb.eval_steps)==600
        self.close_validator(terminal=True)
        m=self.env.metrics();m.update(seed=self.seed,mode=self.mode,index=self.index,key=self.key,
            requests=self.requests,adopted=self.adopted,rejected=self.rejected,failed=self.failed,
            initial_burn=self.initial_burn,mean_exploration=float(np.mean([r['exploration'] for r in self.fb.eval_steps])),
            reward=sum(r['reward'] for r in self.rows),environment_version=ex.VERSION)
        m['fusion']=.5*(m['cov_mean']+m['mean_exploration'])
        path=ROOT/'private'/self.key;path.mkdir(exist_ok=True)
        for name,data in [('metrics',m),('transitions',self.rows),('validator_transitions',self.validator_rows),
            ('requests',self.request_log),('eval_steps',self.fb.eval_steps),('reward_steps',self.reward_steps),
            ('personnel_events',self.env.e.personnel_controller.events),('execution_log',self.execution_log)]:
            run.atomic(path/f'{name}.json',data)
        self.done=True;self.env.close();return m


class Driver:
    def __init__(self):
        self.low,self.high=actors();torch.manual_seed(20261116)
        self.gate=Gate(torch.load(old_runner.GATE,map_location='cpu',weights_only=False)['model'])
        self.validator=Validator(torch.load(old_followup.CHECKPOINT,map_location='cpu',weights_only=False)['model'])
        self.gate_opt=torch.optim.Adam([p for p in self.gate.parameters() if p.requires_grad],lr=.0003)
        self.validator_opt=torch.optim.Adam([p for p in self.validator.parameters() if p.requires_grad],lr=.0003)
        self.updates=0;self.phase='train';self.scene=0;self.metrics=[];self.cache={}
        sources={str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
        run.atomic(ROOT/'config.json',dict(train_seeds=TRAIN,validation_seeds=VALID,test_seeds=TEST,
            horizon=600,batch_episodes=2,planned_updates=len(TRAIN)//2,gate_dim=GATE_DIM,validator_dim=VALIDATOR_DIM,
            gate='PPO request/local; no heuristic triggers',validator='PPO whole-plan accept/reject; no rule overrides',
            gate_action_interval=LOCAL_WINDOW,formal_window=20,timeout=40,
            reward='-new_burn/100 + .025*(coverage+exploration)/600 - .5*new_depletion - .05*long_disconnect_fraction/600',
            request_cost=COST,training='joint on-policy full-episode PPO; no imitation labels; no artificial RL-only continuation labels',
            optimizer=dict(type='Adam',lr=.0003,epochs=12,clip=.15,kl_stop=.025,entropy=.015,
                value_coefficient=.5,max_grad_norm=.5,gamma_physical=1,gae_lambda_physical=.997),
            inference='seeded categorical at training and frozen evaluation, without argmax conversion',
            environment_version=ex.VERSION,latency='unchanged synthetic variable distance/queue/server latency',
            comparator='Always request LLM, keep valid old assignments while waiting, accept legal successful returns',
            planner='Same in-session assistant, public immutable requests, full UAV and personnel plans, equal effort',
            source_sha256=sources,runtime_manifest_sha256=hashlib.sha256((RUNTIME/'manifest.json').read_bytes()).hexdigest(),
            exclusions=[],test_selection='Three consecutive new seeds fixed before training; retain every result',
            limitations=['single training initialization','three test scenes','legacy lowlevel privileged inputs unchanged',
                'common initial RNG is not an action-independent event tape','assistant planner not independently blinded',
                '5-step free gate checks, not every physical step; formal 20-step lock shared with comparator']))
        (ROOT/'planner_protocol.txt').write_text(PROTOCOL)
        self.save_checkpoint('initial');self.start_batch()

    def start_batch(self):
        if self.phase=='train':
            self.episodes=[Episode(seed,'learned',2*self.updates+i,self.low,self.high,training=True)
                for i,seed in enumerate(TRAIN[2*self.updates:2*self.updates+2])]
        elif self.phase=='validation':
            self.episodes=[Episode(seed,'learned',1000+i,self.low,self.high) for i,seed in enumerate(VALID)]
        else:
            seed=TEST[self.scene]
            self.episodes=[Episode(seed,mode,2000+10*self.scene+i,self.low,self.high)
                for i,mode in enumerate(['learned','always_llm'])]

    def save_checkpoint(self,name):
        torch.save(dict(gate=self.gate.state_dict(),validator=self.validator.state_dict(),
            gate_optimizer=self.gate_opt.state_dict(),validator_optimizer=self.validator_opt.state_dict(),
            updates=self.updates,gate_hash=parameter_hash(self.gate),validator_hash=parameter_hash(self.validator),
            gate_dim=GATE_DIM,validator_dim=VALIDATOR_DIM,version=ex.VERSION),ROOT/f'{name}.pt')

    def events(self):
        ps=[e.pending['public'] for e in self.episodes if e.pending]
        # Independent training scenes can be displayed together; same test seed
        # exposes only the earliest unresolved request across comparator arms.
        if self.phase=='test' and ps:
            first=min(p['frame']['t'] for p in ps);ps=[p for p in ps if p['frame']['t']==first]
        return ps

    def advance(self,answers):
        visible={p['ticket']:p for p in self.events()}
        for answer in answers:
            pub=visible[answer['ticket']];assert answer['context_sha256']==pub['context_sha256']
            old=self.cache.get(pub['context_sha256']);assert old is None or old==answer['plan']
            e=next(e for e in self.episodes if e.pending and e.pending['public']['ticket']==answer['ticket'])
            e.respond(answer,self);self.cache[pub['context_sha256']]=answer['plan']
        while True:
            for e in self.episodes:
                if not e.done and not e.pending:e.advance(self)
                if not e.done and e.env.w.t==600:
                    m=e.finish();m['phase']=self.phase;self.metrics.append(m);run.append(ROOT/'private/metrics.jsonl',m)
            if all(e.done for e in self.episodes):
                if self.phase=='train':
                    log=dict(update=self.updates+1,seeds=[e.seed for e in self.episodes],
                        gate=ppo_update(self.gate,self.gate_opt,[e.rows for e in self.episodes]),
                        validator=ppo_update(self.validator,self.validator_opt,[e.validator_rows for e in self.episodes]))
                    self.updates+=1;run.append(ROOT/'training_updates.jsonl',log)
                    self.save_checkpoint(f'update_{self.updates:03d}');self.save_checkpoint('last')
                    if self.updates==len(TRAIN)//2:
                        self.phase='validation';self.gate.eval();self.validator.eval()
                        self.save_checkpoint('frozen')
                elif self.phase=='validation':self.phase='test';self.scene=0
                else:
                    self.scene+=1
                    if self.scene==len(TEST):self.phase='complete';break
                self.start_batch();continue
            reused=False
            for pub in self.events():
                if pub['context_sha256'] in self.cache:
                    e=next(e for e in self.episodes if e.pending and e.pending['public']['ticket']==pub['ticket'])
                    e.respond(dict(ticket=pub['ticket'],context_sha256=pub['context_sha256'],plan=self.cache[pub['context_sha256']]),self)
                    reused=True
            if not reused:break
        run.atomic(ROOT/'pending.json',self.events())
        status=dict(phase=self.phase,updates=self.updates,planned_updates=len(TRAIN)//2,
            completed_train=sum(m['phase']=='train' for m in self.metrics),
            completed_validation=sum(m['phase']=='validation' for m in self.metrics),
            completed_test=sum(m['phase']=='test' for m in self.metrics),pending=len(self.events()),
            gate_hash=parameter_hash(self.gate),validator_hash=parameter_hash(self.validator))
        run.atomic(ROOT/'status.json',status)
        path=ROOT/'private/driver.pkl';tmp=path.with_suffix('.tmp');tmp.write_bytes(cloudpickle.dumps(self));tmp.replace(path)
        return status


def show():
    grouped={}
    for pub in json.loads((ROOT/'pending.json').read_text()):
        key=pub['context_sha256']
        if key not in grouped:
            f=copy.deepcopy(pub['frame']);f['R']=sorted(f['R'],key=lambda r:r[4],reverse=True)[:6]
            people={}
            for p in f.pop('P'):
                v=p[1:];people.setdefault(run.dumps(v),dict(ids=[],state=v))['ids'].append(p[0])
            f['P_groups']=list(people.values())
            f['missions']=[m for m in f['missions'] if m['waypoints'] or m['stalled'] or m['outcome'] not in ['none','activated']]
            f.pop('rl');f.pop('gate_history');f.pop('request_cost');f.pop('execution_contracts')
            f['delay_prediction']={k:f['delay_prediction'][k] for k in ['mean','p90','p_failure','available']}
            grouped[key]=dict(tickets=[],frame=f)
        grouped[key]['tickets'].append(pub['ticket'])
    for row in grouped.values():print(run.dumps(row))


def main():
    torch.set_num_threads(1);ap=argparse.ArgumentParser()
    ap.add_argument('--start',action='store_true');ap.add_argument('--show',action='store_true');ap.add_argument('--answers')
    args=ap.parse_args();ROOT.mkdir(exist_ok=True);(ROOT/'private').mkdir(exist_ok=True)
    if args.show:show();return
    if args.start:
        assert not (ROOT/'private/driver.pkl').exists();driver=Driver()
    else:driver=cloudpickle.loads((ROOT/'private/driver.pkl').read_bytes())
    visible={p['ticket']:p for p in driver.events()};answers=[]
    if args.answers:
        for ticket,plan in json.loads(Path(args.answers).read_text()).items():
            answers.append(dict(ticket=ticket,context_sha256=visible[ticket]['context_sha256'],plan=plan))
    print(run.dumps(driver.advance(answers)))


if __name__=='__main__':main()
