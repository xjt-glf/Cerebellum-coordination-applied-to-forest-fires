"""Development candidate: frozen PPO + explicit public-feedback supervision.

This is NOT a newly trained PPO checkpoint. The environment, latency generator,
low-level actor and whole-plan verifier remain unchanged. Historical experiments
are read-only. Two known failure seeds are development checks, not held-out tests.
"""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path
from unittest.mock import patch

import cloudpickle
import torch

from . import baseline_suite as suite, followup as f, runner as base
from ..mac_gate import run
from ..mac_gate.model import features_relational, parameter_hash
from ..mac_gate.latency import timing
from ..mac_gate.runtime import actors, execute, local_candidate, restore_rng, rng_state, valid_plan, VERSION

ROOT=suite.ROOT.parent/'gate_closed_loop_v2b_dev_20261116'
SEEDS=[19030001,19030008]


def supervision(frame, probability, last_adopted, previous_people):
    """Choose using current public telemetry and the *predicted* delay only."""
    p=frame['delay_prediction'];t=frame['t']
    if not p['available']:
        return False,'no_uplink'
    # Avoid spending the last few ticks on a response unlikely to arrive.
    if t+p['p90']>=600:
        return False,'insufficient_horizon'
    if probability>=.5:
        return True,'ppo_request'
    age=frame['gate_history'][1]
    age=600 if age is None else age
    affordable=p['mean']<=20 and p['p_timeout']<.1
    if t==0 and affordable:
        return True,'initial_joint_deployment'
    if age<40:
        return False,'request_cooldown'
    if frame['F'] and last_adopted is None and affordable:
        return True,'known_fire_without_accepted_joint_plan'
    if affordable and (frame['events'][0]>=5 or frame['events'][1]>0):
        return True,'new_observed_fire'
    needs_repair=[]
    for person in frame['P']:
        pid,_,_,connected,aoi,task,state,*_=person
        if connected and aoi<=1 and state in ['blocked','expired','completed','waiting_information'] and task!='hold':
            needs_repair.append(pid)
        old=previous_people.get(pid)
        if old and old[0] in ['move','contain','retreat'] and task=='auto':
            needs_repair.append(pid)
    if affordable and needs_repair:
        return True,'personnel_mission_feedback'
    if affordable and frame['F'] and last_adopted is not None and t-last_adopted>=80:
        return True,'joint_plan_age_with_known_fire'
    return False,'ppo_local'


def local_execution(frame, has_llm):
    """Keep critical charge/escort work and release completed transit missions.

    Only the public frame is consulted. Loss-of-link fallback remains untouched.
    Explicit hold/contain missions are never automatically released.
    """
    orders=copy.deepcopy(frame['rl']);kept=[]
    active={p[0] for p in frame['P'] if p[5] in ['move','contain','retreat']
        and p[6] in ['active','working'] and p[4]<=40 and (p[8] or 0)>0}
    release=[p[0] for p in frame['P'] if p[3] and p[4]<=1
        and p[5] in ['move','retreat'] and p[6] in ['completed','expired']]
    for u in frame['U']:
        i=u[0];task,target,pid=u[4]
        if u[3]<=0:
            continue
        if task==2 and u[3]<570:
            # The frozen runtime stores charge orders with target=None and
            # resolves the pad internally. Retain that legal representation.
            orders[i]=dict(task='charge')
            if target is not None:orders[i]['target']=copy.deepcopy(target)
            kept.append(i)
        elif has_llm and task==1 and (pid in active or active.intersection(u[10])):
            # Do not retain an escort indefinitely when its own return reserve is low.
            if u[6]>60:
                orders[i]=dict(task='relay')
                if pid is not None:orders[i]['rescuer_id']=pid
                if target is not None:orders[i]['target']=copy.deepcopy(target)
                kept.append(i)
    people=[dict(person_ids=release,task='auto')] if release else []
    return orders,people,kept


class Episode(f.Episode):
    def __init__(self,*args):
        super().__init__(*args)
        self.last_adopted=None;self.previous_people={};self.execution_log=[]

    def public(self,cost):
        frame=super().public(cost)
        frame['wait']=local_execution(frame,self.has_llm)[0]
        return frame

    def advance(self,driver):
        restore_rng(self.rng)
        while self.env.w.t<600 and self.pending is None:
            frame=self.public(driver.cost);x=features_relational(frame)
            mask=[True,frame['delay_prediction']['available']]
            with torch.no_grad():
                logits,value=driver.model(torch.tensor(x)[None],torch.tensor([mask]))
                dist=torch.distributions.Categorical(logits=logits)
                prob=float(dist.probs[0,1])
            action,reason=supervision(frame,prob,self.last_adopted,self.previous_people)
            self.previous_people={p[0]:(p[5],p[6]) for p in frame['P']}
            row=dict(t=self.env.w.t,features=x.tolist(),mask=mask,action=int(action),
                log_prob=float(dist.log_prob(torch.tensor([int(action)]))),value=float(value[0]),
                policy_version=driver.updates,policy_hash=parameter_hash(driver.model),
                ppo_probability=prob,supervision_reason=reason,last_adopted=self.last_adopted,
                behavior='frozen_ppo_plus_public_feedback_guards_not_on_policy_training')
            if not action:
                orders,people,kept=local_execution(frame,self.has_llm)
                self.execution_log.append(dict(t=self.env.w.t,phase='local',kept=kept,released=people))
                execute(self.env,orders,min(20,600-self.env.w.t),people=people,phase='v2_local')
                self.finish_cycle(row,0);continue
            self.requests+=1;self.last_request=self.env.w.t
            ticket=f'{self.key}-{self.cycle:03d}'
            context=dict(protocol_version='mac-planner-v1',frame=frame)
            public=dict(ticket=ticket,context_sha256=f.sha(context),**context)
            self.pending=dict(public=public,row=row,sample=self.net.sample(frame,frame['delay_prediction']),created=time.monotonic())
            run.append(ROOT/'public_prompts.jsonl',public)
        self.rng=rng_state()

    def respond(self,response,driver):
        restore_rng(self.rng);p=self.pending;pub=p['public'];frame=pub['frame']
        assert response['ticket']==pub['ticket'] and response['context_sha256']==pub['context_sha256']
        valid_plan(response['plan'],self.env)
        tm=timing(frame['t'],p['sample']['delay'],p['sample']['failure'])
        left=tm['wait'];current=frame
        while left:
            orders,people,kept=local_execution(current,self.has_llm)
            self.execution_log.append(dict(t=self.env.w.t,phase='waiting',kept=kept,released=people))
            n=min(20,left);execute(self.env,orders,n,people=people,phase='v2_wait');left-=n
            if left:current=self.peek(driver.cost)
        run.append(ROOT/'responses.jsonl',response)
        self.arrival=dict(response=response,timing=tm)
        if tm['accepted']:
            self.close_validator();self.arrival['current']=self.peek(driver.cost)
        f.Episode.finalize(self,'automatic' if tm['accepted'] else None,driver)
        if self.request_log[-1]['adopted']:
            self.last_adopted=frame['t']+tm['wait']

    def finish(self):
        m=super().finish()
        run.atomic(ROOT/'private'/self.key/'execution_log.json',self.execution_log)
        return m


class Driver(f.Driver):
    def __init__(self):
        self.low,self.high=actors();self.model,self.validator=suite.models()
        self.cost=.001;self.updates=8;self.seed_index=0;self.metrics=[];self.phase='evaluation'
        self.cache={p['context_sha256']:p['plan'] for p in suite.jsonl(suite.ROOT/'responses.jsonl')}
        prior=suite.ROOT.parent/'gate_closed_loop_v2_dev_20261116'/'responses.jsonl'
        if prior.exists():
            for p in suite.jsonl(prior):
                assert self.cache.setdefault(p['context_sha256'],p['plan'])==p['plan']
        # Exact context only: never reuse another time/scene's nearest plan.
        run.atomic(ROOT/'config.json',dict(seeds=SEEDS,horizon=600,training=False,
            role='Post-hoc development checks on two diagnosed late-request failures; NOT held-out evaluation',
            method='Frozen PPO + public feedback request guards + critical mission continuity',
            gate_hash=f.EXPECTED_GATE,validator_hash=f.EXPECTED_VALIDATOR,
            environment_version=VERSION,latency='unchanged; actual sample hidden until arrival',
            baseline_source=str(suite.ROOT),seed_selection='19030001 and 19030008 chosen before candidate rollout; retain both',
            changes=['initial low-delay joint deployment','fresh fire and mission feedback requests',
                '80-tick joint-plan age guard with known fire and predicted mean<=20',
                'preserve ongoing charge and covered mission escorts',
                'public completed/expired transit auto-release'],
            thresholds=dict(mean_delay_max=20,min_request_gap_guard=40,plan_age=80),
            exclusions=[],source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
        (ROOT/'planner_protocol.txt').write_text(run.PROTOCOL+ '\nExecution clarification: completed/expired move commands remain in the executor; '
            'this candidate releases such transit commands on the next public control boundary. Explicit hold/contain remain assigned. '
            'An uncovered person immediately loses the old mission and uses private-map autonomy. '
            'Provide realistic escort continuity, separate fire teams and explicit release/reassignment. '
            'No hidden or future fire information may be used.\n')
        self.start_scene()

    def start_scene(self):
        self.episodes=[Episode(SEEDS[self.seed_index],'closed_loop_v2',5000+self.seed_index,self.low,self.high)]

    def advance(self,answers):
        status=super().advance(answers);status['total']=len(SEEDS)
        run.atomic(ROOT/'status.json',status);return status


def show():
    for x in json.loads((ROOT/'pending.json').read_text()):
        p=x['public'];frame=copy.deepcopy(p['frame'])
        frame['R']=sorted(frame['R'],key=lambda r:r[4],reverse=True)[:6]
        frame.pop('rl');frame.pop('gate_history');frame.pop('request_cost')
        frame['delay_prediction']={k:frame['delay_prediction'][k] for k in ['mean','p90','p_failure','available']}
        print(run.dumps(dict(ticket=p['ticket'],frame=frame)))


def main():
    torch.set_num_threads(1)
    ap=argparse.ArgumentParser();ap.add_argument('--start',action='store_true');ap.add_argument('--show',action='store_true')
    ap.add_argument('--answers');args=ap.parse_args()
    ROOT.mkdir(exist_ok=True);(ROOT/'private').mkdir(exist_ok=True)
    if args.show:show();return
    with patch.object(run,'ROOT',ROOT),patch.object(base,'ROOT',ROOT),patch.object(f,'ROOT',ROOT),patch.object(f,'SEEDS',SEEDS):
        if args.start:
            assert not (ROOT/'private/driver.pkl').exists()
            driver=Driver()
        else:driver=cloudpickle.loads((ROOT/'private/driver.pkl').read_bytes())
        visible={p['public']['ticket']:p['public'] for p in f.visible_events(driver.events())}
        answers=[]
        if args.answers:
            for ticket,plan in json.loads(Path(args.answers).read_text()).items():
                answers.append(dict(ticket=ticket,context_sha256=visible[ticket]['context_sha256'],plan=plan))
        print(run.dumps(driver.advance(answers)))


if __name__=='__main__':main()
