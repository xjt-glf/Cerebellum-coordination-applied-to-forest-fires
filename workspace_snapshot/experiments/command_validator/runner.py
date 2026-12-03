"""Persistent manual-planner inbox, frozen PPO gate, trainable arrival verifier."""
import argparse,copy,hashlib,json,time
from pathlib import Path
from unittest.mock import patch
import cloudpickle
import numpy as np
import torch
from ..mac_gate import run
from ..mac_gate.runtime import actors,execute,local_candidate,rng_state,restore_rng,valid_plan,VERSION
from ..mac_gate.model import Gate,parameter_hash
from ..mac_gate.latency import timing
from .model import Validator,encode,update

REPO=Path(__file__).resolve().parents[3]
ROOT=REPO/'output/command_validator_20261110'
GATE=REPO/'output/mac_gate_ppo_anchored_20261107/gate_frozen_evaluation.pt'
TRAIN=list(range(19020000,19020016));VALID=[19021000,19021001];TEST=[19022000,19022001,19022002]
BRANCH_HORIZON=80

class Episode(run.Episode):
    def __init__(self,seed,mode,index,low,high):
        super().__init__(seed,'ppo_eval',index,low,high)
        self.mode=mode;self.validator_rows=[];self.validator_rng=torch.Generator().manual_seed(seed+93001)
    def hook(self,env):
        self.fb.hook(env);s=self.fb.eval_steps[-1]
        delta=s['burned']-self.previous_burn;dead=len(env.depleted)-self.previous_depleted
        components=dict(fire=-delta/100,fusion=.1*(s['coverage']+s['exploration'])/600,
            depletion=-float(dead),disconnect=-.1*float((env.lost>20).mean())/600)
        self.reward_steps.append(dict(t=env.w.t,reward=sum(components.values()),**components))
        self.previous_burn=s['burned'];self.previous_depleted=len(env.depleted)
    def peek(self,cost):
        state=rng_state()
        try:
            clone=cloudpickle.loads(cloudpickle.dumps(self))
            return clone.public(cost)
        finally:restore_rng(state)
    def close_validator(self,terminal=False):
        if not self.validator_rows or 'reward' in self.validator_rows[-1]:return
        r=self.validator_rows[-1];end=self.env.w.t
        r.update(end=end,duration=end-r['t'],terminal=terminal,
            reward=sum(s['reward'] for s in self.reward_steps[r['t']:end]))
    def paired(self,plan):
        """Training only: equal physical horizon, common initial hidden state/RNG.

        After the first 20 steps both branches use RL with persistent personnel.
        These are finite-horizon auxiliary action returns, not long-run oracle labels.
        """
        initial=rng_state();blob=cloudpickle.dumps(self);start=self.env.w.t
        result=[];stats=[]
        for accept in [0,1]:
            e=cloudpickle.loads(blob);restore_rng(initial);end=min(600,start+BRANCH_HORIZON)
            n=min(20,end-start)
            execute(e.env,plan['uavs'] if accept else local_candidate(e.env,e.high),n,
                people=plan.get('people',[]) if accept else [],phase='train_branch')
            while e.env.w.t<end:
                execute(e.env,local_candidate(e.env,e.high),min(20,end-e.env.w.t),people=[],phase='branch_rl_follow')
            result.append(sum(s['reward'] for s in e.reward_steps[start:end]))
            stats.append(dict(burned=e.fb.eval_steps[-1]['burned'],end=end,
                mean_coverage=float(np.mean([s['coverage'] for s in e.fb.eval_steps[start:end]]))))
            e.env.close()
        restore_rng(initial)
        return result,stats
    def respond(self,response,driver):
        restore_rng(self.rng);p=self.pending;public=p['public']
        assert response['ticket']==public['ticket'] and response['context_sha256']==public['context_sha256']
        plan=response['plan'];valid_plan(plan,self.env)
        f=public['frame'];s=p['sample'];tm=timing(f['t'],s['delay'],s['failure'])
        left=tm['wait'];wait=f['wait'];first=True
        while left:
            if not first:wait=local_candidate(self.env,self.high)
            n=min(20,left);execute(self.env,wait,n,people=[],phase='waiting_preserve_people');left-=n;first=False
        decision=None;prob=None
        if tm['accepted']:
            self.close_validator()
            current=self.peek(driver.cost);x=encode(f,current,plan,tm['wait'])
            with torch.no_grad():
                logits,v,q=driver.validator(torch.tensor(x)[None]);dist=torch.distributions.Categorical(logits=logits)
                prob=float(dist.probs[0,1])
                if self.mode=='accept_all':decision=1
                elif self.mode=='train':decision=int(torch.multinomial(dist.probs[0],1,generator=self.validator_rng))
                else:decision=int(logits.argmax(-1)[0])
                lp=float(dist.log_prob(torch.tensor([decision])));value=float(v[0])
            row=dict(t=self.env.w.t,request_t=f['t'],elapsed=tm['wait'],features=x.tolist(),
                action=decision,prob_accept=prob,log_prob=lp,value=value,policy_hash=parameter_hash(driver.validator),
                request_frame_sha256=public['context_sha256'],arrival_frame=current,plan=plan)
            if self.mode=='train':row['paired_returns'],row['paired_metrics']=self.paired(plan)
            self.validator_rows.append(row)
        if self.env.w.t<600:
            if decision==1:
                execute(self.env,plan['uavs'],tm['formal_steps'],people=plan.get('people',[]),phase='llm_formal');self.has_llm=True
            else:execute(self.env,local_candidate(self.env,self.high),tm['formal_steps'],people=[],phase='return_fallback')
        rec=dict(ticket=public['ticket'],snapshot_t=f['t'],prediction=f['delay_prediction'],private_sample=s,
            **tm,validator_action=decision,prob_accept=prob,adopted=decision==1,end=self.env.w.t,
            response_sha256=hashlib.sha256(run.dumps(response).encode()).hexdigest())
        self.request_log.append(rec);run.append(ROOT/'responses.jsonl',response)
        self.finish_cycle(p['row'],driver.cost);self.pending=None;self.rng=rng_state()
    def finish(self):
        self.close_validator(terminal=True);m=super().finish()
        m.update(mode=self.mode,adopted=sum(r['adopted'] for r in self.request_log),
            rejected=sum(r['validator_action']==0 for r in self.request_log),
            validator_decisions=len(self.validator_rows),task_return=sum(r['reward'] for r in self.reward_steps))
        run.atomic(ROOT/'private'/self.key/'validator_transitions.json',self.validator_rows)
        run.atomic(ROOT/'private'/self.key/'metrics.json',m)
        return m

class Driver:
    def __init__(self):
        self.low,self.high=actors();c=torch.load(GATE,map_location='cpu',weights_only=False)
        self.model=Gate(541);self.model.load_state_dict(c['model']);self.model.eval()
        for p in self.model.parameters():p.requires_grad_(False)
        self.gate_hash=parameter_hash(self.model)
        torch.manual_seed(20261110);self.validator=Validator();self.optimizer=torch.optim.Adam(self.validator.parameters(),lr=3e-4)
        self.cost=.001;self.updates=0;self.phase='train';self.eval_index=0;self.metrics=[]
        self.start_batch();self.save_model('initial')
        run.atomic(ROOT/'config.json',dict(environment_version=VERSION,gate_checkpoint=str(GATE),gate_hash=self.gate_hash,
            train_seeds=TRAIN,validation_seeds=VALID,test_seeds=TEST,model='shared temporal encoder + structured plan encoder / actor2 critic1 branchQ2',
            actions=['reject_continue_RL','accept_complete_plan'],reward='-delta_burn/100 + .1*(coverage+exploration)/600 - new_depleted - .1*long_disconnect_fraction/600',
            waiting_cost='sunk at arrival; no reward for already elapsed waiting and no duplicate request fee',
            training='on-policy PPO + auxiliary policy/value learning from paired 80-step environment rollouts',
            branch_horizon=BRANCH_HORIZON,lr=.0003,clip=.15,epochs=8,entropy=.02,paired_policy_coefficient=.5,
            branch_q_coefficient=.2,gamma=1,gae_lambda_physical=.997,
            evaluation='final checkpoint frozen before validation; separate new test seeds; accept-all baseline rerun with same planner protocol',
            planner='in-session assistant authors every actual frozen public request; no automatic scripted planner',
            limitations=['binary whole-plan acceptance','policy probability is not calibrated correctness confidence',
                'branch continuation uses RL for 80-step auxiliary horizon','legacy lowlevel privileged features unchanged',
                'common initial RNG is not a synchronized action-independent exogenous event tape','one training initialization']))
        (ROOT/'planner_protocol.txt').write_text(run.PROTOCOL)
    def start_batch(self):
        if self.phase=='train':
            seeds=TRAIN[self.updates*2:self.updates*2+2]
            self.episodes=[Episode(s,'train',i+2*self.updates,self.low,self.high) for i,s in enumerate(seeds)]
        else:
            seed=(VALID if self.phase=='validation' else TEST)[self.eval_index]
            self.episodes=[Episode(seed,mode,1000+10*self.eval_index+i+(100 if self.phase=='test' else 0),self.low,self.high)
                           for i,mode in enumerate(['accept_all','validator'])]
    def save_model(self,name):
        torch.save(dict(model=self.validator.state_dict(),optimizer=self.optimizer.state_dict(),updates=self.updates,
            input_dim=1933,parameter_hash=parameter_hash(self.validator),gate_hash=self.gate_hash),ROOT/f'validator_{name}.pt')
    def advance(self,answers):
        pend={e.pending['public']['ticket']:e for e in self.episodes if e.pending}
        for a in answers:
            e=pend[a['ticket']];pub=e.pending['public'];assert a['context_sha256']==pub['context_sha256'];valid_plan(a['plan'],e.env)
        for a in answers:pend[a['ticket']].respond(a,self)
        while True:
            for e in sorted(self.episodes,key=lambda x:(x.env.w.t,x.key)):
                if not e.done and e.pending is None:e.advance(self)
                if not e.done and e.env.w.t==600 and e.pending is None:
                    m=e.finish();m['phase']=self.phase;m['update']=self.updates;self.metrics.append(m);run.append(ROOT/'private/metrics.jsonl',m)
            if not all(e.done for e in self.episodes):break
            if self.phase=='train':
                # Preserve the actual training-only revision schedule for reproducibility.
                log=update(self.validator,self.optimizer,self.episodes,
                    max_epochs=8 if self.updates<3 else 48,kl_stop=.08 if self.updates<3 else .02)
                self.updates+=1;log['update']=self.updates
                log['seeds']=[e.seed for e in self.episodes];run.append(ROOT/'training_updates.jsonl',log)
                self.save_model(f'update_{self.updates:03d}');self.save_model('last')
                if self.updates*2>=len(TRAIN):
                    self.save_model('frozen');self.phase='validation';self.eval_index=0
            else:
                self.eval_index+=1
                if self.eval_index>=len(VALID if self.phase=='validation' else TEST):
                    if self.phase=='validation':self.phase='test';self.eval_index=0
                    else:self.phase='complete';break
            self.start_batch()
        assert parameter_hash(self.model)==self.gate_hash,'request gate changed'
        pending=[e.pending['public'] for e in self.episodes if e.pending]
        run.atomic(ROOT/'pending.json',pending)
        status=dict(phase=self.phase,ppo_updates=self.updates,completed_episodes=len(self.metrics),
            completed_train=sum(m['phase']=='train' for m in self.metrics),pending=len(pending),
            validator_hash=parameter_hash(self.validator),gate_unchanged=True)
        run.atomic(ROOT/'status.json',status)
        tmp=ROOT/'private/driver.tmp';tmp.write_bytes(cloudpickle.dumps(self));tmp.replace(ROOT/'private/driver.pkl')
        return status

def show():
    groups={}
    for p in json.loads((ROOT/'pending.json').read_text()):
        key=p['context_sha256']
        if key not in groups:
            f=copy.deepcopy(p['frame']);f['R']=sorted(f['R'],key=lambda r:r[4],reverse=True)[:8]
            assert f['wait']==f['rl'];f.pop('wait');f.pop('request_cost')
            f['delay_prediction']={k:f['delay_prediction'][k] for k in ['mean','p90','p_failure','p_timeout','available']}
            groups[key]=dict(tickets=[],frame=f,display_note='Wait uses displayed RL; top 8 exploration tiles; full public request archived.')
        groups[key]['tickets'].append(p['ticket'])
    for g in groups.values():print(run.dumps(g))

def main():
    torch.set_num_threads(1)
    p=argparse.ArgumentParser();p.add_argument('--start',action='store_true');p.add_argument('--answers');p.add_argument('--show',action='store_true');args=p.parse_args()
    if args.show:show();return
    ROOT.mkdir(exist_ok=True);(ROOT/'private').mkdir(exist_ok=True)
    with patch.object(run,'ROOT',ROOT):
        if args.start:
            assert not (ROOT/'private/driver.pkl').exists(),'refuse to overwrite existing experiment'
            driver=Driver()
        else:driver=cloudpickle.loads((ROOT/'private/driver.pkl').read_bytes())
        answers=[]
        if args.answers:
            raw=json.loads(Path(args.answers).read_text());pending={p['ticket']:p for p in json.loads((ROOT/'pending.json').read_text())}
            for ticket,plan in raw.items():answers.append(dict(ticket=ticket,context_sha256=pending[ticket]['context_sha256'],plan=plan))
        print(run.dumps(driver.advance(answers)))

if __name__=='__main__':main()
