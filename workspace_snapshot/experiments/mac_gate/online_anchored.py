"""Anchored on-policy PPO from the relational imitation gate, with manual public-frame plans.

Each optimization batch consists of complete trajectories collected under one
frozen policy. No generated or nearest-neighbor plans are used. Pending plans are
answered by the in-session assistant through a hash-bound JSON response.
"""
import argparse, copy, json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import cloudpickle
import numpy as np
import torch

from . import run
from .model import Gate, advantages, parameter_hash
from .runtime import ROOT as OLD_ROOT, VERSION, actors

ROOT=OLD_ROOT.parent/'mac_gate_ppo_anchored_20261107'
PRIOR_ROOT=OLD_ROOT.parent/'mac_gate_ppo_from_imitation_20261107'
IMITATION=OLD_ROOT.parent/'mac_gate_teacher_20261107'/'gate_relational_v2.pt'
TRAIN_SEEDS=list(range(19012000,19012016))
EVAL_SEEDS=[19013000,19013001,19013002]
BATCH_SIZE=2
PPO_EPOCHS=4
LR=5e-5
CLIP=.10
ENTROPY=.03
ANCHOR_KL=.15


def calibrate_critic(model, optimizer, episodes_rows):
    """Fit only the value head to past Monte Carlo returns, validating by episode.

    Called at a batch boundary. The encoder and actor are not touched; retain the
    existing value head unless it improves the reserved training episode's MSE.
    This is value learning on real on-policy rewards, not action-label cloning.
    """
    assert len(episodes_rows)>=3 and all(rows and rows[-1]['terminal'] for rows in episodes_rows)
    def data(sequences):
        xs=[];ys=[]
        for rows in sequences:
            remaining=0.;ret=[]
            for r in reversed(rows):
                remaining+=r['reward'];ret.append(remaining)
            xs.extend(r['features'] for r in rows);ys.extend(reversed(ret))
        x=torch.tensor(np.asarray(xs),dtype=torch.float32)
        with torch.no_grad():h=model.encoder(x).double()
        return torch.cat((h,torch.ones((len(h),1),dtype=torch.float64)),1),torch.tensor(ys,dtype=torch.float64)
    train_x,train_y=data(episodes_rows[:-1]);val_x,val_y=data(episodes_rows[-1:])
    old_w=torch.cat((model.critic.weight.detach().flatten().double(),model.critic.bias.detach().double()))
    reg=torch.eye(train_x.shape[1],dtype=torch.float64)*.5;reg[-1,-1]=1e-8
    new_w=torch.linalg.solve(train_x.T@train_x+reg,train_x.T@train_y)
    before=float(((val_x@old_w-val_y)**2).mean());after=float(((val_x@new_w-val_y)**2).mean())
    chosen=bool(np.isfinite(after) and after<before)
    old_hash=parameter_hash(model)
    if chosen:
        with torch.no_grad():
            model.critic.weight.copy_(new_w[:-1].float().reshape_as(model.critic.weight))
            model.critic.bias.copy_(new_w[-1:].float())
        for p in model.critic.parameters():optimizer.state.pop(p,None)
    return dict(method='ridge fit of value head to actual Monte Carlo returns; actor and encoder frozen',
        train_episodes=len(episodes_rows)-1,validation_episodes=1,train_states=len(train_y),validation_states=len(val_y),
        validation_mse_before=before,validation_mse_candidate=after,accepted=chosen,
        before_hash=old_hash,after_hash=parameter_hash(model))


def ppo_update_batch(model,optimizer,episodes,teacher):
    """Compute GAE separately per terminated episode, then run on-policy PPO."""
    expected=parameter_hash(model)
    assert episodes and all(e.done and e.rows and e.rows[-1]['terminal'] for e in episodes)
    rows=[];advs=[];returns=[]
    for e in episodes:
        assert all(r['policy_hash']==expected for r in e.rows)
        a,ret=advantages(e.rows);advs.extend(a);returns.extend(ret);rows.extend(e.rows)
    x=torch.tensor(np.asarray([r['features'] for r in rows]),dtype=torch.float32)
    mask=torch.tensor([r['mask'] for r in rows],dtype=torch.bool)
    action=torch.tensor([r['action'] for r in rows],dtype=torch.long)
    oldlp=torch.tensor([r['log_prob'] for r in rows],dtype=torch.float32)
    adv=torch.tensor(np.asarray(advs),dtype=torch.float32)
    ret=torch.tensor(np.asarray(returns),dtype=torch.float32)
    learn=mask.sum(-1)>1
    assert learn.any() and len(x)>2
    norm=(adv-adv[learn].mean())/(adv[learn].std(unbiased=False)+1e-8)
    with torch.no_grad():
        reference=torch.distributions.Categorical(logits=teacher(x,mask)[0])
        lp0=torch.distributions.Categorical(logits=model(x,mask)[0]).log_prob(action)
        initial_lp_error=float((lp0-oldlp).abs().max())
    assert initial_lp_error<1e-5, f'not on policy: {initial_lp_error}'
    logs=[]
    for epoch in range(PPO_EPOCHS):
        logits,value=model(x,mask);dist=torch.distributions.Categorical(logits=logits)
        lp=dist.log_prob(action);ratio=(lp-oldlp).exp()
        policy=-torch.minimum(ratio*norm,ratio.clamp(1-CLIP,1+CLIP)*norm)[learn].mean()
        entropy=dist.entropy()[learn].mean();vl=(value-ret).square().mean()
        anchor=torch.distributions.kl_divergence(reference,dist)[learn].mean()
        loss=policy+.5*vl-ENTROPY*entropy+ANCHOR_KL*anchor
        assert torch.isfinite(loss)
        optimizer.zero_grad();loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),.5);optimizer.step()
        logs.append(dict(epoch=epoch+1,loss=float(loss.detach()),policy_loss=float(policy.detach()),value_loss=float(vl.detach()),
            entropy=float(entropy.detach()),anchor_kl=float(anchor.detach()),grad_norm=float(gn),kl=float(((ratio-1)-(lp-oldlp)).mean().detach()),
            clip_fraction=float(((ratio-1).abs()>CLIP).float().mean().detach())))
    with torch.no_grad():
        logits,value=model(x,mask);newlp=torch.distributions.Categorical(logits=logits).log_prob(action)
        final_kl=float(((newlp-oldlp).exp()-1-(newlp-oldlp)).mean());variance=ret.var(unbiased=False)
        ev=float(1-(ret-value).var(unbiased=False)/variance) if variance>1e-12 else None
    after=parameter_hash(model);assert expected!=after
    return dict(before_hash=expected,after_hash=after,episodes=len(episodes),decisions=len(rows),
        physical_steps=sum(r['duration'] for r in rows),requests=sum(r['action'] for r in rows),
        initial_logprob_max_error=initial_lp_error,optimizer_steps=PPO_EPOCHS,epochs=logs,
        post_update_kl=final_kl,explained_variance=ev,mean_qr_probability=float(logits.softmax(-1)[:,1].mean()))


class Driver:
    def __init__(self):
        self.low,self.high=actors();self.cost=.001;self.updates=0;self.phase='train';self.eval_index=0
        c=torch.load(IMITATION,map_location='cpu',weights_only=False)
        assert c['dim']==541 and c['feature_version']=='relational-v2'
        self.model=Gate(c['dim']);self.model.load_state_dict(c['model'])
        self.imitation=Gate(c['dim']);self.imitation.load_state_dict(copy.deepcopy(c['model']));self.imitation.eval()
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=LR)
        self.metrics=[];self.episodes=[]
        prior=[json.loads(line) for line in (PRIOR_ROOT/'private/metrics.jsonl').read_text().splitlines()]
        prior=[m for m in prior if m['phase']=='train'][:8]
        assert len(prior)==8
        sequences=[json.loads((PRIOR_ROOT/'private'/m['key']/'transitions.json').read_text()) for m in prior]
        calibration=calibrate_critic(self.model,self.optimizer,sequences)
        run.atomic(ROOT/'initial_critic_calibration.json',calibration)
        self.start_train_batch()
        self.save_model('initial')
        run.atomic(ROOT/'config.json',dict(version=VERSION,starting_checkpoint=str(IMITATION),starting_parameter_hash=parameter_hash(self.model),
            train_seeds=TRAIN_SEEDS,eval_seeds=EVAL_SEEDS,batch_size=BATCH_SIZE,planned_ppo_updates=len(TRAIN_SEEDS)//BATCH_SIZE,
            initial_policy='relational imitation v2 with critic calibrated from eight prior training trajectories',anchor_kl_coefficient=ANCHOR_KL,prior_training_root=str(PRIOR_ROOT),train_gate='sample categorical on-policy',eval_gate='deterministic argmax',
            update='PPO clipped objective, separate complete-episode GAE',learning_rate=LR,clip=CLIP,entropy=ENTROPY,
            ppo_epochs=PPO_EPOCHS,cost=self.cost,horizon=600,local_window=20,gamma_physical=1,lambda_physical=.997,
            planner='in-session assistant reviews every actual public frame; no automated plan generator',
            evaluation_groups=['R','H','B','student_relational','ppo_eval'],
            caveats=['variable latency is simulated and not calibrated','gate is cycle-level, not every physical step',
                     'legacy low-level actor has truth-derived inputs','only one training initialization',
                     'human planner not blind to groups','seeds share environment rules but trajectories do not share a synchronized random event tape']))

    def start_train_batch(self):
        start=self.updates*BATCH_SIZE
        self.episodes=[run.Episode(seed,'ppo_relational',start+i,self.low,self.high)
                       for i,seed in enumerate(TRAIN_SEEDS[start:start+BATCH_SIZE])]
        assert len(self.episodes)==BATCH_SIZE

    def start_eval(self):
        seed=EVAL_SEEDS[self.eval_index]
        kinds=['R','H','B','student_relational','ppo_eval']
        self.episodes=[run.Episode(seed,k,1000+10*self.eval_index+i,self.low,self.high) for i,k in enumerate(kinds)]

    def save_model(self,name):
        torch.save(dict(model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),dim=541,updates=self.updates,
            feature_version='relational-v2',method='on-policy PPO from behavior cloning with frozen behavior-anchor KL and entropy',parameter_hash=parameter_hash(self.model)),ROOT/f'gate_{name}.pt')

    def save(self):
        p=ROOT/'private/driver.tmp'
        with p.open('wb') as f:cloudpickle.dump(self,f)
        p.replace(ROOT/'private/driver.pkl')

    def advance(self,answers):
        pend={e.pending['public']['ticket']:e for e in self.episodes if e.pending}
        assert len({a['ticket'] for a in answers})==len(answers)
        for a in answers:
            assert a['ticket'] in pend
            pub=pend[a['ticket']].pending['public']
            assert a['context_sha256']==pub['context_sha256']
            run.valid_plan(a['plan'],pend[a['ticket']].env)
        for a in answers:
            e=pend[a['ticket']];e.respond(a,self)
        # Collect until the batch has a pending LLM plan or is complete.
        while True:
            for e in sorted(self.episodes,key=lambda e:(e.env.w.t,e.key)):
                if not e.done and e.pending is None:
                    actor=SimpleNamespace(model=self.imitation,cost=self.cost,updates=self.updates) if e.kind=='student_relational' else self
                    e.advance(actor)
                if not e.done and e.env.w.t==600 and e.pending is None:
                    m=e.finish();m['phase']=self.phase;m['ppo_update']=self.updates
                    self.metrics.append(m);run.append(ROOT/'private/metrics.jsonl',m)
            if not all(e.done for e in self.episodes):break
            if self.phase=='train':
                assert all({r['policy_version'] for r in e.rows}=={self.updates} for e in self.episodes)
                log=ppo_update_batch(self.model,self.optimizer,self.episodes,self.imitation);self.updates+=1;log['update']=self.updates
                log['seeds']=[e.seed for e in self.episodes];log['rewards']=[sum(x['reward'] for x in e.rows) for e in self.episodes]
                run.append(ROOT/'training_updates.jsonl',log);self.save_model(f'update_{self.updates:03d}');self.save_model('last')
                if self.updates*BATCH_SIZE<len(TRAIN_SEEDS):self.start_train_batch()
                else:
                    self.phase='evaluation';self.save_model('frozen_evaluation');self.start_eval()
            else:
                self.eval_index+=1
                if self.eval_index==len(EVAL_SEEDS):self.phase='complete';break
                self.start_eval()
        pending=[dict(kind=e.kind,**e.pending['public']) for e in self.episodes if e.pending]
        run.atomic(ROOT/'pending.json',pending)
        status=dict(phase=self.phase,ppo_updates=self.updates,planned_updates=len(TRAIN_SEEDS)//BATCH_SIZE,
            completed_train_episodes=sum(m['phase']=='train' for m in self.metrics),
            completed_eval_episodes=sum(m['phase']=='evaluation' for m in self.metrics),
            pending=[dict(kind=p['kind'],ticket=p['ticket'],t=p['frame']['t']) for p in pending])
        run.atomic(ROOT/'status.json',status);self.save();return status


def main():
    torch.set_num_threads(1);p=argparse.ArgumentParser();p.add_argument('--start',action='store_true');p.add_argument('--answers');args=p.parse_args()
    with patch.object(run,'ROOT',ROOT):
        if args.start:
            assert not (ROOT/'private/driver.pkl').exists(), 'Existing experiment: resume, do not overwrite.'
            for d in (ROOT,ROOT/'private'):d.mkdir(parents=True,exist_ok=True)
            (ROOT/'planner_protocol.txt').write_text(run.PROTOCOL)
            driver=Driver()
        else:
            with (ROOT/'private/driver.pkl').open('rb') as f:driver=cloudpickle.load(f)
            # A -m entry point can be cloudpickled by value as __main__.Driver.
            # Rebind to the current implementation so documented, tested
            # training-loop fixes take effect on resume at a batch boundary.
            driver.__class__=Driver
        answers=json.loads(Path(args.answers).read_text()) if args.answers else []
        assert isinstance(answers,list)
        print(run.dumps(driver.advance(answers)))

if __name__=='__main__':main()
