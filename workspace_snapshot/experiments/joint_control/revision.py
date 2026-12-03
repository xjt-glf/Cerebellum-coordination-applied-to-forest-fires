"""Independent cross-fitted critics and full-return PPO, after credit diagnosis.

No imitation labels, forced requests, or forced verifier decisions. Historical
training episodes are used ONLY for the action-independent value baseline.
"""
import argparse
import copy
import json
from pathlib import Path
import cloudpickle
import numpy as np
import torch
from torch import nn
from . import train,models
from ..mac_gate import run
from ..mac_gate.model import parameter_hash
from ..mac_gate.runtime import actors

OLD=train.REPO/'output/joint_control_ppo_20261116'
ROOT=train.REPO/'output/joint_control_revision_20261117'
TRAIN=list(range(19050000,19050012))
TEST=[19030001,19030008,19030000]
BATCH=3

def full_returns(rows):
    result=np.zeros(len(rows),np.float32);tail=0.
    for i in range(len(rows)-1,-1,-1):
        tail=rows[i]['reward']+tail;result[i]=tail
    return result

class Value(nn.Module):
    def __init__(self,dim):
        super().__init__();self.net=nn.Sequential(nn.Linear(dim,64),nn.Tanh(),nn.Linear(64,32),nn.Tanh(),nn.Linear(32,1))
    def forward(self,x):return self.net(x).squeeze(-1)

def fit_value(net,episodes,epochs=160):
    x=torch.tensor(np.concatenate([e['x'] for e in episodes]),dtype=torch.float32)
    y=torch.tensor(np.concatenate([e['y'] for e in episodes]),dtype=torch.float32)
    # Equal total weight per episode: long local-action sequences must not
    # dominate merely because they generate more decisions per physical step.
    w=torch.tensor(np.concatenate([np.full(len(e['y']),1/len(e['y'])) for e in episodes]),dtype=torch.float32)
    w=w/w.sum();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    for _ in range(epochs):
        pred=net(x);loss=((pred-y).square()*w).sum()
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
    return float(loss.detach())

class Decoupled(nn.Module):
    def __init__(self,kind,initial=None):
        super().__init__();self.kind=kind
        self.policy=models.Gate() if kind=='gate' else models.Validator()
        if initial is not None:self.policy.load_state_dict(initial)
        for p in self.policy.critic.parameters():p.requires_grad_(False)
        self.value=Value(models.GATE_DIM if kind=='gate' else models.VALIDATOR_DIM)
        self.history=[]
    def forward(self,x,mask=None):
        return self.policy(x,mask)[0],self.value(x)

def update(net,opt,sequences,**unused):
    sequences=[s for s in sequences if s];before=parameter_hash(net)
    fresh=[dict(x=np.asarray([r['features'] for r in s],np.float32),y=full_returns(s)) for s in sequences]
    adv=[];cal=[]
    for i,e in enumerate(fresh):
        critic=copy.deepcopy(net.value)
        fit_value(critic,net.history+[q for j,q in enumerate(fresh) if i!=j],epochs=100)
        with torch.no_grad():v=critic(torch.tensor(e['x'])).numpy()
        adv.extend(e['y']-v)
        cal.append(dict(episode=i,n=len(v),rmse=float(np.sqrt(np.mean((v-e['y'])**2))),
            early_residual=float(np.mean((e['y']-v)[np.array([r['t'] for r in sequences[i]])<150]))))
    rows=sum(sequences,[]);x=torch.tensor(np.concatenate([e['x'] for e in fresh]))
    mask=torch.tensor([r.get('mask',[True,True]) for r in rows]);a=torch.tensor([r['action'] for r in rows])
    old=torch.tensor([r['log_prob'] for r in rows]);raw=torch.tensor(np.asarray(adv,np.float32))
    # Scale only; no global early/late mean shift, no action-duration division.
    norm=(raw/raw.std(unbiased=False).clamp_min(.05)).clamp(-5,5)
    with torch.no_grad():
        err=float((torch.distributions.Categorical(logits=net(x,mask)[0]).log_prob(a)-old).abs().max())
    assert err<1e-5,err
    logs=[];policy_before=parameter_hash(net.policy)
    for epoch in range(8):
        logits,_=net(x,mask);d=torch.distributions.Categorical(logits=logits);lp=d.log_prob(a)
        ratio=(lp-old).exp();learn=mask.sum(-1)>1
        pg=-torch.minimum(ratio*norm,ratio.clamp(.9,1.1)*norm)[learn].mean()
        ent=d.entropy()[learn].mean();loss=pg-.01*ent
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.policy.parameters(),.5);opt.step()
        with torch.no_grad():
            newlp=torch.distributions.Categorical(logits=net(x,mask)[0]).log_prob(a)
            kl=float(((newlp-old).exp()-1-(newlp-old)).mean())
        logs.append(dict(epoch=epoch+1,policy_loss=float(pg.detach()),entropy=float(ent.detach()),kl=kl))
        if kl>.01:break
    policy_after=parameter_hash(net.policy);assert policy_before!=policy_after
    net.history.extend(fresh);vl=fit_value(net.value,net.history,epochs=160)
    assert parameter_hash(net.policy)==policy_after,'critic fitting must never move the actor'
    byphase=[]
    for lo,hi in [(0,150),(150,350),(350,600)]:
        for action in [0,1]:
            ix=[j for j,r in enumerate(rows) if lo<=r['t']<hi and r['action']==action]
            byphase.append(dict(start=lo,end=hi,action=action,n=len(ix),mean_adv=float(raw[ix].mean()) if ix else None))
    return dict(before_hash=before,after_hash=parameter_hash(net),decisions=len(rows),trajectories=len(sequences),
        optimizer_steps=len(logs),actual_policy_logprob_error=err,epochs=logs,cross_fitted_value=cal,
        raw_advantage_by_phase=byphase,value_loss=vl,policy_before=policy_before,policy_after=policy_after,
        critic_update_preserved_actor=True)

class Driver(train.Driver):
    def __init__(self):
        self.low,self.high=actors();torch.manual_seed(20261117)
        ck=torch.load(OLD/'initial.pt',map_location='cpu',weights_only=False)
        self.gate=Decoupled('gate',ck['gate']);self.validator=Decoupled('validator',ck['validator'])
        warm=[];ms=[json.loads(s) for s in (OLD/'private/metrics.jsonl').read_text().splitlines()]
        ms=[m for m in ms if m['phase']=='train']
        assert all(m['seed'] not in TEST for m in ms)
        for kind,net in [('gate',self.gate),('validator',self.validator)]:
            for m in ms:
                seq=json.loads((OLD/'private'/m['key']/('transitions.json' if kind=='gate' else 'validator_transitions.json')).read_text())
                net.history.append(dict(x=np.asarray([r['features'] for r in seq],np.float32),y=full_returns(seq)))
            # Value holdout is by complete seed, before refitting all 16 sources.
            fit_value(net.value,net.history[:12],epochs=400)
            test=net.history[12:];x=torch.tensor(np.concatenate([e['x'] for e in test]));y=np.concatenate([e['y'] for e in test])
            with torch.no_grad():pred=net.value(x).numpy()
            warm.append(dict(model=kind,holdout_seeds=[m['seed'] for m in ms[12:]],
                zero_rmse=float(np.sqrt(np.mean(y*y))),warm_rmse=float(np.sqrt(np.mean((pred-y)**2)))))
            fit_value(net.value,net.history,epochs=200)
        run.atomic(ROOT/'value_warmup.json',warm)
        self.gate_opt=torch.optim.Adam([p for p in self.gate.policy.parameters() if p.requires_grad],lr=.0002)
        self.validator_opt=torch.optim.Adam([p for p in self.validator.policy.parameters() if p.requires_grad],lr=.0002)
        self.updates=0;self.phase='train';self.scene=0;self.metrics=[];self.cache={}
        run.atomic(ROOT/'config.json',dict(train_seeds=TRAIN,test_seeds=TEST,horizon=600,batch_episodes=BATCH,
            updates=4,critic_warmup_seeds=[m['seed'] for m in ms],actor_initialization='previous initial, before phase-biased joint updates',
            reward='unchanged fire-priority v3 physical rewards and request cost .0001',
            algorithm='on-policy clipped PPO, gamma=1 full Monte Carlo returns; leave-one-current-episode-out independent critic baseline',
            advantage='return minus cross-fitted baseline, scale only; no global demeaning or duration normalization',
            optimizer='actor Adam 2e-4, clip .1, max8 epochs, KL stop .01, entropy .01; critic AdamW1e-3',
            inference='seeded categorical; no forced request/accept or probability floor',
            environment_version=train.ex.VERSION,gate_action_interval=5,formal_window=20,
            comparator='always request; preserve old plan during wait; accept successful legal returns',
            planner='in-session assistant; immutable public snapshot; same effort for all groups',
            limitations=['three known-failure regression seeds, not unseen generalization','single initialization',
                'common RNG initial state is not an action-independent event tape','12 online training episodes plus 16 old critic-only episodes']))
        (ROOT/'planner_protocol.txt').write_text(train.PROTOCOL)
        self.save_checkpoint('initial');self.start_batch()
    def start_batch(self):
        if self.phase=='train':
            self.episodes=[train.Episode(seed,'learned',BATCH*self.updates+i,self.low,self.high,training=True)
                for i,seed in enumerate(TRAIN[BATCH*self.updates:BATCH*self.updates+BATCH])]
        else:
            self.phase='test';seed=TEST[self.scene]
            self.episodes=[train.Episode(seed,mode,3000+10*self.scene+i,self.low,self.high)
                for i,mode in enumerate(['learned','always_llm'])]
    def save_checkpoint(self,name):
        torch.save(dict(gate=self.gate.state_dict(),validator=self.validator.state_dict(),updates=self.updates,
            gate_hash=parameter_hash(self.gate),validator_hash=parameter_hash(self.validator)),ROOT/f'{name}.pt')
    def advance(self,answers):
        # Original driver's completion threshold is len(TRAIN)//2. Supply an
        # eight-element sentinel only there; start_batch uses this module's 12.
        train.TRAIN=list(range(8));train.TEST=TEST
        return super().advance(answers)

def main():
    torch.set_num_threads(1);train.ROOT=ROOT;train.ppo_update=update
    ap=argparse.ArgumentParser();ap.add_argument('--start',action='store_true');ap.add_argument('--answers');ap.add_argument('--show',action='store_true');args=ap.parse_args()
    ROOT.mkdir(exist_ok=True);(ROOT/'private').mkdir(exist_ok=True)
    if args.show:
        from . import view
        view.ROOT=ROOT;view.main();return
    if args.start:
        assert not (ROOT/'private/driver.pkl').exists();d=Driver()
    else:d=cloudpickle.loads((ROOT/'private/driver.pkl').read_bytes())
    visible={p['ticket']:p for p in d.events()};answers=[]
    if args.answers:
        for ticket,plan in json.loads(Path(args.answers).read_text()).items():
            answers.append(dict(ticket=ticket,context_sha256=visible[ticket]['context_sha256'],plan=plan))
    print(run.dumps(d.advance(answers)))

if __name__=='__main__':main()
