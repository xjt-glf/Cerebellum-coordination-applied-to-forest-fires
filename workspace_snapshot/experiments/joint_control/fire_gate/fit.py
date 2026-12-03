import json,subprocess,sys
from pathlib import Path
import numpy as np
import torch
from .protocol import *
from .. import three_action_model as model
from ...mac_gate.model import parameter_hash

def data(root,seed,arm):
    d=root/'runs'/f'{seed}_{arm}';m=read(d/'result.json');pr=d/'private'/m['key']
    return read(pr/'transitions.json'),np.asarray([s['burned'] for s in read(pr/'eval_steps.json')]),m,d
def update(g,opt,episodes,legacy=False):
    rows=[];adv=[];rt=[];forks=[];delta=[];ph=parameter_hash(g.policy)
    for root,seed in episodes:
        seq,b,m,d=data(root,seed,'policy')
        original=np.r_[m['initial_burn'],b];ret=(original-b[-1])/100
        assert all(r['policy_hash']==ph for r in seq)
        if legacy:
            _,rb,rm,_=data(root,seed,'reference');base=(np.r_[rm['initial_burn'],rb]-rb[-1])/100
            advantage=[ret[r['t']]-base[r['t']] for r in seq]
        else:
            # Per-decision GAE, gamma=1; fitted value weights are frozen during collection.
            gae=0;advantage=[]
            for i in reversed(range(len(seq))):
                r=seq[i];vnext=0 if i+1==len(seq) else seq[i+1]['value']
                gae=r['reward']+vnext-r['value']+.94*gae;advantage.append(gae)
            advantage.reverse()
            at={r['t']:i+len(rows) for i,r in enumerate(seq)}
            for k in read(d/'forks.json'):
                vals=k['burned'];valid=[v for v in vals if v is not None]
                delta.append(max(valid)-min(valid))
                forks.append((at[k['t']],[-v if v is not None else 0 for v in vals]))
        rows.extend(seq);adv.extend(advantage);rt.extend(ret[r['t']] for r in seq)
    x=torch.tensor([r['features'] for r in rows]);mask=torch.tensor([r['mask'] for r in rows])
    actions=torch.tensor([r['action'] for r in rows]);old=torch.tensor([r['log_prob'] for r in rows]);op=torch.tensor([r['probabilities'] for r in rows])
    av=torch.tensor(adv,dtype=torch.float32);av=((av-av.mean())/av.std(unbiased=False).clamp_min(.04)).clamp(-4,4)
    ix=torch.tensor([i for i,_ in forks],dtype=torch.long)
    if forks:
        q=torch.tensor([v for _,v in forks],dtype=torch.float32);w=op[ix]
        ca=q-(q*w).sum(-1,keepdim=True);ca=(ca/(ca.square()*w).sum(-1).mean().sqrt().clamp_min(1.)).clamp(-4,4)
    with torch.no_grad():assert (torch.distributions.Categorical(logits=g.policy(x,mask)).log_prob(actions)-old).abs().max()<1e-5
    logs=[]
    for ep in range(22):
        dist=torch.distributions.Categorical(logits=g.policy(x,mask))
        ratio=(dist.log_prob(actions)-old).exp()
        loss=-torch.minimum(ratio*av,ratio.clamp(.8,1.2)*av).mean()
        if forks:
            rr=dist.probs[ix]/w.clamp_min(1e-12)
            loss-=1.2*(w*torch.minimum(rr*ca,rr.clamp(.8,1.2)*ca)).sum(-1).mean()
        loss-=.004*dist.entropy().mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(g.policy.parameters(),.7);opt.step()
        with torch.no_grad():
            np_=g.policy(x,mask).softmax(-1)
            kl=float((op*(op.clamp_min(1e-12).log()-np_.clamp_min(1e-12).log())).sum(-1).mean())
        logs.append([float(loss.detach()),kl])
        if kl>.024:break
    cv=torch.optim.AdamW(g.value.parameters(),lr=.0007);tar=torch.tensor(rt,dtype=torch.float32)
    for _ in range(70):
        loss=torch.nn.functional.smooth_l1_loss(g.value(x),tar);cv.zero_grad();loss.backward();cv.step()
    after=parameter_hash(g.policy);assert after!=ph
    return dict(before=ph,after=after,seeds=[s for _,s in episodes],decisions=len(rows),optimizer_steps=len(logs),loss_kl=logs,paired_forks=len(forks),fork_burn_spread=delta,critic_loss=float(loss.detach()))
def jobs(stage,assignments,version):
    procs=[subprocess.Popen([sys.executable,'-m',__package__+'.episode',stage,str(s),a,str(version)]) for s,a in assignments]
    codes=[p.wait() for p in procs]
    if any(codes):raise RuntimeError(codes)
def main():
    torch.manual_seed(90417);torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    for stage in ['train','test']:
        for name in ['answers','inbox','runs']:(OUT/stage/name).mkdir(exist_ok=True,parents=True)
    config=dict(training=TRAIN,test=TEST,arms=ARMS,old_checkpoint=digest(OLD/'policy_2.pt'),fire_reward='minus new burned cells / 100, zero request cost',timeout=50,horizon=600,bands=[[0,9],[10,19],[20,29],[30,39],[40,50]],fork_horizon=160,planner='Independent session decisions on blind public observations, shared by exact observation hash, separate train and test stores',deployment='Both gates sample the masked policy using matched per-seed random streams',updates='one exact-behavior PPO update on four prior policy rollouts, then two batches of three fresh 600-step on-policy episodes, plus centered same-state action returns at five checkpoints per scene; final weights fixed before heldout results')
    manifest=OUT/'protocol.json'
    if manifest.exists():assert read(manifest)==json.loads(json.dumps(config))
    else:atomic(manifest,config)
    g=model.Gate();g.load_state_dict(torch.load(OLD/'policy_2.pt',map_location='cpu',weights_only=False)['model'])
    opt=torch.optim.Adam([p for p in g.policy.parameters() if p.requires_grad],lr=.001)
    for v in range(3):
        pt=OUT/f'policy_{v}.pt'
        if pt.exists():
            ck=torch.load(pt,map_location='cpu',weights_only=False);g.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);continue
        if v:jobs('train',[(s,'policy') for s in TRAIN[v-1]],v-1)
        pairs=[(OUT/'train',s) for s in TRAIN[v-1]] if v else [(OLD,s) for s in range(19220409,19220413)]
        log=update(g,opt,pairs,not v);atomic(OUT/f'update_{v}.json',log)
        tmp=pt.with_suffix('.tmp');torch.save(dict(model=g.state_dict(),optimizer=opt.state_dict(),policy_hash=parameter_hash(g.policy),version=v),tmp);tmp.replace(pt)
    atomic(OUT/'freeze.json',dict(checkpoint=digest(OUT/'policy_2.pt'),policy_hash=parameter_hash(g.policy)))
    for arms in [ ('rl','h3'), ('reference','old','policy') ]:
        jobs('test',[(s,a) for s in TEST for a in arms],2)
if __name__=='__main__':main()
