"""Train the existing three-action policy on equal-horizon counterfactual returns."""
import json
import math
import numpy as np
import torch

from .weak_link_three import OUT
from . import request_value as rv, three_action_model as model, planning_loop as loop
from ..mac_gate import run
from ..mac_gate.model import parameter_hash


def train_one(rows,kl_weight,epochs):
    gate=model.Gate()
    base=torch.load(loop.SOURCE,map_location='cpu',weights_only=False)
    gate.load_state_dict(base['model'])
    x=torch.tensor([r['x'] for r in rows],dtype=torch.float32)
    mask=torch.tensor([r['mask'] for r in rows],dtype=torch.bool)
    q=torch.tensor([r['q'] for r in rows],dtype=torch.float32)
    with torch.no_grad():
        old_lp=gate.policy(x,mask).log_softmax(1)
        adv=(q-(q*old_lp.exp()).sum(1,keepdim=True)).clamp(-30,30)/4
    opt=torch.optim.AdamW((p for p in gate.policy.parameters() if p.requires_grad),lr=.001,weight_decay=.01)
    for _ in range(epochs):
        lp=gate.policy(x,mask).log_softmax(1);probs=lp.exp()
        kl=(probs*(lp-old_lp)).sum(1)
        loss=(-(probs*adv).sum(1)+kl_weight*kl).mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(gate.policy.parameters(),1.);opt.step()
    return gate


def test(gate,rows):
    x=torch.tensor([r['x'] for r in rows])
    mask=torch.tensor([r['mask'] for r in rows],dtype=torch.bool)
    q=np.array([r['q'] for r in rows])
    with torch.no_grad():p=gate.policy(x,mask).softmax(1).numpy()
    ref=np.array([v[1] if m[1] else v[2] for v,m in zip(q,mask)])
    return float(((q*p).sum(1)-ref).mean())


def main():
    torch.set_num_threads(1);torch.manual_seed(59)
    data=sum((json.loads((OUT/f'three_{s}.json').read_text()) for s in rv.TRAIN),[])
    settings=[]
    for kl in [.12,.6,2.]:
        for n in [20,60]:
            fold=[]
            for seed in rv.TRAIN:
                fit=[r for r in data if r['seed']!=seed]
                held=[r for r in data if r['seed']==seed]
                g=train_one(fit,kl,n)
                fold.append([test(g,[r for r in held if r['profile']==k]) for k in [0,-1,-2]])
            # Equal seed weight; both impaired training profiles provide two thirds of score.
            means=np.mean(fold,axis=1)
            settings.append(dict(kl_weight=kl,epochs=n,fold=fold,score=float(means.mean()-.25*means.std())))
    best=max(settings,key=lambda s:s['score'])
    gate=train_one(data,best['kl_weight'],best['epochs'])
    base=torch.load(loop.SOURCE,map_location='cpu',weights_only=False)
    checkpoint=dict(model=gate.state_dict(),model_hash=parameter_hash(gate),policy_hash=parameter_hash(gate.policy),
        parent=base['policy_hash'],actions=model.ACTIONS,algorithm='paired-rollout actor update with KL to frozen PPO')
    assert checkpoint['policy_hash']!=checkpoint['parent']
    torch.save(checkpoint,OUT/'gate.pt')
    run.atomic(OUT/'training.json',dict(examples=len(data),states=len(set(r['context'] for r in data)),settings=settings,
        selected=best,checkpoint_sha256=rv.digest(OUT/'gate.pt'),parent_sha256=rv.digest(loop.SOURCE),
        optimizer='AdamW; update original PPO policy actor/risk head; freeze other blocks; no heuristic action override',
        fold_order=rv.TRAIN,profile_order=[0,-1,-2]))
    print(len(data),best,flush=True)


if __name__=='__main__':main()
