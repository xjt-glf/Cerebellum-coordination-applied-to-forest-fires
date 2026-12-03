"""Provisional behavior cloning: split by scene, report both classes honestly."""
import json
import copy
from collections import Counter
import numpy as np
import torch
from .model import Gate
from .teacher import ROOT, OLD_ROOT

def main():
    torch.set_num_threads(1);torch.manual_seed(20261107)
    rows=[json.loads(s) for s in (ROOT/'expert_labels.jsonl').read_text().splitlines()]
    train_seeds=[19006000,19006002,19006003,19006004,19006005,19006006]
    train=[r for r in rows if r['seed'] in train_seeds]
    val=[r for r in rows if r['seed']==19006001]
    assert len(train)>=20 and len(val)>=10
    def tensors(rs):return torch.tensor(np.array([r['features'] for r in rs]),dtype=torch.float32),torch.tensor([int(r['choice']=='QR') for r in rs])
    x,y=tensors(train);vx,vy=tensors(val)
    checkpoint=torch.load(OLD_ROOT/'gate_last.pt',map_location='cpu',weights_only=False)
    model=Gate(checkpoint['dim']);model.load_state_dict(checkpoint['model'])
    opt=torch.optim.Adam(model.parameters(),lr=.0003,weight_decay=.001)
    best=None; best_loss=float('inf'); best_epoch=0; history=[]; patience=0
    train_mask=torch.ones((len(x),2),dtype=torch.bool);val_mask=torch.ones((len(vx),2),dtype=torch.bool)
    for epoch in range(1,401):
        model.train();logits,_=model(x,train_mask);loss=torch.nn.functional.cross_entropy(logits,y)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),.5);opt.step()
        if epoch%5==0:
            model.eval()
            with torch.no_grad():
                vl,_=model(vx,val_mask);val_loss=float(torch.nn.functional.cross_entropy(vl,vy));acc=float((vl.argmax(-1)==vy).float().mean())
            history.append(dict(epoch=epoch,train_loss=float(loss.detach()),validation_loss=val_loss,validation_accuracy=acc))
            if val_loss < best_loss-1e-5:
                best_loss=val_loss;best_epoch=epoch;best=copy.deepcopy(model.state_dict());patience=0
            else:
                patience+=1
                if patience>=12:break
    model.load_state_dict(best)
    def score(x,y):
        with torch.no_grad():
            logits,_=model(x,torch.ones((len(x),2),dtype=torch.bool));probs=logits.softmax(-1)[:,1];pred=probs>=.5
        return dict(n=len(y),accuracy=float((pred==y).float().mean()),labels=Counter(map(str,y.tolist())),predictions=Counter(map(str,pred.int().tolist())),request_probability_min=float(probs.min()),request_probability_max=float(probs.max()))
    result=dict(method='behavior cloning; not PPO',epochs_run=epoch,best_epoch=best_epoch,learning_rate=.0003,validation_early_stopping=True,history=history,train_seeds=train_seeds,validation_seed=19006001,validation_partial=not (ROOT/'private/366195db99/metrics.json').exists(),
        training=score(x,y),validation=score(vx,vy),caveat='Provisional early fit; validation contains one correlated trajectory; no claims of learned delay tradeoff or deployment readiness.')
    torch.save(dict(model=model.state_dict(),dim=checkpoint['dim'],method='behavior_cloning',train_seeds=train_seeds),ROOT/'gate_imitation_provisional.pt')
    (ROOT/'imitation_provisional.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
