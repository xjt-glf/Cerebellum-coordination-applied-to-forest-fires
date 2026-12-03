"""Fit a relational public-observation imitation model, using seed-based splits."""
import copy, json
from collections import Counter
import numpy as np
import torch
from .model import Gate, features_relational, parameter_hash
from .teacher import ROOT, OLD_ROOT

TRAIN_SEEDS=[19006000,19006002,19006003,19006004,19006005,19006006,19006007,19006008]
VAL_SEEDS=[19006001]

def main():
    torch.set_num_threads(1);torch.manual_seed(20261107)
    rows=[json.loads(s) for s in (ROOT/'expert_labels.jsonl').read_text().splitlines()]
    def tensors(seeds):
        r=[x for x in rows if x['seed'] in seeds]
        return torch.tensor(np.stack([features_relational(x['frame']) for x in r])),torch.tensor([int(x['choice']=='QR') for x in r])
    x,y=tensors(TRAIN_SEEDS);vx,vy=tensors(VAL_SEEDS)
    old=torch.load(OLD_ROOT/'gate_last.pt',map_location='cpu',weights_only=False)
    model=Gate(x.shape[1]); weights=copy.deepcopy(old['model']);first=weights['encoder.0.weight'];new=torch.zeros((first.shape[0],x.shape[1]));new[:,:first.shape[1]]=first;weights['encoder.0.weight']=new;model.load_state_dict(weights)
    optimizer=torch.optim.Adam(model.parameters(),lr=.0003,weight_decay=.001);best_loss=float('inf');patience=0;history=[];best=None;best_epoch=0
    for epoch in range(1,401):
        model.train();logits,_=model(x,torch.ones((len(x),2),dtype=torch.bool));loss=torch.nn.functional.cross_entropy(logits,y)
        optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),.5);optimizer.step()
        if epoch%5==0:
            model.eval()
            with torch.no_grad():
                l,_=model(vx,torch.ones((len(vx),2),dtype=torch.bool));v=float(torch.nn.functional.cross_entropy(l,vy));a=float((l.argmax(-1)==vy).float().mean())
            history.append(dict(epoch=epoch,train_loss=float(loss.detach()),val_loss=v,val_accuracy=a))
            if v<best_loss-1e-5:best_loss=v;best_epoch=epoch;best=copy.deepcopy(model.state_dict());patience=0
            else:
                patience+=1
                if patience>=12:break
    model.load_state_dict(best)
    def score(xx,yy):
        with torch.no_grad():p=model(xx,torch.ones((len(xx),2),dtype=torch.bool))[0].argmax(-1)
        return {'n':len(yy),'accuracy':float((p==yy).float().mean()),'labels':dict(Counter(map(str,yy.tolist()))),'predictions':dict(Counter(map(str,p.tolist())))}
    result={'method':'behavior cloning, not PPO','training_seeds':TRAIN_SEEDS,'validation_seeds':VAL_SEEDS,'previous_tests_now_in_training':[19006004,19006005,19006007,19006008],'features':'features_relational; only public frame; approximate geometry','feature_dim':x.shape[1],'epochs_run':epoch,'best_epoch':best_epoch,'history':history,'training':score(x,y),'validation_used_for_early_stopping':score(vx,vy),'checkpoint_hash':parameter_hash(model),'independent_test':'not yet run','limitations':['same assistant provided labels and planning','teacher labels are imperfect','cycle-level gate','legacy low-level actor has truth-derived inputs']}
    torch.save({'model':model.state_dict(),'dim':x.shape[1],'method':'behavior_cloning','feature_version':'relational-v2','train_seeds':TRAIN_SEEDS},ROOT/'gate_relational_v2.pt')
    (ROOT/'relational_v2_training.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='history'},indent=2))
if __name__=='__main__':main()
