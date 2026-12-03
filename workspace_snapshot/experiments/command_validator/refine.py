"""Optional return-based offline RL refinement, before any held-out rollout.

Uses both actions' simulated returns, never human acceptance labels. The last
four *training* scenes control refinement; the new validation/test scenes remain
untouched. This is not an independent validation of the PPO initialization.
"""
import copy,json,shutil
import cloudpickle,numpy as np,torch
from .runner import ROOT,TRAIN
from .model import Validator
from ..mac_gate.model import parameter_hash

def main():
    torch.set_num_threads(1);torch.manual_seed(20261111)
    status=json.loads((ROOT/'status.json').read_text())
    assert status['phase']=='validation' and status['completed_train']==16 and status['completed_episodes']==16
    assert not (ROOT/'refinement.json').exists()
    rows=[]
    for l in (ROOT/'private/metrics.jsonl').read_text().splitlines():
        m=json.loads(l);assert m['phase']=='train'
        for r in json.loads((ROOT/'private'/m['key']/'validator_transitions.json').read_text()):
            r['seed']=m['seed'];rows.append(r)
    x=torch.tensor(np.array([r['features'] for r in rows]),dtype=torch.float32)
    pair=torch.tensor([r['paired_returns'] for r in rows],dtype=torch.float32)
    burns=torch.tensor([[q['burned'] for q in r['paired_metrics']] for r in rows])
    fit=torch.tensor([r['seed'] not in TRAIN[-4:] for r in rows]);hold=~fit
    model=Validator();checkpoint=torch.load(ROOT/'validator_frozen.pt',weights_only=False)
    model.load_state_dict(checkpoint['model']);original=copy.deepcopy(model.state_dict())
    with torch.no_grad():prior=model(x)[0].softmax(-1)
    advantage=((pair-pair.mean(-1,keepdim=True))/.01).clamp(-3,3)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.001)
    def score():
        with torch.no_grad():
            a=model(x)[0].argmax(-1);ids=torch.arange(len(rows))
            gain=pair[ids,a]-pair[:,1];bg=burns[:,1]-burns[ids,a]
            return dict(fit_gain=float(gain[fit].sum()),control_gain=float(gain[hold].sum()),
                control_burn_reduction=int(bg[hold].sum()),fit_rejects=int((a[fit]==0).sum()),
                control_rejects=int((a[hold]==0).sum()))
    base=score();best=copy.deepcopy(original);best_score=base;best_epoch=0;history=[]
    for epoch in range(1,401):
        logits,_,_=model(x);p=logits.softmax(-1)
        kl=(p*(p.clamp_min(1e-8).log()-prior.clamp_min(1e-8).log())).sum(-1)
        loss=-(p[fit]*advantage[fit]).sum(-1).mean()+.1*kl[fit].mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),.5);opt.step()
        if epoch%5==0:
            s=score();s.update(epoch=epoch,loss=float(loss.detach()),fit_kl=float(kl[fit].mean().detach()))
            history.append(s)
            if s['control_gain']>best_score['control_gain']+1e-6 and s['control_burn_reduction']>=base['control_burn_reduction'] and s['control_rejects']>0:
                best=copy.deepcopy(model.state_dict());best_score=s.copy();best_epoch=epoch
    model.load_state_dict(best)
    log=dict(method='offline expected action-return policy gradient after PPO; no human action labels',
        fit_seeds=TRAIN[:-4],refinement_control_seeds=TRAIN[-4:],new_validation_test_used=False,
        scope='80-step paired environment returns; control split is internal to original PPO training data',
        scale=.01,kl_coefficient=.1,lr=.0001,weight_decay=.001,epochs=400,
        selection='highest control paired return, no worse control burned cells, nontrivial rejection; otherwise retain PPO',
        original_hash=checkpoint['parameter_hash'],selected_hash=parameter_hash(model),selected_epoch=best_epoch,
        baseline=base,selected=best_score,history=history)
    (ROOT/'refinement.json').write_text(json.dumps(log,indent=2))
    if best_epoch:
        shutil.copy2(ROOT/'validator_frozen.pt',ROOT/'validator_ppo_frozen.pt')
        c=dict(checkpoint);c.update(model=model.state_dict(),parameter_hash=parameter_hash(model),post_ppo_refinement=True)
        c.pop('optimizer',None);torch.save(c,ROOT/'validator_frozen.pt')
        driver=cloudpickle.loads((ROOT/'private/driver.pkl').read_bytes());driver.validator.load_state_dict(model.state_dict())
        tmp=ROOT/'private/driver.tmp';tmp.write_bytes(cloudpickle.dumps(driver));tmp.replace(ROOT/'private/driver.pkl')
        status['validator_hash']=parameter_hash(model);status['post_ppo_refinement']=True
        (ROOT/'status.json').write_text(json.dumps(status))
    config=json.loads((ROOT/'config.json').read_text());config['post_ppo_refinement']={k:v for k,v in log.items() if k!='history'}
    config['final_model_hash']=parameter_hash(model);(ROOT/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in log.items() if k!='history'}))
if __name__=='__main__':main()
