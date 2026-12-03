"""Scene-split fitted paired action-value RL, with explicit validation selection."""
import argparse,copy,hashlib,json,math,time
from pathlib import Path
import numpy as np
import torch
from .diagnose import ROOT
from .value_model import encode,batch,ActionValue

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--wait',action='store_true');ap.add_argument('--epochs',type=int,default=1500);a=ap.parse_args()
    torch.set_num_threads(1)
    config=json.loads((ROOT/'DATA_PROTOCOL.json').read_text());seeds=config['fit_seeds']+config['selection_seeds']
    while not all((ROOT/'data'/f'{s}.json').exists() for s in seeds):
        if not a.wait:raise RuntimeError('Collection incomplete')
        time.sleep(5)
    dest=ROOT/'value_verifier_frozen.pt';assert not dest.exists(),'Do not silently overwrite a frozen candidate'
    rows=[r for s in seeds for r in json.loads((ROOT/'data'/f'{s}.json').read_text())]
    examples=[encode(r['request'],r['arrival'],r['plan'],r['elapsed']) for r in rows]
    xx=batch(examples);shapes=[x.shape for x in examples[0]];fit=np.array([r['seed'] in config['fit_seeds'] for r in rows]);hold=~fit
    sid=np.array([r['seed'] for r in rows]);hs=['160','600']
    gains=np.array([[100*(r['outcomes'][1][h]['return_']-r['outcomes'][0][h]['return_']) for h in hs] for r in rows])
    fire_gains=np.array([[r['outcomes'][0][h]['burned']-r['outcomes'][1][h]['burned'] for h in hs] for r in rows])
    target=torch.tensor(gains/10,dtype=torch.float32)
    models=[];weights=[]
    for i in range(3):
        torch.manual_seed(20261111+i);m=ActionValue(shapes);models.append(m)
        draw=np.random.default_rng(20261111+i).choice(config['fit_seeds'],len(config['fit_seeds']),replace=True)
        w=np.array([sum(draw==s)/sum(sid==s) for s in sid],float)
        w*=1+np.minimum(np.abs(gains).mean(1)/5,4)
        w[hold]=0;w/=w.sum();weights.append(torch.tensor(w,dtype=torch.float32))
    opt=torch.optim.AdamW([p for m in models for p in m.parameters()],lr=.001,weight_decay=.001)
    def predictions():
        with torch.no_grad():return np.array([m(*xx).numpy()*10 for m in models])
    def score(pred,margin,uncertainty,mask):
        z=pred.mean(-1);reject=z.mean(0)+uncertainty*z.std(0)<-margin
        gain=-gains.mean(1)*reject;fg=-fire_gains[:,1]*reject
        per=[dict(seed=int(s),gain=float(gain[(sid==s)&mask].mean()),fire_gain=float(fg[(sid==s)&mask].mean()),
                  rejected=int(reject[(sid==s)&mask].sum())) for s in sorted(set(sid[mask]))]
        return dict(mean_return_gain=float(np.mean([p['gain'] for p in per])),
            mean_fire_gain=float(np.mean([p['fire_gain'] for p in per])),
            rejects=int(reject[mask].sum()),worst_seed_fire_gain=min(p['fire_gain'] for p in per),scenes=per)
    best_key=(0.,0.);best=None;history=[];initial=predictions()
    for epoch in range(1,a.epochs+1):
        lr=.0001+.0009*.5*(1+math.cos(math.pi*(epoch-1)/a.epochs))
        for g in opt.param_groups:g['lr']=lr
        loss=0
        for m,w in zip(models,weights):
            pred=m(*xx)
            per=torch.nn.functional.smooth_l1_loss(pred,target,reduction='none',beta=.5).mean(1)
            loss=loss+(per*w).sum()
        opt.zero_grad();loss.backward();gn=torch.nn.utils.clip_grad_norm_([p for m in models for p in m.parameters()],2.);opt.step()
        if epoch%25!=0 and epoch!=a.epochs:continue
        pred=predictions();candidates=[]
        for margin in [0.,.25,.5,1.,2.,4.]:
            for uncertainty in [0.,.5,1.]:
                s=score(pred,margin,uncertainty,hold);s.update(margin=margin,uncertainty=uncertainty)
                candidates.append(s)
                key=(s['mean_fire_gain'],s['mean_return_gain'])
                # Prespecified development guard: positive task gain, no large
                # single-scene mean deterioration. Fresh tests remain untouched.
                if key>best_key and s['mean_return_gain']>0 and s['worst_seed_fire_gain']>=-1:
                    best_key=key;best=dict(epoch=epoch,policy=dict(margin=margin,uncertainty=uncertainty),validation=s,
                        models=[copy.deepcopy(m.state_dict()) for m in models])
        corr=lambda mask:float(np.corrcoef(pred.mean((0,2))[mask],gains.mean(1)[mask])[0,1])
        log=dict(epoch=epoch,loss=float(loss.detach()),grad_norm=float(gn),fit_advantage_correlation=corr(fit),
            selection_advantage_correlation=corr(hold),best_epoch=best['epoch'] if best else None,
            best_fire_gain=best_key[0],best_task_gain=best_key[1],best_candidate=max(candidates,key=lambda z:(z['mean_fire_gain'],z['mean_return_gain'])))
        history.append(log)
        with (ROOT/'value_training_updates.jsonl').open('a') as h:h.write(json.dumps(log)+'\n')
        if epoch%100==0:print(json.dumps({k:v for k,v in log.items() if k!='best_candidate'}),flush=True)
    if best is None:
        best=dict(epoch=a.epochs,models=[m.state_dict() for m in models],policy=dict(margin=1e9,uncertainty=1.),validation=None)
    for m,state in zip(models,best['models']):m.load_state_dict(state)
    pred=predictions();selection=score(pred,**best['policy'],mask=hold);fitting=score(pred,**best['policy'],mask=fit)
    ck=dict(models=best['models'],shapes=shapes,policy=best['policy'],selected_epoch=best['epoch'],
        method='Offline Monte Carlo action-value reinforcement learning; both actions have simulated returns; no human action labels; not on-policy PPO',
        reward='Same physical task reward as original verifier, represented in 0.01-return units',
        fit_seeds=config['fit_seeds'],selection_seeds=config['selection_seeds'],fresh_test_seeds=config['fresh_test_seeds'],
        samples=len(rows),fit_samples=int(fit.sum()),selection_samples=int(hold.sum()),
        optimizer_steps=a.epochs,ensemble_size=3,loss='scene-bootstrap, impact-weighted Huber loss on paired advantage',
        validation=selection,fit=fitting,gate_frozen=True,
        limits=['RL-only continuation approximates future PPO/LLM','scene-correlated delay variants','selection is development, not final evaluation'])
    torch.save(ck,dest)
    report={k:v for k,v in ck.items() if k not in ['models']};report['checkpoint_sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
    report['initial_to_final_prediction_l1']=float(np.abs(initial-pred).mean())
    (ROOT/'value_training_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)

if __name__=='__main__':main()
