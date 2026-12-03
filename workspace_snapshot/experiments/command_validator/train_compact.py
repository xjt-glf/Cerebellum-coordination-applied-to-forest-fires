"""Regularized linear action-value networks; scene-separated development only."""
import hashlib,json
import numpy as np
import torch
from .diagnose import ROOT
from .compact_value import features,CompactValue

def main():
    torch.set_num_threads(1)
    config=json.loads((ROOT/'DATA_PROTOCOL.json').read_text());rows=[r for s in config['fit_seeds']+config['selection_seeds'] for r in json.loads((ROOT/'data'/f'{s}.json').read_text())]
    xx=np.array([features(r['request'],r['arrival'],r['plan'],r['elapsed']) for r in rows]);x=(xx[:,1]-xx[:,0]).astype(float)
    sid=np.array([r['seed'] for r in rows]);fit=np.isin(sid,config['fit_seeds']);hold=~fit
    scale=np.maximum(np.sqrt(np.mean(x[fit]**2,axis=0)),.03);x=x/scale
    fg=np.array([r['outcomes'][1]['600']['burned']-r['outcomes'][0]['600']['burned'] for r in rows])
    gain=np.array([100*(r['outcomes'][0]['600']['return_']-r['outcomes'][1]['600']['return_']) for r in rows])
    def score(reject,mask):
        per=[dict(seed=int(s),gain=float((gain*reject)[sid==s].mean()),fire_gain=float((fg*reject)[sid==s].mean()),rejected=int(reject[sid==s].sum())) for s in sorted(set(sid[mask]))]
        return dict(mean_return_gain=float(np.mean([r['gain'] for r in per])),mean_fire_gain=float(np.mean([r['fire_gain'] for r in per])),
            rejects=int(reject[mask].sum()),worst_seed_fire_gain=min(r['fire_gain'] for r in per),scenes=per)
    best=None;key_best=(0.,0.);logs=[]
    for hs in [('80','160'),('160','600')]:
        y=np.array([[100*(r['outcomes'][1][h]['return_']-r['outcomes'][0][h]['return_']) for h in hs] for r in rows])
        for alpha in [3.,10.,30.,100.,300.,1000.]:
            models=[];pred=[]
            for member in range(3):
                draw=np.random.default_rng(20261112+member).choice(config['fit_seeds'],len(config['fit_seeds']),replace=True)
                w=np.array([sum(draw==s)/sum(sid==s) for s in sid]);w*=fit.sum()/w.sum()
                coef=np.linalg.solve(x.T@(w[:,None]*x)+alpha*np.eye(x.shape[1]),x.T@(w[:,None]*y))
                model=CompactValue(x.shape[1]);model.scale.copy_(torch.from_numpy(scale));model.head.weight.data.copy_(torch.from_numpy(coef.T));models.append(model.state_dict());pred.append(x@coef)
            pred=np.array(pred);z=pred.mean(-1);mean=z.mean(0);std=z.std(0)
            selected=None
            for margin in [0.,.25,.5,1.,2.,4.]:
                for uncertainty in [0.,.5,1.,2.]:
                    reject=mean+uncertainty*std < -margin;v=score(reject,hold);t=score(reject,fit);key=(v['mean_fire_gain'],v['mean_return_gain'])
                    if key>key_best and v['mean_return_gain']>0 and v['worst_seed_fire_gain']>=0 and t['mean_return_gain']>0 and t['mean_fire_gain']>=0:
                        key_best=key;best=dict(models=models,features=x.shape[1],policy=dict(margin=margin,uncertainty=uncertainty),validation=v,fit=t,alpha=alpha,horizons=hs,
                            fit_advantage_correlation=float(np.corrcoef(mean[fit],y.mean(1)[fit])[0,1]),selection_advantage_correlation=float(np.corrcoef(mean[hold],y.mean(1)[hold])[0,1]))
                        selected=True
            logs.append(dict(horizons=hs,alpha=alpha,fit_correlation=float(np.corrcoef(mean[fit],y.mean(1)[fit])[0,1]),
                selection_correlation=float(np.corrcoef(mean[hold],y.mean(1)[hold])[0,1]),improved=bool(selected),best_key=key_best))
    (ROOT/'compact_search.json').write_text(json.dumps(logs,indent=2));assert best,'No candidate passed fit and scene-held-out safeguards'
    dest=ROOT/'compact_value_verifier_frozen.pt';assert not dest.exists()
    best.update(architecture='linear action-value network on public geometric features',method='Offline paired Monte Carlo action-value reinforcement learning; ridge-regularized value fitting; no human action labels; not PPO',
        fit_seeds=config['fit_seeds'],selection_seeds=config['selection_seeds'],fresh_test_seeds=config['fresh_test_seeds'],samples=len(rows),fit_samples=int(fit.sum()),selection_samples=int(hold.sum()),ensemble_size=3,
        linear_fits=36,optimizer_steps=0,selected_epoch=None,gate_frozen=True,
        development='Two horizon choices x six regularization strengths; three scene-bootstrap members. Threshold selection requires positive fit and development task/burn gains; no negative development scene mean burn gain.',
        limits=['Fixed RL continuation differs from future PPO/LLM','Four development scenes; correlated variants','Not a calibrated correctness probability'])
    torch.save(best,dest);report={k:v for k,v in best.items() if k!='models'};report['checkpoint_sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
    (ROOT/'compact_training_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
