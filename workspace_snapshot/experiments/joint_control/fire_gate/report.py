"""Audit exact action semantics and export all prespecified held-out results."""
import csv,json
from collections import Counter
from statistics import mean
import numpy as np
from .protocol import *
from .planner import key,visible,decode
from ..three_action_model import ACTIONS
def lines(p):return [json.loads(s) for s in p.read_text().splitlines()]
def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def audit(stage,seed,arm,band):
    root=OUT/stage;dest=root/'runs'/f'{seed}_{arm}';m=read(dest/'result.json');private=dest/'private'/m['key']
    steps=read(private/'eval_steps.json');tr=read(private/'transitions.json');rq=read(private/'requests.json');ex=read(private/'execution_log.json')
    assert len(steps)==m['t']==600 and m['burned_cells']==steps[-1]['burned'] and m['band']==band
    assert [s['t'] for s in steps]==list(range(1,601)) and sum(x['duration'] for x in tr)==600
    assert all(a['end']==b['t'] for a,b in zip(tr,tr[1:])) and tr[0]['t']==0 and tr[-1]['end']==600
    assert abs(sum(x['reward'] for x in tr)+(m['burned_cells']-m['initial_burn'])/100)<1e-6
    logs=[];stats=Counter()
    if arm in ['rl','h3']:
        assert len(ex)==30 and all(x['source']==arm and x['duration']==20 for x in ex) and not rq
    else:
        sim=Banded(seed+70000,band)
        prompts=lines(dest/'public_prompts.jsonl');answers=lines(dest/'responses.jsonl')
        for t in tr:
            if t['action']==0:
                seg=[v for v in ex if t['t']<=v['t']<t['end']]
                assert t['duration']==min(20,600-t['t']) and len(seg)==1 and seg[0]['source']=='local_rl' and seg[0]['phase']=='local' and seg[0]['duration']==t['duration']
                stats['local_windows']+=1
        for p,a,q,t in zip(prompts,answers,rq,(v for v in tr if v['action']),strict=True):
            f=p['frame'];h=q['hash'];z=q['snapshot_t'];d=q['private_sample']['delay']
            assert f['t']==t['t']==z and q['choice']==ACTIONS[t['action']]
            assert p['ticket']==a['ticket']==q['ticket'] and key(visible(f))==p['context_sha256']==a['context_sha256']==h
            source=read(root/'answers'/h);assert source['observation']==visible(f) and source['plan']==decode(source['observation'],source['raw'],source['review'])==a['plan']
            assert sim.public(f)==f['delay_prediction'] and sim.sample(f,f['delay_prediction'])==q['private_sample']
            assert 10*band<=d<=10*band+(10 if band==4 else 9)
            assert all(q[k]==v for k,v in arrival(z,d,q['private_sample']['failure']).items())
            wait=[v for v in ex if z<=v['t']<z+q['wait']]
            assert sum(v['duration'] for v in wait)==q['wait'] and all(v['phase']=='waiting' for v in wait)
            assert t['end']==z+q['wait']+q['formal_steps']
            if wait:
                assert wait[0]['t']==z and all(v['t']+v['duration']==w['t'] for v,w in zip(wait,wait[1:]))
                assert wait[0]['orders']==f['wait_candidates'][q['choice']]
                if q['choice']=='QH':assert len(wait)==1 and wait[0]['source']=='hold_existing'
                else:assert all(v['source']=='local_rl' and v['duration']==min(20,z+q['wait']-v['t']) for v in wait)
            if arm=='reference':assert t['action']==(1 if t['mask'][1] else 2)
            stats[q['choice']]+=1
            logs.append(dict(stage=stage,seed=seed,arm=arm,ticket=q['ticket'],hash=h,t=z,choice=q['choice'],delay=d,wait=q['wait'],status=q['status'],command=source['raw'],review=source['review']))
    assert len(rq)==m['requests'] and sum(q['adopted'] for q in rq)==m['adopted']
    row=dict(seed=seed,band=f'{10*band}-{10*(band+1)}',arm=arm,burn=m['burned_cells'],exploration=m['mean_exploration'],coverage=m['cov_mean'],fusion=m['fusion'],requests=len(rq),adopted=m['adopted'],mean_delay=mean(l['delay'] for l in logs) if logs else '',low_delay=min((l['delay'] for l in logs),default=''),high_delay=max((l['delay'] for l in logs),default=''),L=stats['local_windows'],QH=stats['QH'],QR=stats['QR'],initial=m['initial_state_sha256'],actor_hash=m['policy_hash'])
    return row,steps,logs
def main():
    import torch
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    freeze=read(OUT/'freeze.json');assert freeze['checkpoint']==digest(OUT/'policy_2.pt')
    old=torch.load(OLD/'policy_2.pt',map_location='cpu',weights_only=False)['policy_hash']
    trainlogs=[]
    for batch in TRAIN:
        for s,b in batch.items():trainlogs+=audit('train',s,'policy',b)[2]
    rows=[];paired=[];logs=[];colors={'rl':'#4e719b','h3':'#3c885c','reference':'#bf7b23','old':'#967aa3','policy':'#ba334b'}
    fig,axes=plt.subplots(5,3,figsize=(12,12),layout='constrained',sharex=True)
    for i,(s,b) in enumerate(TEST.items()):
        by={}
        for arm in ARMS:
            r,steps,detail=audit('test',s,arm,b);rows.append(r);by[arm]=r;logs+=detail
            if arm in ('old','policy'):assert r['actor_hash']==(old if arm=='old' else freeze['policy_hash'])
            for j,k in enumerate(('burned','exploration','coverage')):
                ax=axes[i,j];v=np.asarray([x[k] for x in steps]);t=np.arange(1,601)
                ax.plot(t,v if j==0 else 100*np.cumsum(v)/t,label={'rl':'RL','h3':'H3','reference':'Always request','old':'Previous gate','policy':'Retrained gate'}[arm],color=colors[arm],ls={'rl':':','h3':'-.','reference':'--','old':':','policy':'-'}[arm],lw=1.6)
                ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2)
                if j==0:ax.set_ylabel(f'{s}\n{r["band"]} steps')
                if i==0:ax.set_title(['Fire-affected cells','Mean exploration (%)','Mean coverage (%)'][j])
                if i==4:ax.set_xlabel('Simulation step')
        assert len({k['initial'] for k in by.values()})==1
        paired.append(dict(seed=s,band=r['band'],**{a:x['burn'] for a,x in by.items()},delta_always=by['policy']['burn']-by['reference']['burn'],delta_old=by['policy']['burn']-by['old']['burn']))
    write('paired.csv',paired);write('all_metrics.csv',rows);write('test_orders.csv',logs);write('train_orders.csv',trainlogs)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside upper center',ncols=5,frameon=False)
    fig.savefig(OUT/'curves.png',dpi=150);plt.close(fig)
    summary={arm:{k:mean(v[k] for v in rows if v['arm']==arm) for k in ['burn','exploration','coverage','fusion','requests','adopted']} for arm in ARMS}
    atomic(OUT/'summary.json',dict(means=summary,paired=paired,distinct_test_plans=len({x['hash'] for x in logs}),test_requests=len(logs)))
    print(paired,summary)
if __name__=='__main__':main()
