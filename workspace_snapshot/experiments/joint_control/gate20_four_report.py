"""Audit the four-arm rollouts, export all endpoints and draw 600-step curves."""
import csv
import json

import numpy as np
from matplotlib import use
use('Agg')
from matplotlib import pyplot as plt

from . import gate20_four_eval as trial
from .gate20 import read
from . import request_value as rv
from .three_action_report import digest
from ..mac_gate import run
from ..mac_gate.latency import timing

LABELS={'rl':'Pure RL','h3':'H3','reference':'Always request','policy':'PPO gate'}
COLORS={'rl':'#536680','h3':'#52916f','reference':'#ba8437','policy':'#b53c4e'}


def audit(seed,arm):
    dest=trial.OUT/'runs'/f'{seed}_{arm}'
    m=read(dest/'result.json')
    path=dest/'private'/m['key']
    steps=read(path/'eval_steps.json')
    choices=read(path/'transitions.json')
    requests=read(path/'requests.json')
    execution=read(path/'execution_log.json')
    assert m['t']==len(steps)==600 and [s['t'] for s in steps]==list(range(1,601))
    assert m['seed']==seed and m['mode']==arm and m['profile']==trial.PROFILE
    assert m['environment_version']==trial.gate.VERSION and m['burned_cells']==steps[-1]['burned']
    assert m['requests']==len(requests) and np.all(np.diff([s['burned'] for s in steps])>=0)
    cov=np.mean([s['coverage'] for s in steps]);exp=np.mean([s['exploration'] for s in steps])
    assert np.allclose([m['cov_mean'],m['mean_exploration'],m['fusion']],[cov,exp,(cov+exp)/2])
    assert sum(c['duration'] for c in choices)==600
    if arm in ('rl','h3'):
        assert not requests and len(choices)==len(execution)==30
        assert all(x['duration']==20 and x['source']==arm for x in execution)
        assert m['policy_hash']==arm
    else:
        prompts=[json.loads(s) for s in (dest/'public_prompts.jsonl').read_text().splitlines()]
        answers=[json.loads(s) for s in (dest/'responses.jsonl').read_text().splitlines()]
        sim=rv.service(seed+70000,trial.PROFILE)
        for c in choices:
            if c['action']==0:assert c['duration']==min(20,600-c['t'])
        for p,a,r,c in zip(prompts,answers,requests,(c for c in choices if c['action']),strict=True):
            f=p['frame'];t=f['t']
            assert p['context_sha256']==a['context_sha256'] and p['ticket']==r['ticket']==a['ticket']
            assert trial.train.sha(dict(protocol_version=p['protocol_version'],frame=f))==p['context_sha256']
            assert a['plan']==read(trial.OUT/'answers'/p['context_sha256'])['plan']
            assert r['choice']==trial.gate.model.ACTIONS[c['action']] and t==r['snapshot_t']==c['t']
            sample=sim.sample(f,f['delay_prediction']);assert sample==r['private_sample']
            expected=timing(t,sample['delay'],sample['failure'])
            assert all(r[k]==v for k,v in expected.items())
            wait=[x for x in execution if t<=x['t']<t+r['wait'] and x['phase']=='waiting']
            assert sum(w['duration'] for w in wait)==r['wait'] and all(w['controller']==r['choice'] for w in wait)
            assert wait[0]['orders']==f['wait']
            if r['choice']=='QH':assert len(wait)==1 and wait[0]['source']=='hold_existing'
            else:assert all(w['source']=='local_rl' and w['duration']<=20 for w in wait)
            if arm=='reference':assert c['action']==(1 if c['mask'][1] else 2)
    row=dict(seed=seed,arm=arm,burned=m['burned_cells'],mean_exploration=exp,mean_coverage=cov,
             fusion=m['fusion'],requests=m['requests'],adopted=m['adopted'],failed=m['failed'],
             mean_sampled_delay=np.mean([r['private_sample']['delay'] for r in requests]) if requests else '',
             initial_state_sha256=m['initial_state_sha256'],policy_hash=m['policy_hash'])
    return row,steps


def write_csv(file,rows):
    with file.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


def main():
    out=trial.OUT
    manifest=read(out/'protocol.json')
    assert digest(out/'policy_2.pt')==digest(trial.SOURCE/'policy_2.pt')==manifest['checkpoint_sha256']
    frozen=trial.torch.load(out/'policy_2.pt',map_location='cpu',weights_only=False)['policy_hash']
    fig,axes=plt.subplots(3,3,figsize=(12,8.2),sharex=True,layout='constrained')
    rows=[];diffs=[]
    for i,seed in enumerate(trial.SEEDS):
        paired={}
        for arm in trial.ARMS:
            r,s=audit(seed,arm);rows.append(r);paired[arm]=r
            if arm in ('policy','reference'):assert r['policy_hash']==frozen
            t=np.arange(1,601)
            for j,k in enumerate(['burned','exploration','coverage']):
                y=[p[k] for p in s]
                if j:y=100*np.cumsum(y)/t
                ax=axes[i,j]
                ax.plot(t,y,label=LABELS[arm],color=COLORS[arm],lw=1.9 if arm=='policy' else 1.4,
                        ls={'rl':':','h3':'-.','reference':'--','policy':'-'}[arm])
                ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.18)
                if i==0:ax.set_title(['Fire-affected cells','Mean exploration (%)','Mean coverage (%)'][j])
                if j==0:ax.set_ylabel(f'Seed {seed}')
                if i==2:ax.set_xlabel('Simulation step')
        assert len({r['initial_state_sha256'] for r in paired.values()})==1
        diffs.append(paired['policy']['burned']-paired['reference']['burned'])
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncols=4,frameon=False)
    fig.savefig(out/'four_arm_curves.png',dpi=165);plt.close(fig)
    write_csv(out/'four_arm_results.csv',rows)
    avgs=[]
    for arm in trial.ARMS:
        selected=[r for r in rows if r['arm']==arm]
        avgs.append(dict(arm=arm,**{k:float(np.mean([r[k] for r in selected])) for k in
                         ('burned','mean_exploration','mean_coverage','fusion','requests')}))
    write_csv(out/'arm_means.csv',avgs)
    with (trial.SOURCE/'comparison.csv').open() as f:old=list(csv.DictReader(f))
    assert {int(r['seed']) for r in old}.isdisjoint(trial.SEEDS)
    combined=[int(r['delta']) for r in old]+diffs
    run.atomic(out/'summary.json',dict(seeds=trial.SEEDS,gate_minus_always=diffs,wins=sum(d<0 for d in diffs),
        ties=diffs.count(0),mean_delta=float(np.mean(diffs)),means=avgs,
        combined_seeds=len(combined),combined_wins=sum(d<0 for d in combined),
        combined_ties=combined.count(0),combined_mean_delta=float(np.mean(combined))))


if __name__=='__main__':main()
