"""Verify the paired evaluation logs and summarize ordinally, including ties."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from . import request_value as rv
from ..mac_gate import run


def load(p):
    return json.loads(p.read_text())


def report(three_actions=False):
    dst=rv.ROOT/'three_action' if three_actions else rv.ROOT
    dev=rv.ROOT/'development';rows=[];manifest=load(rv.ROOT/'network_design.json')
    for seed in manifest['development_seeds']:
        for profile in [0,-2]:
            pair=[]
            for arm in ['always','gate']:
                label='gate3' if three_actions and arm=='gate' else arm
                d=dev/f'{seed}_{label}_{profile}'
                m=load(d/'result.json');path=d/'private'/m['key']
                requests=load(path/'requests.json')
                transitions=load(path/'transitions.json')
                steps=load(path/'eval_steps.json')
                prompts=[json.loads(s) for s in (d/'public_prompts.jsonl').read_text().splitlines()]
                answers=[json.loads(s) for s in (d/'responses.jsonl').read_text().splitlines()]
                assert m['t']==len(steps)==600 and steps[-1]['burned']==m['burned_cells']
                assert m['requests']==len(requests)==len(prompts)==len(answers)
                assert sum(t['duration'] for t in transitions)==600
                for p,a,r in zip(prompts,answers,requests):
                    assert p['ticket']==a['ticket']==r['ticket'] and p['frame']['t']==r['snapshot_t']
                    assert p['context_sha256']==a['context_sha256']
                    cache=load(dev/'answers'/p['context_sha256']);assert a['plan']==cache['plan']
                    sim=rv.service(seed+70000,profile)
                    assert sim.sample(p['frame'],p['frame']['delay_prediction'])==r['private_sample']
                if three_actions and arm=='gate':
                    assert all((r['mask'][r['action']] and r['policy_hash']==m['policy_hash']) for r in transitions)
                    q=[r for r in transitions if r['action']]
                    assert len(q)==len(requests)
                    assert all(r['snapshot_t']==s['t'] and r['choice']==['L','QH','QR'][s['action']] for r,s in zip(requests,q))
                    assert all(r['duration']==min(5,600-r['t']) for r in transitions if not r['action'])
                    executed=load(path/'execution_log.json')
                    for qrec in requests:
                        begin=qrec['snapshot_t'];end=begin+qrec['wait']
                        waiting=[a for a in executed if begin<=a['t']<end and a['phase']=='waiting']
                        assert sum(a['duration'] for a in waiting)==qrec['wait']
                        assert all(a['controller']==qrec['choice'] for a in waiting)
                delays=[r['private_sample']['delay'] for r in requests]
                pair.append(m['initial_state_sha256'])
                rows.append(dict(seed=seed,profile='original' if profile==0 else 'bursty',arm=arm,
                     burn=m['burned_cells'],coverage=m['cov_mean'],exploration=m['mean_exploration'],fusion=m['fusion'],
                     requests=len(requests),successful=m['adopted'],timeout=sum(r['status']=='timeout' for r in requests),
                     mean_delay=np.mean(delays),p90_delay=float(np.quantile(delays,.9)),max_delay=max(delays),
                     L=sum(r['action']==0 for r in transitions),QH=sum(r['action']==1 for r in transitions),
                     QR=sum(r['action']==2 for r in transitions),policy_hash=m['policy_hash']))
            assert len(set(pair))==1
    with (dst/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    out={}
    for profile in ['original','bursty']:
        always=[r for r in rows if r['profile']==profile and r['arm']=='always']
        gate=[r for r in rows if r['profile']==profile and r['arm']=='gate']
        diffs=[g['burn']-a['burn'] for a,g in zip(always,gate)]
        wins=sum(d<0 for d in diffs)
        ci=binomtest(wins,len(gate)).proportion_ci()
        out[profile]=dict(differences=diffs,wins=wins,ties=diffs.count(0),losses=sum(d>0 for d in diffs),
                          ci95=[ci.low,ci.high],mean_delta=float(np.mean(diffs)),
                          always={k:float(np.mean([r[k] for r in always])) for k in ['coverage','exploration','fusion','burn','requests','mean_delay']},
                          gate={k:float(np.mean([r[k] for r in gate])) for k in ['coverage','exploration','fusion','burn','requests','mean_delay']})
    run.atomic(dst/'summary.json',out)
    print(json.dumps(out,indent=1))


if __name__=='__main__':
    import sys
    report('--three' in sys.argv)
