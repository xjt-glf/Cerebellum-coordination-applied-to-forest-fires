"""Check each full episode against its request-time frames, shared timing and planner record."""
import csv
import json
from collections import defaultdict
from statistics import mean
from .screen import STORE, ROOT
from .core import state
from ..fire_gate import planner
from ..fire_gate.protocol import Banded,arrival,read,atomic
from ...mac_gate.latency import Latency,timing
import numpy as np


def audit(directory):
    m=read(directory/'result.json')
    steps=read(directory/'steps.json'); seq=read(directory/'decisions.json'); requests=read(directory/'requests.json')
    ex=read(directory/'execution.json')
    assert [s['t'] for s in steps]==list(range(1,601)) and steps[-1]['burned']==m['burn']
    assert abs(np.mean([s['coverage'] for s in steps])-m['coverage'])<1e-8
    assert abs(np.mean([s['exploration'] for s in steps])-m['exploration'])<1e-8
    if m['arm'] in ['rl','h3']:
        assert not seq and not requests
        if (directory/'reuse.json').exists():
            link=read(directory/'reuse.json')
            origin=directory.parent/link['origin']
            from ..fire_gate.protocol import digest
            assert digest(origin/'steps.json')==link['steps_sha256']==digest(directory/'steps.json')
            source=read(origin/'result.json')
            assert all(source[k]==m[k] for k in ['seed','arm','initial','burn','policy_hash'])
        return m
    frames=read(directory/'public.json')
    assert len(seq)==len(frames) and seq[0]['t']==0 and seq[-1]['end']==600
    assert all(a['end']==b['t'] for a,b in zip(seq,seq[1:]))
    network_seed=m['seed']+70000+1_000_003*m['repeat']
    service=Latency(network_seed) if m['band']==-1 else Banded(network_seed,m['band'])
    by={q['t']:q for q in requests}
    for r,f in zip(seq,frames,strict=True):
        t=r['t'];assert f['t']==t and np.allclose(r['x'][:25],state(f))
        if r.get('state_family')=='fleet':
            from .fleet import features
            assert np.allclose(r['x'][25:],features(f))
        elif len(r['x'])>25:
            from .geometry import features
            assert np.allclose(r['x'][25:49],features(f))
        if len(r['x'])>49:
            from .crew import features
            assert np.allclose(r['x'][49:],features(f))
        if 'opening_input' in r:
            from .opening import public_inputs
            assert t==0 and np.allclose(r['opening_input'],public_inputs(f))
        assert service.public(f)==f['delay_prediction']
        if r['action']==0:
            assert t not in by and r['end']==min(600,t+20)
            local=[s for s in ex if t<=s['t']<r['end']]
            assert len(local)==1 and local[0]['source']=='local_rl' and local[0]['duration']==r['end']-t
            continue
        q=by[t];h=planner.key(planner.visible(f));answer=read(STORE/'answers'/h)
        assert h==q['hash']==answer['hash']
        if STORE.name=='sol':assert answer['author_model']=='gpt-6.1-sol' and answer['shard']==int(h[:8],16)%3
        assert planner.decode(answer['observation'],answer['raw'],answer['plan']['review'])==answer['plan']
        sample=service.sample(f,f['delay_prediction'])
        assert sample==q['sample']
        tm=(timing if m['band']==-1 else arrival)(t,sample['delay'],sample['failure'])
        assert all(q[k]==v for k,v in tm.items()) and r['end']==t+q['wait']+q['formal_steps']
        wait=[x for x in ex if t<=x['t']<t+q['wait']]
        assert sum(x['duration'] for x in wait)==q['wait']
        if wait:
            orders=f['wait_candidates']['QR' if r['action']==2 else 'QH']
            assert orders==wait[0]['orders']
        if r['action']==1:assert len(wait)<=1 and all(x['source']=='hold_existing' for x in wait)
        else:assert all(x['source']=='local_rl' and x['duration']==min(20,t+q['wait']-x['t']) for x in wait)
        if m['arm'] in ('always','forced_always'):
            assert r['action']==(1 if r['mask'][1] else 2)
    assert len(requests)==m['requests']==sum(r['action']!=0 for r in seq)
    assert m['adopted']==sum(r['accepted'] for r in requests)
    return m


def main():
    rows=[]
    for f in sorted((STORE/'runs').glob('*/result.json')):
        rows.append(audit(f.parent))
    if not rows:return
    by=defaultdict(dict)
    for m in rows:by[m['seed'],m['band'],m['repeat']][m['arm']]=m
    cells=[]
    for (seed,band,repeat),d in by.items():
        assert len({v['initial'] for v in d.values()})==1
        if not {'always','rl','h3'}<=d.keys():continue
        for a,c in d.items():
            if a in ('always','rl','h3','forced_local','forced_always'):continue
            controls=[d[arm]['burn'] for arm in ('always','rl','h3')]
            cells.append(dict(seed=seed,band=band,repeat=repeat,arm=a,burn=c['burn'],
                 always=controls[0],rl=controls[1],h3=controls[2],delta_always=c['burn']-controls[0],
                 delta_best=c['burn']-min(controls),coverage=c['coverage'],delta_coverage=c['coverage']-d['always']['coverage'],
                 exploration=c['exploration'],fusion=(c['coverage']+c['exploration'])/2,
                 requests=c['requests'],always_requests=d['always']['requests']))
    for file,items in [('runs.csv',rows),('paired.csv',cells)]:
        if not items:continue
        tmp=STORE/(file+'.tmp')
        with tmp.open('w') as fh:
            w=csv.DictWriter(fh,fieldnames=items[0].keys());w.writeheader();w.writerows(items)
        tmp.replace(STORE/file)
    print('Validated',len(rows),'episodes,',len(cells),'candidate-control pairs.')


if __name__=='__main__':main()
