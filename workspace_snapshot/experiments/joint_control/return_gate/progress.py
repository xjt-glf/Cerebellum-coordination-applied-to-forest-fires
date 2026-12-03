"""Read-only progress display for the frozen comparison; score only complete scenes."""
from statistics import mean
from .sealed import REGISTRY,FOLDER,verify
from .screen import STORE
from ..fire_gate.protocol import read


def status():
    if not (FOLDER/'candidate.json').exists():return dict(stage='development')
    ck=verify();name=ck['candidate'];config=read(REGISTRY)
    n=config['test_runs_per_seed'];arms=['rl','h3','always',name];finished=[]
    completed=0
    for s in config['sealed_test_seeds']:
        values={a:[] for a in arms};initial=set()
        for r in range(n):
            for a in arms:
                d=STORE/'runs'/f'{s}_-1_{r}_{a}'/'result.json'
                if not d.exists():continue
                m=read(d);initial.add(m['initial']);values[a].append(m);completed+=1
                if a==name:assert m['policy_hash']==ck['checkpoint_sha256']
        assert len(initial)<=1
        if any(len(v)!=n for v in values.values()):continue
        metrics={a:mean(v['burn'] for v in m) for a,m in values.items()}
        finished.append(dict(scene=s,**metrics,delta=metrics[name]-metrics['always']))
    return dict(completed_arm_rollouts=completed,expected_arm_rollouts=len(config['sealed_test_seeds'])*n*len(arms),finished=finished)


if __name__=='__main__':
    import json
    print(json.dumps(status()))
