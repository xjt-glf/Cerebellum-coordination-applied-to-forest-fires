"""Describe learned schedule sensitivity on identical local roll-ins at two delays."""
import argparse
from collections import defaultdict
from .screen import STORE
from .core import ROOT
from .fit import restore, choose
from .geometry import features as geometry
from .crew import features as crew
from ..fire_gate.protocol import read, atomic


def audit(names):
    groups=defaultdict(list)
    for f in (STORE/'branches').glob('*.json'):
        r=read(f);groups[r['seed'],r['t']].append(r)
    result=[]
    for (seed,t),rows in sorted(groups.items()):
        if len(rows)<2:continue
        pair=sorted(rows,key=lambda r:r['band'])
        assert len(pair)==2
        frames=[read(STORE/'answers'/r['hash'])['observation'] for r in pair]
        assert all(frames[0][k]==frames[1][k] for k in frames[0] if k!='delay_prediction')
        assert pair[0]['returns'][0]['burn']==pair[1]['returns'][0]['burn']
        item=dict(scene=seed,t=t,bands=[r['band'] for r in pair],
                  expected_delay=[f['delay_prediction']['mean'] for f in frames],
                  terminal_action_cost=[[v['burn'] if v is not None else None for v in r['returns']] for r in pair])
        for name in names:
            ck=restore(name);actions=[]
            for r,f in zip(pair,frames):
                x=r['x']+(geometry(f) if ck.get('geometry') else [])+(crew(f) if ck.get('crew_context') else [])
                actions.append(choose(ck,x,[v is not None for v in r['returns']])[0])
            item[name]=actions
        result.append(item)
    dest=STORE/'development';dest.mkdir(exist_ok=True)
    atomic(dest/'matched_training_delay.json',dict(scope='Training mechanism diagnosis on two real service profiles at an identical local roll-in. Planner may adapt the order to its forecast. No holdout performance inference.',pairs=result))
    return len(result)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('models',nargs='+');print(audit(ap.parse_args().models))
