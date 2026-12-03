"""Observable signs of a fleet-wide recharge or relay interruption."""
import argparse
import numpy as np
import torch
from .core import ROOT
from .fit import restore
from ..fire_gate.protocol import atomic,digest

NAMES=['charge_assignment','at_pad','depleted','relay_assignment','unique_single_link',
       'crew_without_link','minimum_reserve','second_lowest_reserve','second_highest_reserve',
       'reserve_dispersion','low_fleet_reserve','charging_x_low_coverage','charging_x_delay',
       'single_link_x_delay','no_observed_fire_x_low_coverage','coverage_decline_x_low_reserve']


def features(f):
    u=f['U'];p=f['P'];delay=f['delay_prediction']['mean']/50
    reserve=np.sort([v[6] for v in u]);charge=np.mean([v[4][0]==2 for v in u])
    links=np.array([sum(v[0] in drone[10] for drone in u) for v in p])
    low=np.mean(reserve<180);coverage=f['progress'][3]
    last=f['progress'][2];decline=max(0.,last-coverage) if last is not None else 0.
    return list(map(float,[charge,np.mean([v[7] for v in u]),np.mean([v[3]<=0 for v in u]),
        np.mean([v[4][0]==1 for v in u]),np.mean(links==1),np.mean(links==0),
        reserve[0]/600,reserve[1]/600,reserve[-2]/600,np.std(reserve)/300,low,charge*(1-coverage),
        charge*delay,np.mean(links==1)*delay,float(not f['F'])*(1-coverage),decline*low]))


def expand(source,name):
    dest=ROOT/'models'/f'{name}.pt';assert not dest.exists()
    p=restore(source)
    assert not p.get('geometry') and not p.get('fleet') and 'actor' in p
    n=len(NAMES)
    for key,add in [('center',[.4]*n),('scale',[.45]*n),('features',NAMES)]:
        p[key]=p[key]+add
    for key in ['coef','actor']:p[key]=[row+[0.]*n for row in p[key]]
    p.update(fleet=True,sample=True,exploration=.08)
    torch.save(p,dest);atomic(dest.with_suffix('.json'),dict(parent=source,
        parent_hash=digest(ROOT/'models'/f'{source}.pt'),new_features=NAMES,
        initial_policy='Same parent logits under zero residual; stochastic exploration during training',
        checkpoint=digest(dest)))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('source');ap.add_argument('name')
    o=ap.parse_args();expand(o.source,o.name)
