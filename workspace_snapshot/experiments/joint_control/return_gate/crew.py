"""Public indicators of ongoing autonomous and remotely ordered suppression."""
import numpy as np
from scipy.spatial.distance import cdist

NAMES=['autonomous_goal','autonomous_goal_close','autonomous_goal_far','remote_blocked',
       'remote_in_motion','recent_fallback','west_east_assignment_gap','fire_with_no_crew_goal',
       'fire_with_no_close_crew','distinct_known_fronts_targeted','crew_goal_collocation',
       'positive_mission_progress','negative_mission_progress','delay_times_autonomous_goal',
       'delay_times_remote_blocked','delay_times_fire_unstaffed']


def features(f):
    p=f['P'];fronts=f['F'];mu=f['delay_prediction']['mean']/50
    auto=[v for v in p if v[5]=='auto' and v[7] is not None]
    targets=[v[7] for v in p if v[7] is not None]
    distances=[np.linalg.norm(np.subtract(v[1:3],v[7])) for v in auto]
    blocked=np.mean([v[6] in ('blocked','waiting_information') for v in p])
    cells=np.array([v[2] for v in fronts],float)
    if len(fronts):
        centers=np.array([v[:2] for v in fronts])
        # Each person's destination counts, including targets chosen by the autonomous motion model.
        served=(cdist(centers,targets).min(1)<18) if targets else np.zeros(len(fronts),bool)
        nearby=cdist(centers,[v[1:3] for v in p]).min(1)<18
        unassigned=float(cells[~served].sum()/max(1,cells.sum()))
        no_crew=float(cells[~nearby].sum()/max(1,cells.sum()))
        imbalance=abs(np.average(centers[:,0],weights=cells)-np.mean([v[1] for v in p]))/100
        spread=served.sum()/max(1,len(fronts))
    else:unassigned=no_crew=imbalance=spread=0.
    missions=f['missions']
    return list(map(float,[len(auto)/len(p),sum(d<9 for d in distances)/len(p),
        sum(d>=20 for d in distances)/len(p),blocked,
        np.mean([v[6]=='active' for v in p]),np.mean([v['outcome']=='coverage_fallback' for v in missions]),
        imbalance,unassigned,no_crew,spread,
        np.mean(cdist(targets,targets)<8) if targets else 0.,
        np.mean([v['progress'] is not None and v['progress']>2 for v in missions]),
        np.mean([v['progress'] is not None and v['progress']<0 for v in missions]),
        mu*len(auto)/len(p),mu*blocked,mu*unassigned]))
