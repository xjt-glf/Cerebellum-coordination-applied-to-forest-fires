"""Return-time public command geometry, including crew-to-front assignment and staleness."""
import numpy as np
from ..engine import encode as legacy

SIDES={'west':3,'east':4,'south':5,'north':6}
BASE_INDEX=[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,40,45,46,47,51,52,54,55,59,60,62,63,64,
            65,66,67,68,69,70,71,72,73,75,76,77,78,79,80,81,82,84,85,87,88,89]
NAMES=[f'public_{k}' for k in BASE_INDEX]+[
    'commanded','crew_covered','crew_observation_age','contain','move','inherited_work','goal_shift',
    'nearest_reported_fire','travel_to_requested_goal','goal_to_current_fire','old_front_displacement',
    'fire_contact_eta','sectors_with_observed_access','sector_assignments','peak_front_staffing',
    'share_unstaffed_observed_fire','crew_goal_distance_spread','command_fraction_x_delay',
    'crew_travel_x_time_left','crew_shift_x_public_fire','crew_age_x_actual_latency',
    'fire_absent_now','fire_absent_at_request']


def encode(request,now,plan):
    x=legacy(request,now,plan)
    fronts=now['F'];old=request['F']
    centers=np.asarray([f[:2] for f in fronts],float).reshape(-1,2)
    past=np.asarray([f[:2] for f in old],float).reshape(-1,2)
    commands={i:c for c in plan.get('people',[]) for i in c['person_ids']}
    distances=[];nearest=[];off=[];movement=[];eta=[];shift=[]
    live=[];stale=[];prior=[];contain=[];move=[];has_access=[]
    assigned=set();counts=np.zeros(len(fronts))
    for p in now['P']:
        c=commands.get(p[0])
        if c is None:continue
        xy=np.asarray(p[1:3],float)
        goal=np.asarray(c.get('target') or xy,float)
        live.append(float(p[3]));stale.append(min(p[4]/100,2.))
        prior.append(float(p[5] in ('move','contain') and p[6] not in ('expired','completed')))
        previous=np.asarray(p[7] if p[7] is not None else xy,float)
        shift.append(min(np.linalg.norm(goal-previous)/100,2))
        d=np.linalg.norm(xy-goal)/100;distances.append(d)
        contain.append(c['task']=='contain');move.append(c['task']=='move')
        if len(centers):
            i=int(np.argmin(np.linalg.norm(centers-goal,axis=1)))
            near=np.linalg.norm(goal-centers[i]);off.append(near/100)
            nearest.append(np.min(np.linalg.norm(centers-xy,axis=1))/100)
            side=c.get('approach_sector')
            j=SIDES.get(side)
            valid=(j is not None and len(fronts[i])>j and fronts[i][j] is not None)
            has_access.append(valid)
            endpoint=np.asarray(fronts[i][j],float) if valid else centers[i]
            eta.append(min(np.linalg.norm(xy-endpoint)*2,600-now['t'])/100)
            if near<=25 and c['task'] in ('move','contain'):
                counts[i]+=1;assigned.add((i,side))
            if len(past):
                old_i=np.argmin(np.linalg.norm(past-goal,axis=1))
                movement.append(np.linalg.norm(past[old_i]-centers[i])/100)
    def avg(v):return float(np.mean(v)) if len(v) else 0.
    fire=sum(v[2] for v in fronts)
    uncovered=sum(f[2] for i,f in enumerate(fronts) if counts[i]==0)
    n=len(commands)/max(1,len(now['P']))
    age=(now['t']-request['t'])/50
    extra=[n,avg(live),avg(stale),avg(contain),avg(move),avg(prior),avg(shift),avg(nearest),
           avg(distances),avg(off),avg(movement),avg(eta),avg(has_access),len(assigned)/10,
           max(counts,default=0)/10,uncovered/max(fire,1),float(np.std(distances)) if distances else 0,
           n*age,avg(distances)*(600-now['t'])/600,avg(shift)*min(fire/200,2),avg(stale)*age,
           not len(centers),not len(past)]
    out=np.asarray([*x[BASE_INDEX],*extra],np.float32)
    assert len(out)==len(NAMES) and np.isfinite(out).all()
    return out
