"""Observable geometry and mission changes for learning when a proposed veto is risky."""
import numpy as np
from .features import NAMES as CORE_NAMES,encode as core_encode

EXTRA=['fire_centroid_x','fire_centroid_y','nearest_fire_to_base','staff_x','staff_y','staff_spread',
       'wind_x','wind_y','new_goal_x','new_goal_y','new_goals_spread','crew_shift_x','crew_shift_y',
       'share_interrupted','old_goal_to_fire','new_goal_to_fire','share_diverted_from_known_fire',
       'share_completed_or_blocked','new_goal_fire_change','overlap_with_old_goal']
NAMES=CORE_NAMES+EXTRA


def encode(request,now,plan):
    core=core_encode(request,now,plan)
    fronts=now['F']
    centers=np.asarray([f[:2] for f in fronts],float).reshape(-1,2)
    magnitude=np.array([max(f[2],1) for f in fronts])
    centroid=np.average(centers,axis=0,weights=magnitude) if len(centers) else [0,0]
    staff=np.array([p[1:3] for p in now['P']])
    commands={i:c for c in plan.get('people',[]) for i in c['person_ids']}
    goals=[];shift=[];interrupted=[];finished=[];oldfire=[];newfire=[];divert=[];equal=[]
    for p in now['P']:
        if p[0] not in commands:continue
        c=commands[p[0]];here=np.asarray(p[1:3]);old=np.asarray(p[7] if p[7] is not None else here)
        goal=np.asarray(c.get('target') or here);goals.append(goal);shift.append(goal-here)
        done=p[6] in ('completed','expired','holding','blocked','waiting_information')
        finished.append(done);equal.append(np.linalg.norm(old-goal)<=5)
        interrupted.append(not done and p[5] in ('move','contain') and np.linalg.norm(old-goal)>12)
        if len(centers):
            do=np.linalg.norm(centers-old,axis=1).min();dn=np.linalg.norm(centers-goal,axis=1).min()
            oldfire.append(do);newfire.append(dn);divert.append(dn>do+10)
    def avg(a):return float(np.mean(a)) if len(a) else 0.
    g=np.asarray(goals).reshape(-1,2);sh=np.asarray(shift).reshape(-1,2)
    wind=np.asarray(request['wind'],float).reshape(-1)
    extra=[centroid[0]/100,centroid[1]/100,
           np.min(np.linalg.norm(centers-[0,50],axis=1))/100 if len(centers) else 0,
           *list(staff.mean(0)/100),avg(np.linalg.norm(staff-staff.mean(0),axis=1))/100,
           float(wind[0]),float(wind[1]),
           avg(g[:,0])/100,avg(g[:,1])/100,avg(np.linalg.norm(g-g.mean(0),axis=1))/100 if len(g) else 0,
           avg(sh[:,0])/100,avg(sh[:,1])/100,avg(interrupted),avg(oldfire)/100,avg(newfire)/100,
           avg(divert),avg(finished),(avg(newfire)-avg(oldfire))/100,avg(equal)]
    x=np.r_[core,extra].astype(np.float32)
    assert len(x)==len(NAMES) and np.isfinite(x).all()
    return x
