"""Auditable public features for the value of waiting for information and command reach."""
import numpy as np
from scipy.spatial.distance import cdist

NAMES=['observed_front_present','unassigned_front_fraction','crews_matching_known_front',
       'crews_arriving_before_response','mean_front_crew_distance','crew_dispersion',
       'drone_dispersion','drones_close_to_crew','west_drone_fraction',
       'mean_air_distance_from_station','mean_crew_east','least_scouted_strip',
       'newly_known','coverage_trajectory','active_crew_unlinked','crew_goal_distance',
       'fronts_x_delay','unassigned_x_delay','unknown_x_delay','no_fire_x_delay',
       'cold_x_delay','relay_gap_x_delay','age_x_unassigned','distance_x_delay']


def features(f):
    people=f['P'];uavs=f['U'];fronts=f['F'];p=np.array([v[1:3] for v in people]);u=np.array([v[1:3] for v in uavs])
    centers=np.array([v[:2] for v in fronts])
    active=[i for i,v in enumerate(people) if v[5] in ('move','contain') and v[7] is not None]
    goals=[people[i][7] for i in active]
    assigned=np.zeros(len(fronts),dtype=bool);matching=soon=0
    if len(centers):
        closest=cdist(p,centers)
        soon=np.mean(2*np.min(closest,axis=1)<=f['delay_prediction']['mean']+20)
        distance=np.mean(np.min(closest,axis=0))/100
        if goals:
            dist=cdist(goals,centers);nearest=np.argmin(dist,axis=1);near=dist.min(axis=1)<18
            assigned[nearest[near]]=True
            matching=near.sum()/len(people)
    else:distance=1.
    no_assigned=(~assigned).mean() if len(assigned) else 0.
    delay=f['delay_prediction']['mean']/50
    strips=np.asarray([v[1]/400 for v in f['R']]).reshape((5,5))
    progress=f['progress'];gap=np.mean(cdist(p,u).min(axis=1)>12)
    goal_distance=np.mean([np.linalg.norm(p[i]-people[i][7]) for i in active])/100 if active else 0.
    return list(map(float,[bool(fronts),no_assigned,matching,soon,distance,np.mean(cdist(p,p))/100,
        np.mean(cdist(u,u))/100,1-gap,np.mean(u[:,0]<35),np.mean(f['delay_prediction']['distances'])/100,
        p[:,0].mean()/100,max(strips.mean(0).max(),strips.mean(1).max()),min(progress[1]/1000,2),
        (progress[3]-progress[2]) if progress[2] is not None else 0.,
        sum(not people[i][3] for i in active)/10,goal_distance,min(len(fronts),5)/5*delay,
        no_assigned*delay,(1-progress[0])*delay,float(not fronts)*delay,
        (f['t']==0)*delay,gap*delay,no_assigned*min(f['t']/200,1),distance*delay]))
