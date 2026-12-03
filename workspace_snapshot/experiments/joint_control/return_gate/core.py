"""Explicit public state and a reproducible decision/return record."""
import json
from pathlib import Path
import numpy as np
from ..fire_gate import planner
from ..fire_gate.protocol import REPO, Banded, arrival, atomic, read
from ...mac_gate.latency import Latency, timing
from ..fire_gate.episode import Episode, act
from ..wait_gate.repair import canonical_frame
from ..wait_gate.selector import inputs as wait_inputs
from ...mac_gate.runtime import actors, rng_state, valid_plan

ROOT = REPO / 'output/return_gate_20261118'
OLD_PANELS = [REPO/'output/fire_gate_five_bands_v1', REPO/'output/wait_gate_terminal_v1']
FEATURES = ['time','delay_mean','delay_p90','failure_risk','known_fraction','coverage',
            'observed_fire','reachable_fire','fronts','nearest_crew','crew_in_range',
            'person_data_stale','crew_moving','crew_stalled','no_plan_yet','plan_age',
            'last_failed','elapsed_since_request','crew_coverage_change','air_order_change',
            'low_flight_reserve','delay_x_fire','delay_x_plan_age','delay_x_coverage','delay_x_stale']


def state(frame):
    delay=frame['delay_prediction']; people=frame['P']; fronts=frame['F']
    tasks=frame['missions']; history=frame['acceptance_feedback']; progress=frame['progress']
    points=[p for c in fronts for p in c[3:] if p is not None]
    distances=[min((np.linalg.norm(np.subtract(p[1:3],xy)) for xy in points),default=100) for p in people]
    projected=wait_inputs(canonical_frame(frame))
    mean=delay['mean']/50
    fire=min(sum(c[2] for c in fronts)/200,2.)
    age=history['adopted_age']
    age=min(age/120,1.) if age is not None else 1.
    stale=sum(p[4]>10 for p in people)/len(people)
    x=[frame['t']/600,mean,delay['p90']/50,delay['p_failure'],progress[0],progress[3],
       fire,projected[1],min(len(fronts),5)/5,min(distances)/100,np.mean(np.array(distances)<20),
       stale,np.mean([p[5] in ('move','contain') for p in people]),np.mean([m['stalled'] for m in tasks]),
       float(history['adopted_age'] is None),age,float(history['last_result']==2),
       min((frame['gate_history'][1] or 0)/100,1.),projected[3],projected[5],projected[6],
       mean*fire,mean*age,mean*(1-progress[3]),mean*stale]
    assert len(x)==len(FEATURES) and np.isfinite(x).all()
    return list(map(float,x))


def new_env(seed,band,repeat=0):
    e=Episode(seed,'old',1,*actors())
    service_seed=seed+70000+repeat*1_000_003
    e.net=Latency(service_seed) if band==-1 else Banded(service_seed,band)
    e.natural_delay=(band==-1)
    return e


def perform(e,frame,action,plan=None,sample=None):
    if action:
        valid_plan(plan,e.env)
    event=act(e,frame,action,plan,sample,arrival_rule=timing if e.natural_delay else arrival)
    e.finish_cycle(dict(t=frame['t'],action=action),0)
    e.rng=rng_state()
    return event


def write_once(path, data):
    if path.exists():
        assert read(path)==json.loads(json.dumps(data)),path
    else:
        path.parent.mkdir(exist_ok=True,parents=True)
        atomic(path,data)
