"""Screen past independent training observations for a stale sensing route, without terminal outcomes."""
from concurrent.futures import ProcessPoolExecutor
from . import air_contrast as ac, geometry, future_pairs
from .runtime import ROOT, read, atomic, configure
from .risk_pairs import RISK
from .. import engine,common
from ...joint_control.return_gate.core import new_env

STORE=ROOT/'sensing_route_training'
J={k:geometry.NAMES.index(k) for k in ('contain','fire_absent_now','fire_absent_at_request')}


def eligible(x,v):
    return (round(x[2]*600)<=240 and not x[J['fire_absent_now']] and x[J['contain']]<=.3
            and (v[0]>=.08 or v[1]>0) and (v[3]>=.05 or v[6]>=.1))


def trial(job):
    import torch
    torch.set_num_threads(1)
    seed,band=job
    path=STORE/f'{seed}_{band}'
    path.mkdir(exist_ok=True,parents=True)
    if (path/'screen.json').exists():return
    configure();engine.encode=geometry.encode
    env=new_env(seed,band,0);gate=common.gate();anchors=[]
    original={v['arrival']:v for v in read(RISK/f'{seed}_{band}/reference/decisions.json') if 'arrival' in v}
    def event(e,f,a,cmd,n,row):
        t=row['arrival']
        assert original[t]['hash']==row['hash']
        if t>240:return
        extra=ac.signals(e.peek(),cmd)
        if eligible(row['x'],extra):
            anchors.append(dict(seed=seed,band=band,arrival=t,hash=row['hash'],x=row['x'],air_crew=extra.tolist()))
    try:
        while not anchors and env.env.w.t<=240:
            engine.cycle(env,gate,engine.accept_all,f'air_screen_{seed}_{band}',[],event)
    finally:
        env.env.close()
    atomic(path/'screen.json',anchors)


def jobs():
    return list(dict.fromkeys(future_pairs.COHORT))


def register():
    STORE.mkdir(exist_ok=True)
    spec=dict(training_specs=jobs(),selection='First successful return through t240 with known public fire and <=30% containment orders, a material change of sensing waypoint or label, and a more distant public sensing target or a connected autonomous fire approach diverted by a move command.',reward='One return only, paired final burned cells, three coupled futures. No selection by outcome, wildfire duplicates remain grouped.',diagnostic_worlds_excluded=[18427301,18427307],seed_families_excluded=['all archived 50 benchmark wildfires','all 18427xxx prospective panels'])
    p=STORE/'design.json'
    if not p.exists():atomic(p,spec)


if __name__=='__main__':
    register()
    with ProcessPoolExecutor(6) as pool:list(pool.map(trial,jobs()))
