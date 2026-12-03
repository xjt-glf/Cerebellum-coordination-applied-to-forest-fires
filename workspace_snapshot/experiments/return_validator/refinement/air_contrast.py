"""Return-time differences between the two available aircraft plans, from public reports."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from lowlevel.task_spec import UavOrder
from . import unseen_opening, geometry
from .runtime import ROOT, read, atomic, configure
from .. import common, engine
from ...joint_control.return_gate.core import new_env

START = len(geometry.NAMES) + 5
NAMES = ['new_sensing_target_displacement', 'sensing_label_disagreement', 'flight_route_to_fire_delta',
         'flight_target_to_fire_delta', 'flight_route_to_crew_delta', 'diverted_autonomous_crew',
         'connected_diverted_autonomous_crew', 'crew_old_vs_new_fire_distance']
STORE = ROOT/'public_air_crew_contrasts'


def signals(now,plan):
    fire=np.asarray([f[:2] for f in now['F']],float).reshape(-1,2)
    pos=np.array([p[1:3] for p in now['P']],float)
    cmd={pid:c for c in plan['people'] for pid in c['person_ids']}
    changed=[];disagreement=[];routes=[[],[]];ends=[[],[]];crew_near=[[],[]]
    def nearest(points,targets):
        return np.linalg.norm(points[:,None]-targets[None,:],axis=2).min()
    for u,rl,llm in zip(now['U'],now['rl'],plan['uavs']):
        if u[3]<=0:continue
        start=np.asarray(u[1:3],float)
        alts=[UavOrder.from_llm_json(o) for o in (rl,llm)]
        sensing=[o.task==0 and o.target is not None for o in alts]
        disagreement.append(float(sensing[0]!=sensing[1]))
        if all(sensing):
            changed.append(np.linalg.norm(np.asarray(alts[0].target)-np.asarray(alts[1].target))/100)
        for i,o in enumerate(alts):
            if not sensing[i]:continue
            end=np.asarray(o.target,float)
            step=np.max(abs(end-start))
            horizon=start+(end-start)*min(1.,20/max(1.,step))
            line=np.linspace(start,horizon,6)
            crew_near[i].append(nearest(line,pos)/100)
            if len(fire):
                routes[i].append(nearest(line,fire)/100)
                ends[i].append(nearest(end[None],fire)/100)
    displaced=[];in_contact=[];drift=[]
    if len(fire):
        for i,p in enumerate(now['P']):
            c=cmd.get(p[0])
            if p[5]!='auto' or p[7] is None or not c or c['task']!='move' or c.get('target') is None:
                continue
            old=nearest(np.array([p[7]],float),fire)
            new=nearest(np.array([c['target']],float),fire)
            if old<=12:
                displaced.append(new>old+5)
                in_contact.append(bool(p[3]) and p[4]<=10 and new>old+5)
                drift.append((new-old)/100)
    def diff(x):
        # An absent sensing route has no nearby sensing opportunity in that arm.
        return (min(x[1],default=1.)-min(x[0],default=1.)) if any(x) else 0.
    return np.array([max(changed,default=0),np.mean(disagreement) if disagreement else 0,
                     diff(routes),diff(ends),diff(crew_near),sum(displaced)/len(pos),
                     sum(in_contact)/len(pos),np.mean(drift) if drift else 0],np.float32)


def encode(request,now,plan):
    return np.r_[unseen_opening.encode(request,now,plan), signals(now,plan)]


def replay(job):
    s,b,anchors=job
    path=STORE/f'{s}_{b}.json'
    wanted={r['arrival']:r for r in anchors}
    if path.exists():
        cached=read(path)
        if all(str(t) in cached and cached[str(t)]['hash']==r['hash'] for t,r in wanted.items()):
            return cached
    configure()
    engine.encode=geometry.encode
    torch.set_num_threads(1)
    env=new_env(s,b,0)
    gate=common.gate()
    stored={}
    def event(e,f,a,cmd,n,row):
        t=row['arrival']
        if t in wanted:
            r=wanted[t]
            assert row['hash']==r['hash'] and np.array_equal(row['x'],r['x'][:len(geometry.NAMES)])
            stored[str(t)]=dict(hash=row['hash'],signals=signals(e.peek(),cmd).tolist())
    try:
        while len(stored)<len(wanted) and env.env.w.t<=max(wanted):
            engine.cycle(env,gate,engine.accept_all,f'public_contrast_{s}_{b}',[],event)
    finally:env.env.close()
    assert len(stored)==len(wanted)
    atomic(path,stored)
    return stored


def augment(rows):
    groups={}
    STORE.mkdir(exist_ok=True)
    for r in rows:
        groups.setdefault((r['seed'],r['band']),[]).append(r)
    jobs=[(*k,states) for k,states in groups.items()]
    with ProcessPoolExecutor(4) as pool:
        for (_,_,states),data in zip(jobs,pool.map(replay,jobs)):
            for r in states:
                r['air_crew']=data[str(r['arrival'])]['signals']
