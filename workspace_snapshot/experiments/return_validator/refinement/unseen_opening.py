"""Estimate when vetoing a first plan is supported before any fire is reported."""
from concurrent.futures import ProcessPoolExecutor
import sys
import cloudpickle
import numpy as np
import torch

from . import first_arrival as inc,geometry,regime
from . import future_value as prior
from .future_pairs import reseed_after
from .risk_pairs import RISK,raw_score
from .runtime import ROOT,configure,read,atomic,digest
from .value import Policy as ParentPolicy
from .. import engine,common
from ...joint_control.return_gate.core import new_env
from ...mac_gate.runtime import rng_state,restore_rng

VERSION='unseen_opening_value_v8'
INC=ROOT/'models'/f'{inc.VERSION}.npz'
STORE=ROOT/'unseen_opening_training'
NEW=tuple(range(18327801,18327825))
CALS=tuple(range(18327701,18327709))
N=len(geometry.NAMES)
CORE=['public_0','public_3','public_4','overlap_with_old_goal','travel_to_requested_goal','staff_y',
      'new_goal_x','new_goal_y','new_goals_spread','wind_x','wind_y','public_70','public_79']
IDX=[geometry.NAMES.index(k) for k in CORE]


def scope(x):
    return (round(x[2]*600)==round(x[0]*50) and round(x[0]*50)>=15 and
            x[inc.incumbent.J['fire_absent_now']]>0 and x[inc.incumbent.J['fire_absent_at_request']]>0 and
            x[inc.incumbent.J['contain']]<=.3)


def encode(request,now,plan):
    x=geometry.encode(request,now,plan)
    tiles={int(row[0]):float(row[1])/400 for row in now['R']}
    def unseen(xy):
        i,j=np.clip(np.asarray(xy,dtype=int)//20,0,4)
        return tiles.get(5*int(i)+int(j),0.)
    def flight(orders):
        targets=[o['target'] for o in orders if o.get('target') is not None]
        if not targets:return (0.,0.)
        return (sum(unseen(p) for p in targets)/4.,len({(p[0]//20,p[1]//20) for p in targets})/4.)
    crew=[(c['target'],len(c['person_ids'])) for c in plan['people'] if c.get('target') is not None]
    cu=sum(unseen(p)*n for p,n in crew)/10.
    candidate=flight(plan['uavs']);local=flight(now['rl'])
    # Approximate information over the publicly reported coarse tiles only.
    extra=[cu,candidate[0]-local[0],candidate[1]-local[1],
           np.mean([tiles.get(k,0.) for k in range(10)]),
           np.mean([tiles.get(k,0.) for k in range(15,25)])]
    return np.asarray([*x,*extra],np.float32)


def jobs():
    train=[(s,b) for s,b in prior.COHORT if any(z.get('accept')==1 and scope(z['x'])
           for z in read(RISK/f'{s}_{b}'/'reference/decisions.json'))]
    # Select trials by a fixed public-state screen, never by terminal burn.
    train.extend((s,b) for i,s in enumerate(NEW) for b in (1+i%4,1+(i+2)%4))
    assert not set(NEW)&(set(common.SEEDS)|set(prior.CALIBRATION)|set(CALS))
    return train


def sample(spec):
    s,b=spec;d=STORE/f'{s}_{b}';d.mkdir(parents=True,exist_ok=True)
    if (d/'case.json').exists():return
    configure();engine.encode=encode;torch.set_num_threads(1)
    e=new_env(s,b,0);gate=common.gate();saved=[]
    def capture(env,f,a,cmd,n,row):
        if scope(row['x']):saved.append((cloudpickle.dumps((env,rng_state())),f,a,cmd,n,row))
    try:engine.cycle(e,gate,engine.accept_all,f'unseen_screen_{s}_{b}',[],capture)
    finally:e.env.close()
    if not saved:
        atomic(d/'case.json',dict(seed=s,band=b,eligible=False));return
    blob,f,a,cmd,n,row=saved[0];at=row['arrival']
    oldpath=ROOT/'future_training'/f'{s}_{b}'/'returns.json'
    old=next((z for z in read(oldpath) if z['hash']==row['hash'] and z['arrival']==at),None) if oldpath.exists() else None
    original=RISK/f'{s}_{b}'/'reference/result.json'
    if old:gains=old['gains']
    else:
        gains=[]
        for salt in (0,1,2):
            burns=[]
            for adopt in (True,False):
                if not salt and adopt and original.exists():burns.append(read(original)['burn']);continue
                done=d/f'{salt}_{int(adopt)}.json'
                if done.exists():burns.append(read(done)['burn']);continue
                env,st=cloudpickle.loads(blob);restore_rng(st)
                try:
                    if salt:reseed_after(env.net,at,salt)
                    engine.apply_return(env,f,a,cmd,n,adopt)
                    while env.env.w.t<600:
                        engine.cycle(env,gate,engine.accept_all,f'unseen_{s}_{b}_{salt}_{int(adopt)}',[])
                    assert len(env.fb.eval_steps)==600
                    burn=env.previous_burn;atomic(done,dict(burn=burn));burns.append(burn)
                finally:env.env.close()
            gains.append(burns[0]-burns[1])
    atomic(d/'case.json',dict(seed=s,band=b,eligible=True,arrival=at,hash=row['hash'],x=row['x'],gains=gains))


def inputs(x,score):
    return np.r_[score/20.,np.asarray(x)[IDX],x[N:]]


def lower_bound(bundle,v,weight):
    p=bundle['points'];scale=bundle['scale']
    ds=np.sqrt(np.mean(np.minimum(abs((p-v)/scale),3.)**2,axis=1))
    seen=set();inds=[]
    for i in np.argsort(ds,kind='stable'):
        s=int(bundle['seeds'][i])
        if s in seen:continue
        inds.append(i);seen.add(s)
        if len(inds)==3:break
    mu,down=np.r_[1.,np.clip((v-bundle['center'])/scale,-3,3)]@bundle['weights']
    # Learned linear action value and three separate worlds' lower-tail outcomes.
    tail=np.quantile(bundle['gains'][inds],.25)
    return float(.55*(mu-weight*max(0.,down))+.45*tail),float(ds[inds[-1]])


def library(rows):
    p=np.array([r['v'] for r in rows]);gs=np.array([r['gains'] for r in rows],float)
    c=p.mean(0);scale=np.maximum(p.std(0),.16)
    phi=np.column_stack([np.ones(len(rows)),np.clip((p-c)/scale,-3,3)])
    ys=np.column_stack([gs.mean(1),np.maximum(-gs,0).mean(1)])
    w=np.linalg.solve(phi.T@phi+np.diag([.01]+[12.]*(phi.shape[1]-1)),phi.T@ys)
    return dict(points=p,scale=scale,center=c,seeds=np.array([r['seed'] for r in rows]),gains=gs,weights=w)


def fit():
    rows=[read(STORE/f'{s}_{b}'/'case.json') for s,b in jobs()]
    ds=[r for r in rows if r['eligible']]
    parent=ParentPolicy(prior.PARENT_FILE)
    for r in ds:
        r['proposal']=raw_score(parent,r['x']);r['v']=inputs(r['x'],r['proposal'])
    candidates=[]
    for cost in (.5,1.,2.):
        pred=[]
        for r in ds:
            lib=library([v for v in ds if v['seed']!=r['seed']])
            val,dist=lower_bound(lib,r['v'],cost);pred.append((r,val,dist))
        for radius in (.6,.9,1.4):
            for threshold in (0.,10.,20.,35.):
                chosen=[r for r,v,d in pred if v>threshold and d<=radius and r['proposal']>0]
                g=np.array([v['gains'] for v in chosen],float).reshape(-1,3)
                adverse=int(sum(g.mean(1)<0));stable=int(sum(g.min(1)>0));worst=float(min([0.,*g.mean(1)]))
                utility=float(g.mean(1).sum()/len(ds))
                rank=(adverse==0,-adverse,stable,utility+.15*worst,-radius,threshold,cost)
                candidates.append((rank,[cost,radius,threshold],dict(selected=len(chosen),mean_harm=adverse,
                             stable_wins=stable,mean_over_cases=utility,worst_mean=worst)))
    _,pars,stats=max(candidates,key=lambda a:a[0])
    p=ROOT/'models'/f'{VERSION}.npz'
    if p.exists():raise FileExistsError(p)
    np.savez_compressed(p,**library(ds),parameters=pars)
    atomic(p.with_suffix('.json'),dict(version=VERSION,family='public_unseen_opening',sha256=digest(p),
          incumbent=digest(INC),parent=digest(prior.PARENT_FILE),training_trials=len(rows),eligible=len(ds),
          participating_worlds=sorted({r['seed'] for r in ds}),parameters=pars,grouped_oof=stats,
          calibration_passed=False,calibration_state='pending'))


class Policy:
    def __init__(self,path):
        meta=read(path.with_suffix('.json'));assert meta['incumbent']==digest(INC) and meta['parent']==digest(prior.PARENT_FILE)
        self.inc=inc.Policy(INC)
        with np.load(path,allow_pickle=False) as z:
            self.lib={k:z[k] for k in ('points','scale','center','seeds','gains','weights')}
            self.cost,self.radius,self.threshold=z['parameters']

    def __call__(self,x):
        # Parent policies were fitted before these five extra public tile features.
        accept,info=self.inc(x[:N])
        if accept or not scope(x):return accept,info
        score=info['proposal_score'];lower,dist=lower_bound(self.lib,inputs(x,score),self.cost)
        veto=bool(dist<=self.radius and lower>self.threshold)
        self.inc.inc.used=veto
        info.update(probability_accept=float(not veto),veto_budget_remaining=int(not veto),
                    cold_lower_value=lower,cold_neighbor_distance=dist)
        return not veto,info


if __name__=='__main__':
    if sys.argv[1]=='collect':
        with ProcessPoolExecutor(7) as pool:list(pool.map(sample,jobs()))
    elif sys.argv[1]=='fit':fit()
