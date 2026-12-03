"""Train a sparse policy to veto a stale staging order after an observed change of mission."""
from concurrent.futures import ProcessPoolExecutor
import sys
import cloudpickle
import numpy as np
import torch

from . import arrival_shift,geometry,value
from .future_pairs import reseed_after
from .runtime import ROOT,read,atomic,digest,configure
from .risk_pairs import raw_score
from .. import engine,common
from ...joint_control.return_gate.core import new_env
from ...mac_gate.runtime import rng_state,restore_rng

VERSION='selective_mission_value_v9'
OUT=ROOT/'precision_training'
TRAIN=tuple(range(18327901,18327933))
TEST=tuple(range(18427301,18427309))
PARENT=ROOT/'models'/f'{value.VERSION}.npz'
J=arrival_shift.J
# An early ground deployment has already been issued. A previously unknown fire is now
# reported, but the newly delivered plan still largely assigns movement rather than containment.
opportunity=arrival_shift.relevant


def jobs():
    return [(s,b) for i,s in enumerate(TRAIN) for b in (-1,i%5)]


def collect(job):
    s,b=job;d=OUT/f'{s}_{b}';d.mkdir(parents=True,exist_ok=True)
    if (d/'case.json').exists():return
    assert s not in set(common.SEEDS)|set(TEST)
    configure();engine.encode=geometry.encode;torch.set_num_threads(1)
    e=new_env(s,b,0);gate=common.gate();anchors=[]
    def capture(env,f,a,cmd,n,row):
        if opportunity(row['x']) and not anchors:
            anchors.append((cloudpickle.dumps((env,rng_state())),f,a,cmd,n,row))
    try:
        while e.env.w.t<=240 and not anchors:
            engine.cycle(e,gate,engine.accept_all,f'precision_scan_{s}_{b}',[],capture)
    finally:e.env.close()
    if not anchors:
        atomic(d/'case.json',dict(seed=s,band=b,eligible=False));return
    blob,f,a,cmd,n,row=anchors[0];at=row['arrival'];gains=[]
    for salt in (0,1,2):
        burns=[]
        for adopted in (True,False):
            done=d/f'{salt}_{int(adopted)}.json'
            if done.exists():burns.append(read(done)['burn']);continue
            env,st=cloudpickle.loads(blob);restore_rng(st)
            try:
                if salt:reseed_after(env.net,at,salt)
                engine.apply_return(env,f,a,cmd,n,adopted)
                while env.env.w.t<600:
                    engine.cycle(env,gate,engine.accept_all,f'precision_{s}_{b}_{salt}_{int(adopted)}',[])
                assert len(env.fb.eval_steps)==600
                burn=env.previous_burn;atomic(done,dict(burn=burn));burns.append(burn)
            finally:env.env.close()
        gains.append(burns[0]-burns[1])
    atomic(d/'case.json',dict(eligible=True,seed=s,band=b,arrival=at,hash=row['hash'],x=row['x'],gains=gains))


def features(x,score):
    return np.array([score,float(x[J['overlap_with_old_goal']]),float(x[J['goal_to_current_fire']]),
                     float(x[J['inherited_work']]),float(x[J['share_interrupted']]),50*float(x[0])])


def candidates():
    # Fixed finite public feature tests. Policy values are estimated from counterfactual
    # terminal outcomes with repeated, paired future service paths.
    thresholds=((-35.,-20.,-10.,0.,10.),(.3,.65,.85),(.15,.30,.50),(.6,.85),
                (.15,.4),(6.,15.,25.))
    yield (-1,0.,1)
    for j,vals in enumerate(thresholds):
        for v in vals:
            for sign in (-1,1):yield j,v,sign


def matches(x,pars):
    k,b,sign=pars
    return k<0 or sign*(x[k]-b)>=0


def train():
    old=arrival_shift.specs()
    cases=[read(arrival_shift.OUT/f'{s}_{b}_{t}'/'pair.json') for s,b,t in old]
    new=[read(OUT/f'{s}_{b}'/'case.json') for s,b in jobs()]
    cases.extend(z for z in new if z['eligible'])
    parent=value.Policy(PARENT)
    for z in cases:z['v']=features(z['x'],raw_score(parent,z['x']))
    choices=[]
    for pars in candidates():
        selected=[z for z in cases if matches(z['v'],pars)]
        worlds={z['seed'] for z in selected}
        if len(worlds)<3:continue
        # Two distinct collections guard against a one-seed or one-batch extreme.
        blocks={0 if z['seed'] in TRAIN else 1 if z['seed']<18327300 else 2 for z in selected}
        if len(blocks)<2:continue
        g=np.array([z['gains'] for z in selected],float)
        strict=float(np.mean([np.mean([np.mean(np.array(z['gains'])>0) for z in selected if z['seed']==s]) for s in worlds]))
        friendly=int(sum(np.min(g,axis=1)>0))
        true_worlds=len({z['seed'] for z in selected if min(z['gains'])>0})
        if true_worlds<3:continue
        worst=float(min(0.,g.min()))
        downside=float(np.maximum(-g,0.).mean())
        scene_gain=np.array([np.mean([np.mean(z['gains']) for z in selected if z['seed']==s]) for s in worlds])
        loo=min(np.delete(scene_gain,i).mean() for i in range(len(scene_gain)))
        # Optimize intervention reliability first. Bounded benefit and loss limit
        # dependence on the single largest wildfire. Maxima are reported separately.
        rank=(worst==0,round(strict,4),min(loo,100.)-downside+.15*worst,true_worlds)
        choices.append((rank,pars,selected,strict,worst,loo))
    if not choices:raise RuntimeError('No independently supported nontrivial veto in training data')
    _,pars,chosen,hit,worst,loo=max(choices,key=lambda z:z[0])
    p=ROOT/'models'/f'{VERSION}.npz'
    if p.exists():raise FileExistsError(p)
    np.savez_compressed(p,parameters=np.array(pars,float))
    atomic(p.with_suffix('.json'),dict(version=VERSION,family='selective_mission_option',sha256=digest(p),
        parent=digest(PARENT),parameters=pars,labels=['parent_value','old_target_overlap','target_to_reported_fire',
        'existing_work','share_interrupted','actual_delay'],training_screens=len(new),training_cases=len(cases),
        eligible_new=sum(z['eligible'] for z in new),training_seeds=sorted({z['seed'] for z in cases}),
        fitted_world_balanced_hit=hit,worst_training_future=worst,minimum_leave_one_world_out_mean=loo,
        selected=[{k:z[k] for k in ('seed','band','arrival','gains')} for z in chosen],
        policy_scope='At most one early observable mission change is examined per episode. Default adopt. No veto solely because the response was slow.',
        decision_signals='realized delay, arrival and request public fire reports, delivered crew orders and ongoing observed crew work. No true map or future latency in the input.'))


class Policy:
    def __init__(self,path):
        meta=read(path.with_suffix('.json'));assert meta['parent']==digest(PARENT)
        self.parent=value.Policy(PARENT);self.considered=False
        with np.load(path,allow_pickle=False) as z:k,t,sign=z['parameters']
        self.pars=(int(k),float(t),int(sign))

    def __call__(self,x):
        if self.considered or not opportunity(x):return True,dict(probability_accept=1.)
        self.considered=True
        g=raw_score(self.parent,x)
        veto=bool(matches(features(x,g),self.pars))
        return not veto,dict(probability_accept=float(not veto),proposal_score=g,eligible_mission_change=True)


if __name__=='__main__':
    if sys.argv[1]=='collect':
        with ProcessPoolExecutor(7) as pool:list(pool.map(collect,jobs()))
    elif sys.argv[1]=='fit':train()
