"""Train a supported lower-tail value check for the initial movement plan after fire discovery."""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np

from . import arrival_shift as incumbent, future_value as prior, regime
from .risk_pairs import raw_score,RISK
from .runtime import ROOT,read,atomic,digest
from .geometry import NAMES
from .value import Policy as ParentPolicy

VERSION='first_arrival_support_v7'
OUT=ROOT/'first_arrival_training'
INC=ROOT/'models'/f'{incumbent.VERSION}.npz'
FIELDS=['public_0','nearest_reported_fire','goal_to_current_fire','old_goal_to_fire',
        'travel_to_requested_goal','share_unstaffed_observed_fire','public_65','public_70','public_75','public_76']
IDX=[NAMES.index(v) for v in FIELDS]


def scope(x):
    return (round(x[2]*600)==round(x[0]*50) and round(x[0]*50)>=15 and
            x[incumbent.J['fire_absent_now']]==0 and x[incumbent.J['fire_absent_at_request']]>0 and
            x[incumbent.J['contain']]<=.3)


def cases():
    jobs=[]
    for s,b in prior.COHORT:
        for row in read(RISK/f'{s}_{b}'/'reference/decisions.json'):
            if row.get('accept')==1 and scope(row['x']):jobs.append((s,b,row['arrival']))
    return jobs


def run_case(job):
    incumbent.record(job,OUT,scope)


def inputs(x,score):
    return np.r_[score/20.,np.asarray(x)[IDX]]


def learn(rows):
    points=np.array([r['v'] for r in rows]);g=np.array([r['gains'] for r in rows],float)
    center=points.mean(0);scale=np.maximum(points.std(0),.1)
    phi=np.column_stack([np.ones(len(g)),np.clip((points-center)/scale,-3,3)])
    # Lower-tail loss and lift are fitted separately; their units are terminal burned cells.
    ys=np.column_stack([g.mean(1),np.maximum(-g,0).max(1)])
    w=np.linalg.solve(phi.T@phi+np.diag([.05]+[15.]*(phi.shape[1]-1)),phi.T@ys)
    return dict(points=points,center=center,scale=scale,weights=w,seeds=np.array([r['seed'] for r in rows]))


def assess(bundle,v):
    pts=bundle['points'];scale=bundle['scale']
    value,loss=np.r_[1.,np.clip((v-bundle['center'])/scale,-3,3)]@bundle['weights']
    # The parent score proposed this intervention. Evidence from a wholly different range of
    # parent scores does not validate it. Also check distance to three separate worlds.
    in_range=pts[:,0].min()<=v[0]<=pts[:,0].max()
    ds=np.sqrt(np.mean(np.minimum(abs((pts-v)/scale),3.)**2,axis=1))
    world_ds=sorted(float(ds[bundle['seeds']==s].min()) for s in set(bundle['seeds']))
    return float(value),max(0.,float(loss)),bool(in_range),world_ds[2]


def fit():
    rows=[read(OUT/f'{s}_{b}_{t}'/'pair.json') for s,b,t in cases()]
    parent=ParentPolicy(prior.PARENT_FILE)
    for r in rows:r['v']=inputs(r['x'],raw_score(parent,r['x']))
    for r in rows:r['prediction']=assess(learn([z for z in rows if z['seed']!=r['seed']]),r['v'])
    candidates=[]
    for cost in (.5,1.,2.):
        for margin in (0.,10.,25.):
            for radius in (.6,1.,1.5):
                chosen=[r for r in rows if r['prediction'][2] and r['prediction'][3]<=radius and
                        r['prediction'][0]-cost*r['prediction'][1]>margin]
                g=np.asarray([r['gains'] for r in chosen],float).reshape(-1,3)
                harm=int(np.sum(np.min(g,axis=1)<0));helped=int(np.sum(np.min(g,axis=1)>0))
                utility=float(np.sum(g.mean(axis=1)) / len(rows))
                candidates.append(((harm==0,-harm,helped,utility,-radius,margin,cost),
                                   [cost,margin,radius],dict(supported=len(chosen),harm=harm,helped=helped,mean=utility)))
    _,pars,stats=max(candidates,key=lambda a:a[0])
    bundle=learn(rows);p=ROOT/'models'/f'{VERSION}.npz'
    if p.exists():raise FileExistsError(p)
    np.savez_compressed(p,**bundle,parameters=pars)
    atomic(p.with_suffix('.json'),dict(version=VERSION,family='supported_first_plan',sha256=digest(p),incumbent=digest(INC),
        parent=digest(prior.PARENT_FILE),training_cases=len(rows),measured_worlds=sorted({r['seed'] for r in rows}),
        parent_score_support=(bundle['points'][:,0]*20).tolist(),grouped_oof=stats,parameters=pars,
        outside_support='adopt, exactly as bare PPO',calibration_state='pending',calibration_passed=False))


class Policy:
    def __init__(self,path):
        m=read(path.with_suffix('.json'))
        assert m['incumbent']==digest(INC) and m['parent']==digest(prior.PARENT_FILE)
        self.inc=incumbent.Policy(INC)
        with np.load(path,allow_pickle=False) as z:
            self.lib={k:z[k] for k in ('points','center','scale','weights','seeds')}
            self.cost,self.margin,self.radius=z['parameters']

    def __call__(self,x):
        accept,info=self.inc(x)
        if accept or not scope(x):return accept,info
        score=info['proposal_score']
        v,loss,inside,d=assess(self.lib,inputs(x,score))
        veto=bool(inside and d<=self.radius and v-self.cost*loss>self.margin)
        self.inc.used=veto
        info.update(probability_accept=float(not veto),veto_budget_remaining=int(not veto),
                    initial_case_supported=inside,third_neighbor_distance=d,expected_gain=v,expected_tail_loss=loss)
        return not veto,info


if __name__=='__main__':
    if sys.argv[1]=='collect':
        with ProcessPoolExecutor(7) as pool:list(pool.map(run_case,cases()))
    elif sys.argv[1]=='fit':fit()
