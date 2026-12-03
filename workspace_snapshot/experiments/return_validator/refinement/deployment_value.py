"""Offline return-time policy improvement for unsupported crew and first-arrival plans."""
from collections import defaultdict

import numpy as np

from . import geometry, precision_option as incumbent, repeated_plan, precision_cases, unseen_opening, air_contrast
from .runtime import ROOT, read, atomic, digest
from .risk_pairs import raw_score

VERSION = 'selective_deployment_value_v10'
PARENT = ROOT / 'models' / f'{incumbent.VERSION}.npz'
STORE = ROOT / 'selective_v10'
N = len(geometry.NAMES)
FIELDS = ['public_0', 'public_2', 'public_3', 'public_6', 'crew_covered', 'inherited_work',
          'travel_to_requested_goal', 'goal_to_current_fire', 'crew_goal_distance_spread',
          'goal_shift', 'overlap_with_old_goal', 'share_diverted_from_known_fire',
          'share_completed_or_blocked', 'fire_absent_now', 'fire_absent_at_request',
          'public_65', 'public_66', 'public_70', 'public_79']
FIELDS_IDX = [geometry.NAMES.index(field) for field in FIELDS]
FRESH = tuple(range(18427401,18427409))
OPTIONS = ('crew', 'opening')


def design(option, x, parent):
    if option == 'opening':
        return unseen_opening.inputs(x[:air_contrast.START], parent)
    return np.r_[parent / 40, np.asarray(x)[FIELDS_IDX], x[air_contrast.START:]]


def training_rows():
    completed = [read(precision_cases.STORE/f'{s}_{b}/case.json') for s,b in precision_cases.jobs()]
    starts = [read(unseen_opening.STORE/f'{s}_{b}/case.json') for s,b in unseen_opening.jobs()]
    sources = ([read(repeated_plan.STORE/f'{s}_{b}_{t}/pair.json') for s,b,t in repeated_plan.jobs()]
               + [read(incumbent.arrival_shift.OUT/f'{s}_{b}_{t}/pair.json') for s,b,t in incumbent.arrival_shift.specs()]
               + [read(incumbent.OUT/f'{s}_{b}/case.json') for s,b in incumbent.jobs()]
               + completed)
    unique = {}
    for r in sources:
        if r.get('eligible', True):
            key = (r['seed'], r['band'], r['arrival'], r['hash'])
            if key in unique:
                assert r['gains'] == unique[key]['gains']
            unique[key] = r
    return {'crew': list(unique.values()), 'opening':[s for s in starts if s['eligible']]}


def fit_value(rows):
    x = np.array([r['v'] for r in rows])
    gs = np.array([r['gains'] for r in rows], float)
    seeds = np.array([r['seed'] for r in rows])
    unique, idx, count = np.unique(seeds, return_inverse=True, return_counts=True)
    weight = 1 / count[idx]
    weight *= len(weight)/sum(weight)
    center = np.average(x, axis=0, weights=weight)
    scale = np.maximum(np.sqrt(np.average((x-center)**2, axis=0, weights=weight)), .15)
    z = np.clip((x-center)/scale,-3,3)
    phi = np.column_stack([np.ones(len(rows)), z])
    # Every decision has three observed paired terminal rewards. Target their mean
    # and the magnitude of losses separately; scenario weighting prevents repeat bias.
    target = np.column_stack([gs.mean(1),np.maximum(-gs,0).mean(1)])
    reg = np.diag([.02]+[10.]*(phi.shape[1]-1))
    coef = np.linalg.solve(phi.T@(weight[:,None]*phi)+reg, phi.T@(weight[:,None]*target))
    return dict(center=center,scale=scale,coef=coef,points=z,seeds=seeds,returns=gs)


def score(bundle, x):
    z = np.clip((x-bundle['center'])/bundle['scale'], -3, 3)
    mean, downside = np.r_[1., z] @ bundle['coef']
    dist = np.sqrt(np.mean((bundle['points']-z)**2, axis=1))
    nearest = []
    worlds = set()
    for i in np.argsort(dist, kind='stable'):
        if bundle['seeds'][i] not in worlds:
            nearest.append(i)
            worlds.add(bundle['seeds'][i])
        if len(nearest)==4:
            break
    g = bundle['returns'][nearest]
    # Nearest separate worlds estimate downside in addition to the linear public-state fit.
    lower = .55*(mean-max(0.,downside)) + .45*np.quantile(g,.25)
    return float(lower), float(dist[nearest[-1]])


def choose(rows, parent_training):
    oof = []
    # A validation wildfire must also be absent from the frozen proposal predictor's
    # supervised training labels, even though its parameters never update here.
    for seed in sorted({r['seed'] for r in rows} - parent_training):
        bundle = fit_value([r for r in rows if r['seed']!=seed])
        for r in rows:
            if r['seed']==seed:
                lo,dist=score(bundle,r['v'])
                oof.append((r,lo,dist))
    candidates=[]
    for margin in (0,10,20,35,50):
        for radius in (.55,.75,1.0):
            keep = [r for r,v,d in oof if v>=margin and d<=radius]
            groups = defaultdict(list)
            for r in keep:
                groups[r['seed']].extend(r['gains'])
            if len(groups)<3:
                continue
            hit = float(np.mean([np.mean(np.array(v)>0) for v in groups.values()]))
            means = [np.mean(v) for v in groups.values()]
            worst_world = float(min(means))
            max_harm = float(max(0,-min(min(v) for v in groups.values())))
            # A single exceptional win cannot make an unreliable intervention deployable.
            robust = sum(min(v)>0 for v in groups.values())
            if hit < .75 or robust < 3 or worst_world < -25:
                continue
            loo = min(np.mean(means[:i]+means[i+1:]) for i in range(len(means)))
            low_rank = hit-.015/np.sqrt(len(groups))
            details=dict(worlds=len(groups),cases=len(keep),strict_fraction=hit,stable_worlds=robust,
                         min_world_mean=worst_world,max_harm=max_harm,min_leave_one_out_mean=float(loo))
            candidates.append(((low_rank, min(75,loo)-.3*max_harm,robust,-radius,margin), margin,radius,details))
    if not candidates:
        return [float(1e6),0.], dict(enabled=False,reason='Insufficient held-out-world support for incremental vetoes')
    _, margin,radius,details=max(candidates,key=lambda v:v[0])
    return [margin,radius],dict(enabled=True,**details)


def train():
    STORE.mkdir(exist_ok=True)
    parent = incumbent.Policy(PARENT).parent
    data=training_rows()
    air_contrast.augment(data['crew'])
    original=read(incumbent.PARENT.with_suffix('.json'))
    parent_training=set(original['grouped_training_seeds'])
    arrays={}
    info={}
    for option, rows in data.items():
        for r in rows:
            x=r['x'] if option=='opening' else [*r['x'][:N], *([0.]*5), *r['air_crew']]
            r['v']=design(option,x,raw_score(parent,x))
        pars, details=choose(rows,parent_training)
        bundle=fit_value(rows)
        arrays.update({f'{option}_{k}':v for k,v in bundle.items()})
        arrays[f'{option}_pars']=pars
        info[option]=dict(training_cases=len(rows),training_worlds=len({r['seed'] for r in rows}),
                          independent_selection_worlds=len({r['seed'] for r in rows}-parent_training),
                          margin=pars[0],radius=pars[1],grouped_selection=details)
    p=ROOT/'models'/f'{VERSION}.npz'
    if p.exists():
        raise FileExistsError(p)
    np.savez_compressed(p,**arrays)
    atomic(p.with_suffix('.json'),dict(version=VERSION,family='selective_deployment_value',sha256=digest(p),
           incumbent=digest(PARENT),inputs='Delivered orders, public crew tasks, current and request observations, realized delay',
           method='Offline policy improvement over three paired future service paths, with scenario-wise held-out predictions and a default accept action.',
           training=info,excluded_diagnostic_seeds=list(incumbent.TEST),
           has_new_option=any(v['grouped_selection']['enabled'] for v in info.values())))


class Policy:
    def __init__(self,path):
        meta=read(path.with_suffix('.json'))
        assert meta['incumbent']==digest(PARENT)
        self.inc=incumbent.Policy(PARENT)
        self.used=False
        self.seen=set()
        with np.load(path,allow_pickle=False) as data:
            self.bundles={opt:{key:data[f'{opt}_{key}'] for key in
                         ('center','scale','coef','points','seeds','returns','pars')} for opt in OPTIONS}

    def __call__(self,x):
        if self.used:
            return True, dict(probability_accept=1.)
        accept,info=self.inc(x[:N])
        if not accept:
            self.used=True
            return False,dict(info,source='v9_mission')
        for opt, scope in (('crew',precision_cases.eligible),('opening',unseen_opening.scope)):
            if opt in self.seen or not scope(x):
                continue
            self.seen.add(opt)
            bundle=self.bundles[opt]
            v=design(opt,x,raw_score(self.inc.parent,x))
            lo,dist=score(bundle,v)
            margin,radius=bundle['pars']
            self.used=bool(lo>=margin and dist<=radius)
            info.update(probability_accept=float(not self.used),candidate_option=opt,
                        lower_value=lo,support_distance=dist,source=opt if self.used else 'adopt')
            if self.used:
                return False,info
        return True,info


if __name__=='__main__':
    train()
