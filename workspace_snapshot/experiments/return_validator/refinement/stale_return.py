"""Keep supported v7 vetoes when public observations show the mission has changed."""
from statistics import mean
import numpy as np

from . import geometry, staleness as prior, validity
from .runtime import ROOT, read, atomic, digest

VERSION='stale_return_v15'
OUT=ROOT/'stale_return_v15'
CHECKPOINT=ROOT/'models'/f'{VERSION}.npz'
TEST=prior.TEST
I=prior.INDEX


def public_mismatch(x):
    if x[I['fire_absent_now']]:
        return False
    # New public fire can make a staging command obsolete. Existing containment
    # may also become obsolete if the delivered goal no longer belongs to the front.
    new_fire=x[I['fire_absent_at_request']]>0 and x[I['contain']]<=.3 and x[I['inherited_work']]>=.3
    diverged=(x[I['goal_to_current_fire']]>=.2 and
              (x[I['old_front_displacement']]>=.12 or x[I['share_diverted_from_known_fire']]>=.4))
    return bool(new_fire or diverged)


def train():
    OUT.mkdir(exist_ok=True)
    parent=prior.first_arrival.Policy(prior.V7)
    rows=[]
    for r in validity.cases():
        x=r['x'][:len(geometry.NAMES)]
        if not public_mismatch(x):continue
        parent.inc.used=False
        adopt,info=parent(x)
        if not adopt:
            rows.append(dict(seed=r['seed'],band=r['band'],arrival=r['arrival'],gains=r['gains'],
                             score=info['proposal_score']))
    # Tune the inherited score only within the observable mismatch population.
    # Benefits and costs both come from the same arrived command.
    grid=[]
    for margin in (-10.,-5.,0.,5.,10.,20.):
        selected=[r for r in rows if r['score']>=margin]
        worlds=sorted({r['seed'] for r in rows})
        if len({r['seed'] for r in selected})<3:continue
        world_gain=[]
        for seed in worlds:
            rs=[r for r in rows if r['seed']==seed]
            world_gain.append(mean(np.mean(np.clip(r['gains'],-180,180)) -
                 np.mean(np.maximum(0,-np.array(r['gains'])-15)) if r in selected else 0 for r in rs))
        score=min(mean(world_gain[:i]+world_gain[i+1:]) for i in range(len(worlds)))
        grid.append((float(score),margin,selected))
    if not grid:raise RuntimeError('Insufficient independent support for a v7 veto with public mismatch')
    gain,margin,selected=max(grid,key=lambda r:(r[0],-r[1]))
    if gain<=0:raise RuntimeError('No positive held-out-world robustness for contextual v7')
    if CHECKPOINT.exists():raise FileExistsError(CHECKPOINT)
    np.savez_compressed(CHECKPOINT,score_margin=margin)
    result=dict(version=VERSION,checkpoint=digest(CHECKPOINT),parent=digest(prior.V7),test=list(TEST),
        development_rows=len(rows),selected=selected,minimum_world_leaveout_gain=gain,margin=margin,
        denominator='Scope is learned and assessed on paired benefits where the frozen v7 indicates a possible veto and a contemporaneous public mismatch exists. Scores compare adoption with temporary fallback to RL, at a 600-step horizon.',
        evaluation='Full trajectory independent fresh panel, pure PPO and frozen v7 paired. Every receipt eligible. No rejection quota or global decision-step limit.')
    atomic(OUT/'frozen.json',result);print(result,flush=True)


class Policy:
    def __init__(self):
        meta=read(OUT/'frozen.json')
        assert digest(CHECKPOINT)==meta['checkpoint'] and digest(prior.V7)==meta['parent']
        with np.load(CHECKPOINT,allow_pickle=False) as z:self.margin=float(z['score_margin'])
        self.parent=prior.first_arrival.Policy(prior.V7)

    def __call__(self,x):
        self.parent.inc.used=False
        adopts,info=self.parent(x)
        mismatch=public_mismatch(x)
        veto=not adopts and mismatch and info['proposal_score']>=self.margin
        return not veto,dict(v7_proposes_veto=not adopts,public_mismatch=mismatch,
                             proposal_score=info.get('proposal_score'),source='stale_v7' if veto else 'adopt')


if __name__=='__main__':train()
