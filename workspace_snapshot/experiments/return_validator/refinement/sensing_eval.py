"""Independent six-profile holdout of the learned action-contrast veto."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from . import sensing_policy as policy, deployment_eval, small, air_contrast, air_opportunities, geometry, precision_option
from .runtime import ROOT,read,atomic,digest,configure
from .. import engine,common

PANEL='selective_v11_fresh'
SEEDS=tuple(range(18427401,18427409))
STORE=policy.STORE
REG=STORE/'registration.json'
CK=ROOT/'models'/f'{policy.VERSION}.npz'


def register():
    STORE.mkdir(exist_ok=True)
    d=dict(holdout_seeds=list(SEEDS),profiles=list(small.PROFILES),repeats=[0,1],horizon=600,
           checkpoint_candidate=policy.VERSION,gate=common.GATE_SHA,
           selection='Train only on the first public stale sensing-route opportunity in each registered original training trajectory. Fit probabilities and net return from three future-paired forks. Choose among four probability thresholds using predictions from wildfire-wise cross-fitting.',
           required_training_support='At least three fully beneficial training worlds, per-world strict accuracy >=75%, minimum world mean saved >= -25.',
           primary='>=95% nonworse seed x profile and lower overall paired mean burn; strict intervention hit uses every actual veto, including neutral vetoes.',
           stability='For full evaluation additionally require benefit in >=2 independent wildfires and more beneficial than harmful actual vetoes.',
           holdout_reuse='These eight wildfires were reserved for v10. Neither arm was opened for v10, as both incremental options were disabled in training.',
           historical_diagnostic_excluded=[18427301,18427307],formal_worlds=list(common.SEEDS))
    if REG.exists():assert read(REG)==d
    else:
        assert not (ROOT/deployment_eval.PANEL).exists() and not (ROOT/PANEL).exists()
        atomic(REG,d)


def rollout(job):
    s,b,r,group=job
    if group=='accept':
        small.rollout((PANEL,s,b,r,group))
        return
    path=ROOT/PANEL/f'{s}_{b}_{r}_{group}'
    sha=digest(CK)
    if (path/'validated.json').exists():
        assert read(path/'validated.json')['sha256']==sha
        return
    configure();engine.encode=air_contrast.encode
    z,_=engine.run(s,b,r,policy.Policy(CK),f'small_route_{s}_{b}_{r}',path)
    assert z['rejected']<=1
    atomic(path/'validated.json',dict(sha256=sha,steps=digest(path/'steps.json'),result=digest(path/'result.json')))


def run():
    register()
    m=read(CK.with_suffix('.json'))
    assert m['sha256']==digest(CK)
    files=[CK,policy.PARENT,precision_option.PARENT,*[Path(v.__file__) for v in
           (policy,air_opportunities,air_contrast,air_contrast.unseen_opening,geometry,precision_option,
            precision_option.arrival_shift,precision_option.value,engine,small)]]
    frozen=dict(candidate=policy.VERSION,gate=common.GATE_SHA,checkpoint=digest(CK),registration=digest(REG),
                dependencies={str(f.relative_to(ROOT.parents[1])):digest(f) for f in files})
    p=STORE/'frozen.json'
    if p.exists():assert read(p)==frozen
    else:atomic(p,frozen)
    if not m['enabled']:
        print('The unsupported new route option stays disabled. This independent panel tests the retained v9 policy for actual intervention precision.',flush=True)
    cases=[(s,b,r) for s in SEEDS for b in small.PROFILES for r in (0,1)]
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(rollout,[(*key,policy.VERSION) for key in cases]))
    # The independently generated controls may still be running. Do not write the
    # same trajectory twice; complete missing controls locally if their owner exits.
    import os,time
    owner=STORE/'control_owner.json'
    def missing():
        return [(*key,'accept') for key in cases if not (ROOT/PANEL/('_'.join(map(str,key))+'_accept')/'validated.json').exists()]
    gaps=missing()
    while gaps and owner.exists():
        try:os.kill(read(owner)['pid'],0)
        except ProcessLookupError:break
        time.sleep(3)
        gaps=missing()
    if gaps:
        with ProcessPoolExecutor(5) as pool:list(pool.map(rollout,gaps))
    deployment_eval.stats(PANEL,SEEDS,(0,1),version=policy.VERSION,out=STORE,checkpoint=CK)


if __name__=='__main__':
    if sys.argv[1]=='register':register()
    else:run()
