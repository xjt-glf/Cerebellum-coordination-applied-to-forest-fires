"""Run one frozen repeated-future candidate through small, gated comparisons."""
from concurrent.futures import ProcessPoolExecutor
import time

from .runtime import ROOT,read,atomic,digest
from .future_pairs import COHORT,OUT
from .future_value import VERSION,CALIBRATION,fit
from . import small,summary

PANEL='independent_v4'
SPEC=ROOT/'future_protocol.json'


def register():
    settings=dict(training_contexts=len(COHORT),candidate=VERSION,calibration_seeds=list(CALIBRATION),
        fixed_profiles=list(small.PROFILES),repeats=[0],steps=600,
        objective='Each of the 48 independent scenario/profile pairs must tie or beat bare PPO; at least two distinct scenarios must strictly improve.',
        training_target='For all 57 supported arrival states through step 240, preserve the prefix and evaluate adopt vs veto with common future service noise for three terminal paired returns. Refit signed terminal value and expected downside; hold out complete worlds during model selection.',
        progression='Regression first. Only if regression passes, run the eight fixed calibration worlds in all six settings. Open the four additional two-repeat confirmation worlds only after both pass.',
        calibration_is_separate_from_old_calibration=True)
    if SPEC.exists():assert read(SPEC)==settings
    else:atomic(SPEC,settings)


def independent(name=VERSION, panel_name=PANEL, seeds=CALIBRATION):
    panel=ROOT/panel_name
    panel.mkdir(exist_ok=True)
    with ProcessPoolExecutor(7) as pool:
        jobs=[(panel_name,s,b,0,arm) for s in seeds for b in small.PROFILES for arm in ('accept',name)]
        list(pool.map(small.rollout,jobs))
    # score() itself consumes exactly the named seeds and streams, with per-trajectory checksums.
    small.PANELS[panel_name]=(seeds,(0,))
    try:return small.score(panel_name,name)
    finally:del small.PANELS[panel_name]


def run():
    register()
    while any(not (OUT/f'{s}_{b}'/'returns.json').exists() for s,b in COHORT):
        if (ROOT/'sol/PLANNING_PAUSED').exists():return
        time.sleep(10)
    ck=ROOT/'models'/f'{VERSION}.json'
    if not ck.exists():fit()
    assert read(ck)['sha256']==digest(ck.with_suffix('.npz'))
    small.run('pilot',VERSION,7)
    pilot=small.score('pilot',VERSION)
    print('regression',pilot['passed'],[(p['band'],p['delta']) for p in pilot['profiles']],flush=True)
    summary.render()
    if not pilot['passed']:return
    independent_score=independent()
    meta=read(ck)
    meta.update(calibration_passed=independent_score['passed'],calibration_state='completed',
                calibration_path=f'{PANEL}/{VERSION}.json')
    atomic(ck,meta)
    print('independent',independent_score['passed'],[(p['band'],p['delta']) for p in independent_score['profiles']],flush=True)
    summary.render()
    if not independent_score['passed']:return
    small.run('confirmation','accept',6)
    small.run('confirmation',VERSION,6)
    confirmed=small.score('confirmation',VERSION)
    print('confirmation',confirmed['passed'],[(p['band'],p['delta']) for p in confirmed['profiles']],flush=True)
    summary.render()


if __name__=='__main__':
    run()
