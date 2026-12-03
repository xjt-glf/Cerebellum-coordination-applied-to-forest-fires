"""Frozen v7. Replay known regression and open new worlds only after passing it."""
import time
from . import small,summary
from .runtime import ROOT,read,atomic,digest
from .first_arrival import VERSION
from .future_workflow import independent
from .future_value import CALIBRATION as OLD

FRESH=tuple(range(18327601,18327609))


def run():
    protocol=dict(version=VERSION,regression=list(OLD),fresh_calibration=list(FRESH),
                  fresh_confirmation=list(small.PANELS['confirmation'][0]),profiles=list(small.PROFILES),
                  training_scope='24 initial orders whose old movement plan arrives after at least 15 steps and with newly reported public fire. Three paired future service streams per initial public state.',
                  requirement=read(ROOT/'small_protocol.json')['stability'],
                  old_calibration_use='The v6 failure was inspected. Its eight worlds are retained for regression only; their burn outcomes are not fitted.')
    spec=ROOT/'first_protocol.json'
    if spec.exists():assert read(spec)==protocol
    else:atomic(spec,protocol)
    pilot=ROOT/'pilot'/f'{VERSION}.json'
    while not pilot.exists():
        if (ROOT/'sol/PLANNING_PAUSED').exists():return
        time.sleep(5)
    summary.render()
    if not read(pilot)['passed']:return
    regdir=ROOT/'v6_regression'
    regdir.mkdir(exist_ok=True)
    for s in OLD:
        for b in small.PROFILES:
            tag=f'{s}_{b}_0_accept';baseline=ROOT/'independent_v6'/tag
            assert (baseline/'validated.json').exists()
            link=regdir/tag
            if not link.exists():link.symlink_to(baseline,target_is_directory=True)
            assert link.resolve()==baseline.resolve()
    regression=independent(VERSION,'v6_regression',OLD)
    summary.render()
    if not regression['passed']:return
    cal=independent(VERSION,'independent_v7',FRESH)
    meta=ROOT/'models'/f'{VERSION}.json';m=read(meta)
    assert m['sha256']==digest(meta.with_suffix('.npz'))
    m.update(calibration_state='completed',calibration_passed=cal['passed'],calibration_path=f'independent_v7/{VERSION}.json')
    atomic(meta,m);summary.render()
    if not cal['passed']:return
    small.run('confirmation','accept',7)
    small.run('confirmation',VERSION,7)
    small.score('confirmation',VERSION);summary.render()


if __name__=='__main__':run()
