"""Apply the prespecified small-screen thresholds to the local-risk candidate."""
import time
from . import small,summary
from .runtime import ROOT,read,atomic,digest
from .local_value import VERSION
from .future_workflow import independent
from .future_value import CALIBRATION


def run(version=VERSION,group="v5"):
    spec=ROOT/f'local_{group}_protocol.json'
    pre=dict(candidate=version,calibration_worlds=list(CALIBRATION),latencies=list(small.PROFILES),
             repeats=[0],horizon=600,criterion=read(ROOT/'small_protocol.json')['stability'],
             prior_use='Prior candidates failed regression. These eight calibration worlds remain unopened.',
             order=['four-world regression','eight-world calibration','four-world, two-stream confirmation'])
    if spec.exists():assert read(spec)==pre
    else:atomic(spec,pre)
    pilot=ROOT/'pilot'/f'{version}.json'
    while not pilot.exists():
        if (ROOT/'sol/PLANNING_PAUSED').exists():return
        time.sleep(5)
    summary.render()
    if not read(pilot)['passed']:return
    cert=independent(version,f'independent_{group}')
    ck=ROOT/'models'/f'{version}.json';m=read(ck)
    assert m['sha256']==digest(ck.with_suffix('.npz'))
    m.update(calibration_state='completed',calibration_passed=cert['passed'],calibration_path=f'independent_{group}/{version}.json')
    atomic(ck,m);summary.render()
    if not cert['passed']:return
    small.run('confirmation','accept',7)
    small.run('confirmation',version,7)
    small.score('confirmation',version);summary.render()


if __name__=='__main__':run()
