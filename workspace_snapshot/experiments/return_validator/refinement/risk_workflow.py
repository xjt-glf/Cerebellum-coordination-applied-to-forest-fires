"""Review the independently calibrated veto candidate on the same small regression panel."""
import time
from .runtime import ROOT,read
from .risk_pairs import jobs,RISK
from .risk_policy import fit,VERSION
from .small import run,score

if __name__=='__main__':
    while any(not (RISK/f'{s}_{b}'/'returns.json').exists() for s,b in jobs()):
        if (ROOT/'sol/PLANNING_PAUSED').exists():raise SystemExit
        time.sleep(10)
    if not (ROOT/'models'/f'{VERSION}.json').exists():fit()
    run('pilot',VERSION,5)
    result=score('pilot',VERSION)
    print('pilot',result['passed'],result['profiles'],flush=True)
    if result['passed'] and read(ROOT/'models'/f'{VERSION}.json')['calibration_passed']:
        run('confirmation','accept',5)
        run('confirmation',VERSION,5)
        print('confirmation',score('confirmation',VERSION),flush=True)
