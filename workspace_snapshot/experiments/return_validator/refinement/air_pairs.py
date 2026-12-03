"""Measure terminal return for every public training event selected by the route screen."""
from concurrent.futures import ProcessPoolExecutor
import time

from . import air_opportunities as screen, arrival_shift, repeated_plan, precision_option, precision_cases, unseen_opening
from .runtime import ROOT,read,atomic

def known(anchor):
    s,b,t,h=(anchor[k] for k in ('seed','band','arrival','hash'))
    names=[(repeated_plan.STORE/f'{s}_{b}_{t}/pair.json',False),
           (arrival_shift.OUT/f'{s}_{b}_{t}/pair.json',False),
           (precision_option.OUT/f'{s}_{b}/case.json',False),
           (precision_cases.STORE/f'{s}_{b}/case.json',False),
           (unseen_opening.STORE/f'{s}_{b}/case.json',False),
           (ROOT/f'future_training/{s}_{b}/returns.json',True)]
    for path,many in names:
        if not path.exists():continue
        rows=read(path)
        if not many:rows=[rows]
        for r in rows:
            if r.get('arrival')==t and r.get('hash')==h:
                assert len(r['gains'])==3
                return r['gains'],str(path.relative_to(ROOT))
    return None


def label(anchor):
    s,b,t=(anchor[k] for k in ('seed','band','arrival'))
    path=screen.STORE/f'{s}_{b}/rewards.json'
    if path.exists():return
    prior=known(anchor)
    if prior:
        gains,source=prior
    else:
        source=f'sensing_route_training/forks/{s}_{b}_{t}/pair.json'
        arrival_shift.record((s,b,t),screen.STORE/'forks',lambda x: x==anchor['x'])
        row=read(ROOT/source)
        assert row['hash']==anchor['hash'] and row['x']==anchor['x']
        gains=row['gains']
    atomic(path,dict(**anchor,gains=gains,source=source))


def jobs():
    return [r for s,b in screen.jobs() for r in read(screen.STORE/f'{s}_{b}/screen.json')]


if __name__=='__main__':
    while not all((screen.STORE/f'{s}_{b}/screen.json').exists() for s,b in screen.jobs()):
        time.sleep(3)
    with ProcessPoolExecutor(7) as pool:list(pool.map(label,jobs()))
