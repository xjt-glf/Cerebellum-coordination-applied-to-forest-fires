"""Matched terminal outcomes for delayed orders that largely repeat an ongoing deployment."""
from concurrent.futures import ProcessPoolExecutor
from . import arrival_shift
from .runtime import ROOT, read

STORE = ROOT / 'repeated_plan_training'
J = arrival_shift.J


def eligible(x):
    return (round(600*x[2]) <= 240 and x[J['inherited_work']] >= .6
            and x[J['contain']] <= .3 and x[J['overlap_with_old_goal']] >= .65)


def jobs():
    selected = []
    for seed, band in dict.fromkeys(arrival_shift.prior.COHORT):
        rows = read(arrival_shift.RISK / f'{seed}_{band}/reference/decisions.json')
        for row in rows:
            if 'arrival' in row and eligible(row['x']):
                selected.append((seed, band, row['arrival']))
    return selected


def measure(job):
    arrival_shift.record(job, STORE, eligible)


if __name__ == '__main__':
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(measure, jobs()))
