import argparse
from concurrent.futures import ProcessPoolExecutor
from .common import SEEDS, STATION,screen,obtain,gate


def reverse_play(job):
    # The existing parallel runner stages each trajectory and publishes a link
    # only when all its files are ready. The forward runner can safely skip it.
    from ..joint_control.return_gate import parallel_eval
    parallel_eval.FOLDER = STATION / 'sealed'
    parallel_eval.OBTAIN = obtain
    gate()
    parallel_eval.worker(job)


def play(job):
    screen.STORE=STATION;screen.obtain=obtain
    gate()
    screen.play(job)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--reverse-from',type=int,default=None);a=ap.parse_args()
    if a.reverse_from is not None and not 0<=a.reverse_from<len(SEEDS):
        ap.error('reverse-from must be a valid seed index')
    seeds=SEEDS if a.reverse_from is None else reversed(SEEDS[a.reverse_from:])
    worker=play if a.reverse_from is None else reverse_play
    jobs=[(s,b,r,arm) for s in seeds for b in range(5) for r in range(3) for arm in ('always','ranked1')]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for _ in pool.map(worker,jobs):pass
