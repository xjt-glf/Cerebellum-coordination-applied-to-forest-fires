"""Compute a disjoint tail of the preregistered jobs and atomically publish finished runs."""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from . import screen
from .sealed import verify,REGISTRY,FOLDER
from ..fire_gate.protocol import read,digest
OBTAIN=screen.obtain


def worker(job):
    live=FOLDER.parent
    staged=live.parent/'formal_parallel'/'sol'
    (staged/'runs').mkdir(parents=True,exist_ok=True)
    for folder in ['inbox','answers']:
        try:(staged/folder).symlink_to(os.path.relpath(live/folder,staged),target_is_directory=True)
        except FileExistsError:assert (staged/folder).resolve()==(live/folder).resolve()
    name='_'.join(map(str,job))
    original=live/'runs'/name
    if original.exists():return
    screen.STORE=staged
    screen.obtain=lambda frame,ticket:OBTAIN(frame,'parallel_'+ticket)
    screen.play(job)
    source=staged/'runs'/name
    # symlink() atomically fails on an existing entry, including an in-progress normal run.
    # No two writers ever use the same result or temporary file. Only completed runs are linked.
    try:original.symlink_to(os.path.relpath(source,original.parent),target_is_directory=True)
    except FileExistsError:
        if (original/'result.json').exists():assert digest(original/'steps.json')==digest(source/'steps.json')


def run(start,stop,workers):
    frozen=verify();registry=read(REGISTRY)
    assert 0<=start<stop<=len(registry['sealed_test_seeds'])
    jobs=[(s,-1,r,a) for s in reversed(registry['sealed_test_seeds'][start:stop])
          for r in range(registry['test_runs_per_seed']) for a in ('rl','h3','always',frozen['candidate'])]
    with ProcessPoolExecutor(max_workers=workers) as pool:list(pool.map(worker,jobs))
    verify()


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('start',type=int);ap.add_argument('stop',type=int)
    ap.add_argument('--workers',type=int,default=4);a=ap.parse_args();run(a.start,a.stop,a.workers)
