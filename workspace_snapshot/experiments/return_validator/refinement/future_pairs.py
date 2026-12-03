"""Repeat the same early veto under independent, paired future service noise."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import argparse

import cloudpickle
import numpy as np
import torch

from . import geometry,regime
from .risk_pairs import RISK
from .runtime import ROOT, configure, read, atomic
from .. import engine,common
from ...mac_gate.runtime import rng_state,restore_rng

OUT = ROOT/'future_training'
COHORT = [(s,b) for s,b in regime.trained_jobs()+regime.calibration_jobs()]
FUTURES = (1,2)


def reseed_after(net, t, salt):
    """Keep the service history through arrival. Replace subsequent innovations only."""
    label = f'{net.seed}:{t}:return-future:{salt}'.encode()
    seed = int.from_bytes(sha256(label).digest()[:8], 'little')
    rng = np.random.default_rng(seed)
    net.seed = seed
    for chain in (net.network,net.server):
        before = chain[:t+1].copy()
        for tick in range(t+1,len(chain)):
            old = chain[tick-1]
            chain[tick] = 1-old if rng.random() < (.10 if old else .02) else old
        assert np.array_equal(chain[:t+1],before)


def job(spec):
    seed,band = spec
    assert seed not in common.SEEDS
    source = RISK/f'{seed}_{band}'/'returns.json'
    potential = [z for z in read(source) if z['arrival']<=240]
    dest=OUT/f'{seed}_{band}'
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'returns.json').exists():
        return
    if not potential:
        atomic(dest/'returns.json',[])
        return
    # Preserve the complete support of the earlier proposer in this early window.
    lookup = {r['arrival']:r for r in potential}
    assert len(potential)==len(lookup)
    saved = {}
    configure()
    engine.encode=geometry.encode
    torch.set_num_threads(1)
    def snapshot(e,f,a,cmd,n,row):
        at=row['arrival']
        if at in lookup:
            orig=lookup[at]
            assert orig['hash']==row['hash'] and orig['x']==row['x']
            blob=dest/f'{at}.private'
            with blob.open('wb') as h:
                cloudpickle.dump((e,rng_state()),h)
            saved[at]=(f,a,cmd,n,blob)
    original,_=engine.run(seed,band,0,engine.accept_all,f'futures_{seed}_{band}',None,snapshot)
    assert set(saved)==set(lookup)
    gate=common.gate()
    results=[]
    for at,prior in lookup.items():
        assert prior['reference_burn']==original['burn']
        f,a,cmd,n,blob=saved[at]
        gains=[prior['gain']]
        for salt in FUTURES:
            paired=[]
            for accept in (True,False):
                done=dest/f'{at}_{salt}_{int(accept)}.json'
                if done.exists():
                    paired.append(read(done)['burn'])
                    continue
                with blob.open('rb') as h:
                    e,st=cloudpickle.load(h)
                try:
                    restore_rng(st)
                    reseed_after(e.net,at,salt)
                    engine.apply_return(e,f,a,cmd,n,accept)
                    tag=f'future_{seed}_{band}_{at}_{salt}_{int(accept)}'
                    while e.env.w.t<600:
                        engine.cycle(e,gate,engine.accept_all,tag,[])
                    assert len(e.fb.eval_steps)==600
                    burn=e.previous_burn
                    atomic(done,dict(seed=seed,band=band,arrival=at,hash=prior['hash'],future=salt,accept=accept,burn=burn))
                    paired.append(burn)
                finally:
                    e.env.close()
            gains.append(paired[0]-paired[1])
        results.append(dict(seed=seed,band=band,arrival=at,hash=prior['hash'],gains=gains))
        blob.unlink(missing_ok=True)
    atomic(dest/'returns.json',results)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=5)
    args=ap.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(job,COHORT))
