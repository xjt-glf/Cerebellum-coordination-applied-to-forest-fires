"""Prespecified delay bands and fire-only training protocol."""
from functools import lru_cache
from math import comb, hypot
from pathlib import Path
import hashlib
import json
import numpy as np
from ...mac_gate.latency import Latency

REPO=Path(__file__).resolve().parents[4]
OUT=REPO/'output/fire_gate_five_bands_v1'
OLD=REPO/'output/gate20_independent_19220409_12'
TRAIN=[{19130501:0,19130502:2,19130503:4},{19130504:1,19130505:3,19130506:2}]
TEST={19220413:0,19220414:1,19220415:2,19220416:3,19220417:4}
ARMS=['rl','h3','reference','old','policy']
VERSION='fire_gate_bounded_delay_50_v1'
def read(path):return json.loads(path.read_text())
def atomic(path,obj):
    tmp=path.with_suffix('.partial');tmp.write_text(json.dumps(obj,ensure_ascii=False));tmp.replace(path)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def arrival(t,delay,failure=False):
    wait=min(delay,50,600-t);ok=delay<=50 and t+delay<600 and not failure
    return dict(wait=wait,accepted=ok,status='terminal' if t+wait>=600 else 'timeout' if delay>50 else 'failure' if failure else 'success',formal_steps=min(20,600-t-wait))
@lru_cache(maxsize=8192)
def forecast(n,z,last,age):
    # Network Markov chain matches Latency. The hidden server has a stationary prior.
    pn=1/6+(last-1/6)*(.88**age)
    pmf=np.zeros(n+1)
    for net in (0,1):
        for server in (0,1):
            p=.19+.31*z/100+.27*net+.17*server
            pmf+=(pn if net else 1-pn)*(1/6 if server else 5/6)*np.array([comb(n,k)*p**k*(1-p)**(n-k) for k in range(n+1)])
    c=np.cumsum(pmf)
    return float(pmf@np.arange(n+1)),int(np.searchsorted(c,.5)),int(np.searchsorted(c,.9))
class Banded(Latency):
    def __init__(self,seed,band):
        super().__init__(seed);self.band=band;self.lo=10*band;self.n=10 if band==4 else 9
    def public(self,f):
        t=f['t'];ds=[hypot(u[1],u[2]-50) for u in f['U']]
        live=[i for i,u in enumerate(f['U']) if u[3]>0 and ds[i]<=120]
        g=min(live,key=lambda i:(ds[i],i)) if live else None
        z=min(100,round(ds[g])) if live else 0
        age=t%10;net=int(self.network[t-age])
        mu,med,upper=forecast(self.n,z,net,age)
        return dict(station=[0,50],uplink_range=120,distances=ds,gateway=g,available=g is not None,network_queue=6.*net,announcement_age=age,mean=self.lo+mu,p50=self.lo+med,p90=self.lo+upper,p_timeout=0.,p_failure=.01+.15*(ds[g]/120)**4 if live else 1.,prediction='bounded_binomial_distance_and_partial_queue',delay_band=[self.lo,self.lo+self.n])
    def sample(self,f,p):
        t=f['t'];g=p['gateway'];assert g is not None
        seed=int.from_bytes(hashlib.sha256(f'{self.seed}:{t}:{g}:banded-v1'.encode()).digest()[:8],'little')
        rng=np.random.default_rng(seed);z=min(100,round(p['distances'][g]))
        prob=.19+.31*z/100+.27*self.network[t]+.17*self.server[t]
        return dict(delay=self.lo+int(rng.binomial(self.n,prob)),failure=bool(rng.random()<p['p_failure']),gateway=g)
