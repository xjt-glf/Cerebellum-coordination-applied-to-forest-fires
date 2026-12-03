"""Acquire new rewards specifically at the deployed verifier's decision boundary."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import sys
import cloudpickle
import torch
from . import precision_option, air_contrast
from .future_pairs import reseed_after
from .runtime import ROOT,read,atomic,configure
from .. import engine,common
from ...joint_control import three_action_model
from ...joint_control.return_gate.core import new_env
from ...joint_control.fire_gate.protocol import arrival
from ...mac_gate.latency import timing
from ...mac_gate.runtime import rng_state,restore_rng

STORE=ROOT/'veto_boundary_support'
WORLDS=tuple(range(18328101,18328125))
SALTS=(0,401,402,403,404,405)
INCUMBENT=ROOT/'models'/f'{precision_option.VERSION}.npz'


def jobs():
    return [(s,b) for i,s in enumerate(WORLDS) for b in (-1,i%5)]


def register():
    STORE.mkdir(exist_ok=True)
    spec=dict(training_worlds=list(WORLDS),settings=jobs(),through_step=240,service_innovations=list(SALTS),
              scope='Training-only. At an actual PPO request with no fire yet publicly observed, retain its original signed GPT-6.1 Sol order. Resample the simulator service law at the same request with the past network history unchanged. Never use burn to select a receipt.',
              selection='At most one opportunity per world and profile. Prefer the first veto of the frozen policy in deterministic request/salt order. If none, retain the first near miss (score from -25 to below the learned -10 threshold). Do not pool these oversampled states into deployment prevalence.',
              training_return='Three continuation streams, each with accept versus reject from the identical receipt. Primary target is whether a veto actually reduces terminal burned cells at 600 ticks.',
              priority='Gather support at actual vetoes; all previous prospective panels and the 50 formal worlds are excluded from fitting.')
    if not (STORE/'protocol.json').exists():atomic(STORE/'protocol.json',spec)


def sample(job):
    s,b=job;path=STORE/f'{s}_{b}';path.mkdir(parents=True,exist_ok=True)
    if (path/'summary.json').exists():return
    configure();torch.set_num_threads(1);engine.encode=air_contrast.encode
    original=engine.obtain;gate=common.gate();model=precision_option.Policy(INCUMBENT)
    env=new_env(s,b,0);best=None;examined=False;count=0
    def probe(f,tag):
        nonlocal best,count
        h,cmd=original(f,tag);t=f['t']
        if examined or f['F'] or t>240 or (best and best[0]=='veto'):
            return h,cmd
        if not any(p[5] in ('move','contain') for p in f['P']):return h,cmd
        gate_action=gate.decide(f)['action_index']
        assert gate_action in (1,2)
        base=rng_state();snapshot=cloudpickle.dumps(env)
        try:
            seen=set()
            for salt in SALTS:
                sim=cloudpickle.loads(snapshot);restore_rng(base)
                try:
                    if salt:reseed_after(sim.net,t,salt)
                    draw=sim.net.sample(f,f['delay_prediction'])
                    tm=(timing if sim.natural_delay else arrival)(t,draw['delay'],draw['failure'])
                    if not tm['accepted'] or tm['wait'] in seen:continue
                    seen.add(tm['wait'])
                    sim.wait_action=three_action_model.ACTIONS[gate_action]
                    sim.requests+=1;sim.last_request=t
                    sim.background(tm['wait'],f,phase='waiting')
                    now=sim.peek();x=air_contrast.encode(f,now,cmd)
                    if not precision_option.opportunity(x):continue
                    count+=1;g=precision_option.raw_score(model.parent,x)
                    fires=precision_option.matches(precision_option.features(x,g),model.pars)
                    if not fires and (g < -25 or best is not None):continue
                    tag='veto' if fires else 'near'
                    best=(tag,cloudpickle.dumps((sim,rng_state())),f,gate_action,cmd,tm['formal_steps'],
                          dict(seed=s,band=b,t=t,arrival=now['t'],hash=h,delay=tm['wait'],sample_salt=salt,
                               actual_veto=bool(fires),score=g,x=x.tolist()))
                    if fires:break
                finally:sim.env.close()
        finally:restore_rng(base)
        return h,cmd
    def record(e,f,a,cmd,n,row):
        nonlocal examined
        if precision_option.opportunity(row['x']):examined=True
    try:
        engine.obtain=probe
        while env.env.w.t<=240 and not examined and not (best and best[0]=='veto'):
            engine.cycle(env,gate,engine.accept_all,f'boundary_{s}_{b}',[],record)
    finally:
        env.env.close();engine.obtain=original
    if best is None:
        atomic(path/'summary.json',dict(seed=s,band=b,eligible=False,public_opportunities=count))
        return
    desc,blob,frame,action,cmd,n,row=best
    gains=[]
    for continuation in (0,1,2):
        burns=[]
        for adopt in (True,False):
            target=path/f'{continuation}_{int(adopt)}.json'
            if not target.exists():
                e,st=cloudpickle.loads(blob);restore_rng(st)
                try:
                    if continuation:reseed_after(e.net,row['arrival'],continuation)
                    engine.apply_return(e,frame,action,cmd,n,adopt)
                    while e.env.w.t<600:
                        engine.cycle(e,gate,engine.accept_all,f'bound_return_{s}_{b}_{continuation}_{int(adopt)}',[])
                    assert len(e.fb.eval_steps)==600
                    atomic(target,dict(burn=e.previous_burn,anchor_hash=row['hash'],receipt=row['arrival'],service_draw=row['sample_salt']))
                finally:e.env.close()
            item=read(target);assert (item['anchor_hash'],item['receipt'],item['service_draw'])==(row['hash'],row['arrival'],row['sample_salt'])
            burns.append(item['burn'])
        gains.append(burns[0]-burns[1])
    atomic(path/'summary.json',dict(**row,eligible=True,kind=desc,gains=gains,public_opportunities=count))


if __name__=='__main__':
    register()
    with ProcessPoolExecutor(6) as pool:list(pool.map(sample,jobs()))
