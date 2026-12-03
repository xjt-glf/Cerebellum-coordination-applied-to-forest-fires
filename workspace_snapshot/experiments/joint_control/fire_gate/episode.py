import copy,sys
import cloudpickle
import numpy as np
import torch
from .protocol import OUT,OLD,TRAIN,TEST,VERSION,Banded,arrival,atomic,read
from .planner import obtain
from .. import gate20 as old, three_action as three, three_action_model as model,train
from ...mac_gate import run
from ...mac_gate.runtime import actors,local_candidate,rng_state,restore_rng,valid_plan
from ...mac_gate.model import parameter_hash

class Episode(old.Episode):
    def hook(self,env):
        delta_before=self.previous_burn
        super().hook(env)
        delta=self.previous_burn-delta_before
        self.reward_steps[-1]=dict(t=env.w.t,reward=-delta/100.,fire=-delta/100.)

def act(e,f,action,plan,sample,*,arrival_rule=arrival):
    t=f['t']
    if action==0:
        e.background(min(20,600-t),f);return None
    e.wait_action=model.ACTIONS[action]
    e.requests+=1;e.last_request=t
    tm=arrival_rule(t,sample['delay'],sample['failure'])
    e.background(tm['wait'],f,phase='waiting')
    if tm['accepted']:
        e.adopted+=1;e.has_llm=True;e.last_adopted=e.last_returned=e.env.w.t;e.last_result=1
        e.execute(plan['uavs'],tm['formal_steps'],plan['people'],'three_formal')
    else:
        e.failed+=1;e.last_returned=e.env.w.t;e.last_result=2
        if tm['formal_steps']:e.background(tm['formal_steps'],phase='failed')
    return tm

def counterfactual(e,f,mask,plan,sample):
    state=cloudpickle.dumps(e);base=rng_state();end=min(600,f['t']+160);burn=[]
    try:
        for a,legal in enumerate(mask):
            if not legal:burn.append(None);continue
            sim=cloudpickle.loads(state);restore_rng(base)
            act(sim,f,a,plan,sample)
            if sim.env.w.t<end:sim.background(end-sim.env.w.t)
            assert sim.env.w.t==end
            burn.append(sim.previous_burn)
            sim.env.close()
    finally:restore_rng(base)
    return dict(endpoint=end,burned=burn)

def play(stage,seed,arm,version,*,wait_selector=None):
    torch.set_num_threads(1)
    band=(TEST if stage=='test' else {s:b for batch in TRAIN for s,b in batch.items()})[seed]
    dest=OUT/stage/'runs'/f'{seed}_{arm}';(dest/'private').mkdir(parents=True,exist_ok=True)
    if (dest/'result.json').exists():return
    three.ROOT=train.ROOT=dest;three.VERSION=VERSION
    for file in ['public_prompts.jsonl','responses.jsonl']:(dest/file).write_text('')
    gate=model.Gate()
    ck=torch.load(OLD/'policy_2.pt' if arm=='old' else OUT/f'policy_{version}.pt',map_location='cpu',weights_only=False)
    gate.load_state_dict(ck['model']);gate.eval();ph=parameter_hash(gate.policy)
    if wait_selector is not None:
        assert arm=='policy' and ph==wait_selector.base_hash
        ph=wait_selector.policy_hash
    e=Episode(seed,arm,1,*actors());e.net=Banded(seed+70000,band);anchors=[]
    next_anchor=0
    while e.env.w.t<600:
        t=e.env.w.t
        if arm in ('rl','h3'):
            orders=local_candidate(e.env,e.high,'H' if arm=='h3' else 'R')
            n=min(20,600-t);e.execution_log.append(dict(t=t,duration=n,source=arm,orders=orders))
            e.execute(orders,n,phase=arm);e.finish_cycle(dict(t=t,action=0,policy_hash=arm),0);continue
        restore_rng(e.rng)
        f=e.public();available=f['delay_prediction']['available'];mask=[True,available and e.can_hold(),available]
        x=torch.from_numpy(model.features(f))
        with torch.no_grad():
            logits,value=gate(x[None],torch.tensor([mask]));dist=torch.distributions.Categorical(logits=logits);p=dist.probs[0]
            a=(1 if mask[1] else 2 if available else 0) if arm=='reference' else int(torch.multinomial(p,1,generator=e.sample_rng))
            if wait_selector is not None:
                a,p=wait_selector.select(f,p,a,seed,e.cycle)
                dist=torch.distributions.Categorical(probs=p[None])
        row=dict(t=t,features=x.tolist(),mask=mask,action=a,log_prob=float(dist.log_prob(torch.tensor([a]))),value=float(value[0]),probabilities=p.tolist(),policy_hash=ph)
        branch=(stage=='train' and t>=next_anchor and t<570 and available)
        sample=plan=h=None;ticket=f'{seed}-{arm}-{t}'
        if a or branch:
            h,plan=obtain(f,ticket,stage);valid_plan(plan,e.env)
            sample=e.net.sample(f,f['delay_prediction'])
        if branch:
            next_anchor+=120
            anchors.append(dict(t=t,hash=h,**counterfactual(e,f,mask,plan,sample)))
        if a:
            run.append(dest/'public_prompts.jsonl',dict(ticket=ticket,context_sha256=h,frame=f))
            run.append(dest/'responses.jsonl',dict(ticket=ticket,context_sha256=h,plan=plan))
        tm=act(e,f,a,plan,sample)
        if a:
            e.request_log.append(dict(ticket=ticket,hash=h,snapshot_t=t,choice=model.ACTIONS[a],prediction=f['delay_prediction'],private_sample=sample,**tm,adopted=tm['accepted'],end=e.env.w.t))
        e.finish_cycle(row,0);e.rng=rng_state()
    m=e.finish();m.update(band=band,checkpoint=version)
    if abs(m['burned_cells']-m['initial_burn']+100*m['reward'])>1e-5:
        raise ValueError('Non-telescoping fire reward')
    atomic(dest/'forks.json',anchors);atomic(dest/'result.json',m)
if __name__=='__main__':play(sys.argv[1],int(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
