"""Interactive, persistent expert gate data collection; no automatic expert labels."""
import argparse, hashlib, json, time
from pathlib import Path
from unittest.mock import patch
import cloudpickle
import torch
from . import run
from .model import Gate, features
from .runtime import ROOT as OLD_ROOT, actors, restore_rng, rng_state, execute

ROOT = OLD_ROOT.parent/'mac_gate_teacher_20261107'
SEEDS = [19006000, 19006001, 19006002, 19006003, 19006004, 19006005, 19006006, 19006007, 19006008, 19006009, 19006010]
EVALUATION_ONLY = False

def save(state):
    tmp=ROOT/'driver.tmp'
    with tmp.open('wb') as f: cloudpickle.dump(state,f)
    tmp.replace(ROOT/'driver.pkl')

def load():
    with (ROOT/'driver.pkl').open('rb') as f:return cloudpickle.load(f)

def start():
    assert not (ROOT/'driver.pkl').exists()
    for p in [ROOT,ROOT/'private',ROOT/'inbox',ROOT/'processed']:p.mkdir(parents=True,exist_ok=True)
    low,high=actors(); chk=torch.load(OLD_ROOT/'gate_last.pt',map_location='cpu',weights_only=False)
    model=Gate(chk['dim']);model.load_state_dict(chk['model'])
    state=dict(low=low,high=high,model=model,cost=.001,updates=chk['updates'],episode=None,index=0,completed=[])
    config=dict(seeds=SEEDS, checkpoint=str(OLD_ROOT/'gate_last.pt'),
        labels='manually authored from the current public frame',
        policy='expert controls rollout; 20-step cycle gate')
    if EVALUATION_ONLY:
        config.update(purpose='evaluation only; never train or select checkpoints from these labels',
                      checkpoint_note='used for logged value/log-probability only, not expert choice')
    else:
        config.update(train_seeds=[19006000,19006002,19006003,19006004,19006005,19006006,19006007,19006008],
                      validation_seeds=[19006001], reserved_seeds=[19006009,19006010],
                      notes='no offline imitation is on-policy PPO; validation seed held out')
    (ROOT/'config.json').write_text(json.dumps(config))
    save(state)
    return state

def next_prompt(state):
    if state['episode'] is None:
        if state['index']>=len(SEEDS):
            run.atomic(ROOT/'pending.json',None)
            return None
        state['episode']=run.Episode(SEEDS[state['index']],'expert',state['index'],state['low'],state['high'])
    e=state['episode'];restore_rng(e.rng);f=e.public(state['cost']);e.rng=rng_state()
    context=dict(protocol_version='mac-teacher-v1',frame=f)
    p=dict(ticket=f'{e.key}-{e.cycle:03d}',context_sha256=hashlib.sha256(run.dumps(context).encode()).hexdigest(),**context)
    run.atomic(ROOT/'pending.json',p)
    return p

def apply(state,answer):
    e=state['episode'];p=json.loads((ROOT/'pending.json').read_text());f=p['frame']
    assert answer['ticket']==p['ticket'] and answer['context_sha256']==p['context_sha256']
    choice=answer['choice'];assert choice in ['L','QR'] and (choice=='L' or f['delay_prediction']['available'])
    assert isinstance(answer.get('reason'),str) and answer['reason']
    x=features(f); mask=[True,f['delay_prediction']['available']]
    with torch.no_grad():
        logits,value=state['model'](torch.tensor(x)[None],torch.tensor([mask]));dist=torch.distributions.Categorical(logits=logits)
        a=int(choice=='QR');lp=float(dist.log_prob(torch.tensor([a])))
    row=dict(t=f['t'],features=x.tolist(),mask=mask,action=a,log_prob=lp,value=float(value[0]),policy_version=state['updates'],policy_hash='expert-behavior-not-ppo')
    restore_rng(e.rng)
    if choice=='L':
        execute(e.env,f['rl'],20,people=[],phase='expert_local_preserve_people');e.finish_cycle(row,0);e.rng=rng_state()
    else:
        plan=answer['plan'];run.valid_plan(plan,e.env)
        e.requests+=1;e.last_request=e.env.w.t
        e.pending=dict(public=p,row=row,sample=e.net.sample(f,f['delay_prediction']),created=time.monotonic());e.rng=rng_state()
        e.respond(dict(ticket=p['ticket'],context_sha256=p['context_sha256'],plan=plan),type('D',(),{'cost':state['cost']})())
    split = ('evaluation' if EVALUATION_ONLY else
             'reserved' if e.seed in [19006007,19006008,19006009,19006010] else
             'validation' if e.seed==19006001 else 'train')
    record=dict(ticket=p['ticket'],context_sha256=p['context_sha256'],seed=e.seed,split=split,
        frame=f,features=x.tolist(),choice=choice,reason=answer['reason'])
    run.append(ROOT/'expert_labels.jsonl',record)
    if e.env.w.t==600:
        m=e.finish();state['completed'].append(m);run.append(ROOT/'private/metrics.jsonl',m)
        state['index']+=1;state['episode']=None
    save(state)

def main():
    torch.set_num_threads(1);ap=argparse.ArgumentParser();ap.add_argument('--start',action='store_true');ap.add_argument('--answer');args=ap.parse_args()
    with patch.object(run,'ROOT',ROOT):
        state=start() if args.start else load()
        if args.answer:apply(state,json.loads(Path(args.answer).read_text()))
        p=next_prompt(state);save(state)
        print(json.dumps(dict(completed=len(state['completed']),pending=p),ensure_ascii=False))
if __name__=='__main__':main()
