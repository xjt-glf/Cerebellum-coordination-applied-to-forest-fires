"""Replay the factual trajectory and intervene on one waiting action per branch."""
import hashlib
import sys
import cloudpickle
import torch
from .common import BASE,DEVELOPMENT,OUT,configure_planner,development_folder,private_folder
from .selector import inputs
from ..fire_gate.protocol import read,atomic,Banded
from ..fire_gate import planner
from ..fire_gate.episode import Episode,act
from .. import three_action_model as model
from ...mac_gate.runtime import actors,restore_rng,rng_state,valid_plan

def decision(e,g):
    restore_rng(e.rng)
    f=e.public();available=f['delay_prediction']['available']
    mask=[True,available and e.can_hold(),available]
    with torch.no_grad():
        logits,_=g(torch.tensor(model.features(f))[None],torch.tensor([mask]))
        probs=logits.softmax(-1)[0]
        chosen=int(torch.multinomial(probs,1,generator=e.sample_rng))
    return f,chosen

def execute(e,f,a,ticket):
    h=plan=s=None
    if a:
        h,plan=planner.obtain(f,ticket,'development')
        valid_plan(plan,e.env);s=e.net.sample(f,f['delay_prediction'])
    timing=act(e,f,a,plan,s)
    e.finish_cycle(dict(t=f['t'],action=a),0)
    e.rng=rng_state()
    return dict(t=f['t'],action=a,h=h,sample=s,timing=timing,burn=e.previous_burn)

def factual(seed,g):
    archived=development_folder(seed)
    private=private_folder(archived)
    original=read(private/'transitions.json');original_steps=read(private/'eval_steps.json')
    recorded={r['snapshot_t']:r for r in read(private/'requests.json')}
    anchors=read(OUT/'protocol.json')['anchors'][str(seed)]
    e=Episode(seed,'old',1,*actors());e.net=Banded(seed+70000,DEVELOPMENT[seed])
    assert e.environment_initial_sha256==read(archived/'result.json')['initial_state_sha256']
    result=[]
    for row in original:
        f,a=decision(e,g);t=f['t']
        assert t==row['t'] and a==row['action']
        if t in anchors:
            state=cloudpickle.dumps((e,f,a,rng_state()))
            path=OUT/'snapshots'/f'{seed}_{t}.pkl'
            path.write_bytes(state)
            result.append(dict(t=t,state_hash=hashlib.sha256(state).hexdigest(),features=inputs(f),factual_action=a))
        ev=execute(e,f,a,f'{seed}_base_{t}')
        if a:
            assert ev['h']==recorded[t]['hash'] and ev['sample']==recorded[t]['private_sample']
        assert ev['burn']==original_steps[row['end']-1]['burned']
    assert e.fb.eval_steps==original_steps
    atomic(OUT/'development'/'runs'/f'{seed}_base.json',dict(seed=seed,factual_burn=e.previous_burn,anchors=result))
    e.env.close()

def alternate(seed,t,g):
    log=OUT/'development'/'runs'/f'{seed}_{t}.json'
    if log.exists():return
    base=read(OUT/'development'/'runs'/f'{seed}_base.json')
    anchor=next(x for x in base['anchors'] if x['t']==t)
    data=(OUT/'snapshots'/f'{seed}_{t}.pkl').read_bytes()
    assert hashlib.sha256(data).hexdigest()==anchor['state_hash']
    e,f,factual_action,state=cloudpickle.loads(data);restore_rng(state)
    assert factual_action in (1,2)
    before=e.previous_burn
    events=[execute(e,f,3-factual_action,f'{seed}_{t}_pivot')]
    archived=private_folder(development_folder(seed))
    expected=next(r for r in read(archived/'requests.json') if r['snapshot_t']==t)
    assert events[0]['h']==expected['hash'] and events[0]['sample']==expected['private_sample']
    while e.env.w.t<600:
        f,a=decision(e,g)
        events.append(execute(e,f,a,f'{seed}_{t}_{f["t"]}'))
    pair={factual_action:base['factual_burn'],3-factual_action:e.previous_burn}
    assert e.env.w.t==600 and len(e.fb.eval_steps)==600
    atomic(log,dict(seed=seed,t=t,band=DEVELOPMENT[seed],**{k:anchor[k] for k in ['state_hash','features','factual_action']},
        prefix_burn=before,hold_burn=pair[1],rl_wait_burn=pair[2],events=events))
    e.env.close()
if __name__=='__main__':
    torch.set_num_threads(1);configure_planner()
    gate=model.Gate();gate.load_state_dict(torch.load(BASE,map_location='cpu',weights_only=False)['model']);gate.eval()
    if len(sys.argv)==2:factual(int(sys.argv[1]),gate)
    else:alternate(int(sys.argv[1]),int(sys.argv[2]),gate)
