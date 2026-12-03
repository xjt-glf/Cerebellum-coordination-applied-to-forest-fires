"""Read-only historical audits and same-state causal interventions.

All hidden trajectory details are post-hoc diagnostics, never policy inputs.
Historical commands are replayed only when the complete public hash matches.
"""
import argparse, copy, gzip, json, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import cloudpickle
import numpy as np
import torch
from ..mac_gate import run
from ..mac_gate.model import Gate, parameter_hash
from ..mac_gate.runtime import actors, execute, local_candidate, restore_rng, rng_state
from ..mac_gate.test_mac_gate import digest
from . import runner as base, followup as f
from .model import Validator, encode

ROOT = base.REPO/'output/command_validator_revision_20261111'

def jsonl(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines()]

def models():
    low, high = actors()
    gate = Gate(541)
    gate.load_state_dict(torch.load(base.GATE, map_location='cpu', weights_only=False)['model'])
    v = Validator()
    v.load_state_dict(torch.load(f.CHECKPOINT, map_location='cpu', weights_only=False)['model'])
    gate.eval(); v.eval()
    return low, high, SimpleNamespace(model=gate,validator=v,cost=.001,updates=8)

class TraceEpisode(f.Episode):
    def __init__(self,*args):
        self.diagnostic_trace=[]
        super().__init__(*args)
    def hook(self,env):
        super().hook(env)
        if env.w.t % 5 == 0:
            self.diagnostic_trace.append(dict(t=env.w.t,
                people=[dict(id=p.rescuer_id,x=p.x,y=p.y,covered=bool(p.is_covered),
                    target=p.target_pos,known_fire=int(((p.map_info>0)&(p.map_info<2)).sum()),
                    mission=env.e.personnel_controller.person_frame(p)) for p in env.e.rescuers],
                uavs=[dict(x=u.x,y=u.y,e=u.e,order=o.to_dict()) for u,o in zip(env.e.uavs,env.w.orders)],
                burned=self.fb.eval_steps[-1]['burned']))

def replay(source,meta,low,high,driver,callback=None,trace=False,request_callback=None):
    """Replay original stochastic choices explicitly; no new LLM or validator labels."""
    prompts={p['ticket']:p for p in jsonl(source/'public_prompts.jsonl')}
    replies={p['ticket']:p for p in jsonl(source/'responses.jsonl')}
    saved=json.loads((source/'private'/meta['key']/'validator_transitions.json').read_text())
    choices={r['request_t']:r['action'] for r in saved}
    cls=TraceEpisode if trace else f.Episode
    e=cls(meta['seed'],'assistant',meta['index'],low,high)
    with tempfile.TemporaryDirectory() as t,patch.object(run,'ROOT',Path(t)),patch.object(base,'ROOT',Path(t)),patch.object(f,'ROOT',Path(t)):
        while e.env.w.t<600:
            e.advance(driver)
            if e.pending:
                p=e.pending['public'];assert p==prompts[p['ticket']],p['ticket']
                if request_callback is not None:request_callback(e,p)
                e.respond(replies[p['ticket']],driver)
            if e.verify_pending:
                p=e.verify_pending
                if callback is not None:callback(e,p)
                action=choices[p['request_frame']['t']]
                e.verify(dict(ticket=p['ticket'],context_sha256=p['context_sha256'],
                    decision='accept' if action else 'reject',reason='Replay archived action, not a new teacher judgment.'),driver)
        e.close_validator(terminal=True)
    assert e.fb.eval_steps==json.loads((source/'private'/meta['key']/'eval_steps.json').read_text())
    return e

def first_case(reuse=False):
    out=ROOT/'diagnosis';out.mkdir(parents=True,exist_ok=True)
    low,high,d=models();source=f.ROOT
    ms=[m for m in jsonl(source/'private/metrics.jsonl') if m['seed']==19023003]
    blobs=[]
    for mode in ([] if reuse else ['accept_all','assistant']):
        m=next(m for m in ms if m['mode']==mode)
        def capture(e,p):
            if p['arrival_frame']['t']==186:
                blobs.append(cloudpickle.dumps(e))
                (out/f'{mode}_arrival.pkl.gz').write_bytes(gzip.compress(blobs[-1],compresslevel=1))
        e=replay(source,m,low,high,d,capture,True)
        (out/f'actual_{mode}_trace.json').write_text(json.dumps(e.diagnostic_trace))
        print(json.dumps(dict(replayed=mode,burn=e.fb.eval_steps[-1]['burned'],snapshot_bytes=len(blobs[-1]))),flush=True)
        e.env.close()
    if reuse:
        blobs=[gzip.decompress((out/f'{mode}_arrival.pkl.gz').read_bytes()) for mode in ['accept_all','assistant']]
    a,b=[cloudpickle.loads(x) for x in blobs]
    assert digest(a.env)==digest(b.env)
    assert {k:v for k,v in a.verify_pending.items() if k!='ticket'}=={k:v for k,v in b.verify_pending.items() if k!='ticket'}
    initial=blobs[0];results={};final_grids={}
    for variant in ['reject','accept','reject_plus_relay0','reject_plus_patrol3','accept_without_relay0','reject_sham']:
        e=cloudpickle.loads(initial);restore_rng(e.rng);start=e.env.w.t
        plan=e.verify_pending['plan'];rl=local_candidate(e.env,e.high)
        orders=copy.deepcopy(plan['uavs'] if variant.startswith('accept') else rl)
        if variant=='reject_plus_relay0':orders[0]=copy.deepcopy(plan['uavs'][0])
        if variant=='reject_plus_patrol3':orders[3]=copy.deepcopy(plan['uavs'][3])
        if variant=='accept_without_relay0':orders[0]=copy.deepcopy(rl[0])
        execute(e.env,orders,20,people=plan.get('people',[]) if variant.startswith('accept') else [],phase='diagnostic_intervention')
        checkpoints={}
        # Fixed common continuation: RL every 20 steps, no new plans or requests.
        for end in [206,266,346,600]:
            while e.env.w.t<end:
                execute(e.env,local_candidate(e.env,e.high),min(20,end-e.env.w.t),people=[],phase='diagnostic_common_RL')
            ss=e.fb.eval_steps[start:end]
            checkpoints[str(end)]=dict(burn=e.fb.eval_steps[-1]['burned'],
                reward=sum(r['reward'] for r in e.reward_steps[start:end]),
                coverage=float(np.mean([r['coverage'] for r in ss])))
        results[variant]=checkpoints
        final_grids[variant]=(e.env.e.grid['burning_state']>0).copy()
        (out/f'branch_{variant}_trace.json').write_text(json.dumps(e.diagnostic_trace))
        print(json.dumps(dict(variant=variant,result=checkpoints)),flush=True)
        e.env.close()
    assert results['reject']==results['reject_sham']
    np.testing.assert_array_equal(final_grids['reject'],final_grids['reject_sham'])
    np.savez_compressed(out/'counterfactual_burn_maps.npz',**final_grids)
    report=dict(same_arrival_state=True,sham_identical=True,intervention_t=186,first_window=20,
        continuation='RL only every 20 steps, same restored initial state/RNG; not the original future PPO/LLM trajectory',
        original_closed_loop_burn={'accept_all':496,'assistant':525},branches=results)
    (out/'first_case.json').write_text(json.dumps(report,indent=2))

def training_audit():
    out=ROOT/'diagnosis';out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for m in jsonl(base.ROOT/'private/metrics.jsonl'):
        if m['phase']=='train':
            for r in json.loads((base.ROOT/'private'/m['key']/'validator_transitions.json').read_text()):
                rows.append(dict(r,seed=m['seed']))
    v=Validator();ck=torch.load(f.CHECKPOINT,map_location='cpu',weights_only=False);v.load_state_dict(ck['model']);v.eval()
    x=torch.tensor(np.asarray([r['features'] for r in rows]),dtype=torch.float32)
    with torch.no_grad():logit,value,q=v(x);p=logit.softmax(-1)[:,1].numpy();qq=q.numpy()
    pair=np.array([r['paired_returns'] for r in rows]);burn=np.array([[m['burned'] for m in r['paired_metrics']] for r in rows])
    delta=pair[:,0]-pair[:,1];bd=burn[:,1]-burn[:,0];action=(p>=.5).astype(int)
    nz=np.abs(delta)>1e-6
    logs=jsonl(base.ROOT/'training_updates.jsonl')
    prob_stats=lambda p:dict(zip(['min','p10','median','p90','max'],map(float,np.quantile(p,[0,.1,.5,.9,1]))))
    frows=[]
    for m in jsonl(f.ROOT/'private/metrics.jsonl'):
        if m['mode']=='validator':frows+=json.loads((f.ROOT/'private'/m['key']/'validator_transitions.json').read_text())
    # Demonstrate exact feature collisions, not speculative neural saliency.
    sample=frows[0];current=sample['arrival_frame']
    request=next(p['frame'] for p in jsonl(f.ROOT/'public_prompts.jsonl') if p['context_sha256']==sample['request_frame_sha256'])
    p1=copy.deepcopy(sample['plan']);p2=copy.deepcopy(p1)
    p1['uavs'][0]={'task':'explore','target':[50,50]};p2['uavs'][0]={'task':'patrol','target':[50,50]}
    collision=bool(np.array_equal(encode(request,current,p1,sample['elapsed']),encode(request,current,p2,sample['elapsed'])))
    report=dict(train_decisions=len(rows),training_rollouts=16,optimizer_steps=sum(z['optimizer_steps'] for z in logs),
        initial_accept_probability=.8,train_probability=prob_stats(p),
        followup_probability=prob_stats(np.array([r['prob_accept'] for r in frows])),
        followup_rejects=sum(r['action']==0 for r in frows),
        paired_reward_reject_better=int((delta>1e-6).sum()),paired_reward_accept_better=int((delta< -1e-6).sum()),
        paired_reward_tie=int((~nz).sum()),paired_burn_reject_better=int((bd>0).sum()),
        paired_burn_accept_better=int((bd<0).sum()),paired_burn_tie=int((bd==0).sum()),
        paired_reward_advantage_quantiles=prob_stats(delta),paired_reward_abs_below_001=int((np.abs(delta)<.001).sum()),
        actor_action_agreement_non_ties=float(np.mean(action[nz]==(delta[nz]<0))),
        q_delta_correlation=float(np.corrcoef(qq[:,0]-qq[:,1],delta)[0,1]),
        actor_reject_probability_delta_correlation=float(np.corrcoef(1-p,delta)[0,1]),
        final_policy_branch_burn_gain=int(np.sum(burn[:,1]-burn[np.arange(len(rows)),action])),
        explore_patrol_feature_collision=collision,
        updates=[{k:z[k] for k in ['update','decisions','accepts','paired_reject_better','paired_accept_better','optimizer_steps']}|
            {'last_epoch':z['epochs'][-1]} for z in logs])
    (out/'training_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)

def main():
    torch.set_num_threads(1);ap=argparse.ArgumentParser();ap.add_argument('--case',action='store_true');ap.add_argument('--branches-only',action='store_true');ap.add_argument('--training',action='store_true');a=ap.parse_args()
    if a.training:training_audit()
    if a.case or a.branches_only:first_case(a.branches_only)

if __name__=='__main__':main()
