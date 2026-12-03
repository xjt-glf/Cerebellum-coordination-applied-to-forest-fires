"""Read-only audit and same-state finite-horizon intervention diagnostics.

Historical trajectories, checkpoints and runtime sources are never overwritten.
Branch outcomes are diagnostic interventions, not new 600-step evaluation arms.
"""
import argparse
import copy
import csv
import json
import math
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cloudpickle
import numpy as np
import torch

from . import baseline_suite as suite, followup, runner
from ..mac_gate import run
from ..mac_gate.model import features_relational
from ..mac_gate.runtime import actors, execute, local_candidate, old_wait_plan, restore_rng, rng_state
from ..mac_gate.latency import timing

ROOT = suite.ROOT.parent / 'gate_diagnostics_20261116'


def read(path):
    return json.loads(path.read_text())


def csv_out(name, rows):
    if not rows:
        return
    with (ROOT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def aggregate():
    ROOT.mkdir(exist_ok=True)
    metrics = suite.jsonl(suite.ROOT / 'private/metrics.jsonl')
    rows, events, decisions, requests, rewards = [], [], [], [], []
    for m in sorted(metrics, key=lambda m: (m['seed'], m['mode'])):
        p = suite.ROOT / 'private' / m['key']
        req = read(p / 'requests.json')
        ev = read(p / 'personnel_events.json')
        transitions = read(p / 'transitions.json')
        counts = Counter(e['event'] for e in ev)
        if req:
            ds = [r['private_sample']['delay'] for r in req]
            gaps = np.diff([0] + [r['snapshot_t'] for r in req] + [600])
            successful = [r for r in req if r.get('adopted', r['accepted'])]
            rows.append(dict(seed=m['seed'], mode=m['mode'], burned=m['burned_cells'],
                requests=len(req), first_request=req[0]['snapshot_t'],
                first_adoption=successful[0]['snapshot_t']+successful[0]['wait'] if successful else None,
                max_request_gap=int(max(gaps)), delay_mean=float(np.mean(ds)),
                delay_p50=float(np.median(ds)), delay_p90=float(np.percentile(ds, 90)),
                delay_min=min(ds), delay_max=max(ds), wait_total=sum(r['wait'] for r in req),
                timeouts=sum(r['status']=='timeout' for r in req), rejected=m['rejected'],
                issued=counts['issued'], activated=counts['activated'],
                coverage_fallback=counts['coverage_fallback'], completed=counts['completed'],
                expired=counts['expired'], no_progress=counts['no_progress']))
        for e in ev:
            events.append(dict(seed=m['seed'], mode=m['mode'], **e))
        for t in transitions:
            prob = math.exp(t['log_prob']) if t['action'] else 1-math.exp(t['log_prob'])
            decisions.append(dict(seed=m['seed'], mode=m['mode'], t=t['t'], end=t['end'],
                action=t['action'], request_probability=prob, predicted_delay=t['features'][10]*40,
                request_age=t['features'][23]*600))
        for r in req:
            requests.append(dict(seed=m['seed'], mode=m['mode'], t=r['snapshot_t'],
                delay=r['private_sample']['delay'], wait=r['wait'], predicted=r['prediction']['mean'],
                network=r['private_sample']['network'], compute=r['private_sample']['compute'],
                gateway_distance=r['prediction']['distances'][r['prediction']['gateway']],
                network_queue=r['prediction']['network_queue'], status=r['status']))
        rs=read(p/'reward_steps.json')
        # Original gate training reward differs from the diagnostic verifier reward.
        old_reward=(m['fusion']-(m['burned_cells']-m['initial_burn'])*.001
            +sum(r['depletion']+r['disconnect'] for r in rs)-.001*m['requests'])
        rewards.append(dict(seed=m['seed'],mode=m['mode'],burned=m['burned_cells'],
            fusion=m['fusion'],requests=m['requests'],gate_training_reward_recomputed=old_reward,
            verifier_diagnostic_reward=m['total_reward']))
    csv_out('per_seed_diagnostics.csv', rows)
    csv_out('gate_decisions.csv', decisions)
    csv_out('request_latencies.csv', requests)
    csv_out('reward_objective.csv', rewards)
    (ROOT/'personnel_events.json').write_text(json.dumps(events, indent=2))
    summary={}
    for mode in ['gate_validator','llm_old']:
        rr=[r for r in requests if r['mode']==mode]
        ds=[r['delay'] for r in rr]
        summary[mode]=dict(requests=len(rr),delay_mean=float(np.mean(ds)),
            delay_p50=float(np.median(ds)),delay_p90=float(np.percentile(ds,90)),
            delay_range=[min(ds),max(ds)],wait_total=sum(r['wait'] for r in rr),
            status=dict(Counter(r['status'] for r in rr)),
            delay_le_15=sum(d<=15 for d in ds),delay_ge_20=sum(d>=20 for d in ds),
            network_mean=float(np.mean([r['network'] for r in rr])),
            compute_mean=float(np.mean([r['compute'] for r in rr])),
            gateway_distance_mean=float(np.mean([r['gateway_distance'] for r in rr])))
    (ROOT/'latency_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


class TracedEpisode(followup.Episode):
    def __init__(self,*args):
        super().__init__(*args)
        self.frames=[]
        self.person_ticks=[]

    def public(self,cost):
        frame=super().public(cost)
        self.frames.append(copy.deepcopy(frame))
        return frame

    def hook(self,env):
        super().hook(env)
        if not hasattr(self,'person_ticks'):
            return
        pc=env.e.personnel_controller
        for p in env.e.rescuers:
            c=pc.active.get(p.rescuer_id)
            if c:
                self.person_ticks.append(dict(t=env.w.t,person_id=p.rescuer_id,
                    task=c['task'],state=c['state'],order_id=c['order_id'],covered=bool(p.is_covered)))


def branch(ep, variant, plan=None, delay=None, accepted=True, horizon=80):
    """Common full simulator state + RNG; only named first action differs.

    All branches use RL after the intervention window; no plans from later states
    are substituted. This measures finite-horizon effects, not final-policy value.
    """
    initial=rng_state()
    e=cloudpickle.loads(cloudpickle.dumps(ep));restore_rng(initial)
    start=e.env.w.t;end=min(600,start+horizon);ev0=len(e.env.e.personnel_controller.events)
    if variant in ['wait_rl','wait_old']:
        left=min(delay,end-start)
        first=True
        while left:
            rl=copy.deepcopy(ep.pending['public']['frame']['wait']) if first else local_candidate(e.env,e.high)
            orders=old_wait_plan(e.env,rl,e.has_llm)[0] if variant=='wait_old' else rl
            n=min(20,left);execute(e.env,orders,n,people=[],phase=variant);left-=n;first=False
        n=min(20,end-e.env.w.t)
        execute(e.env,plan['uavs'] if accepted else local_candidate(e.env,e.high),n,
            people=plan.get('people',[]) if accepted else [],phase='fixed_return_decision')
    else:
        rl=local_candidate(e.env,e.high)
        orders=plan['uavs'] if variant=='accept' else old_wait_plan(e.env,rl,e.has_llm)[0] if variant=='keep_old' else rl
        execute(e.env,orders,min(20,end-start),people=plan.get('people',[]) if variant=='accept' else [],phase=variant)
    while e.env.w.t<end:
        execute(e.env,local_candidate(e.env,e.high),min(20,end-e.env.w.t),people=[],phase='common_rl_continuation')
    ev=e.env.e.personnel_controller.events[ev0:]
    out=dict(variant=variant,start=start,end=end,horizon=end-start,
        burned=e.fb.eval_steps[-1]['burned'],
        mean_coverage=float(np.mean([r['coverage'] for r in e.fb.eval_steps[start:end]])),
        mean_exploration=float(np.mean([r['exploration'] for r in e.fb.eval_steps[start:end]])),
        coverage_fallback=sum(r['event']=='coverage_fallback' for r in ev),
        reward=sum(r['reward'] for r in e.reward_steps[start:end]))
    e.env.close();restore_rng(initial)
    return out


def analyze_replays():
    torch.set_num_threads(1)
    metrics=[m for m in suite.jsonl(suite.ROOT/'private/metrics.jsonl') if m['mode']=='gate_validator']
    prompts={p['ticket']:p for p in suite.jsonl(suite.ROOT/'public_prompts.jsonl')}
    replies={p['ticket']:p for p in suite.jsonl(suite.ROOT/'responses.jsonl')}
    low,high=actors();gate,validator=suite.models()
    driver=SimpleNamespace(model=gate,validator=validator,cost=.001,updates=8)
    (ROOT/'replay').mkdir(exist_ok=True)
    for m in sorted(metrics,key=lambda x:x['seed']):
        dest=ROOT/'replay'/f"{m['seed']}.json"
        if dest.exists():
            print('already complete',m['seed'],flush=True);continue
        original=read(suite.ROOT/'private'/m['key']/'eval_steps.json')
        original_requests=read(suite.ROOT/'private'/m['key']/'requests.json')
        byticket={r['ticket']:r for r in original_requests}
        interventions=[]
        with tempfile.TemporaryDirectory() as tmp, patch.object(run,'ROOT',Path(tmp)), \
                patch.object(runner,'ROOT',Path(tmp)),patch.object(followup,'ROOT',Path(tmp)):
            e=TracedEpisode(m['seed'],m['mode'],m['index'],low,high)
            while e.env.w.t<600:
                e.advance(driver)
                if not e.pending:
                    continue
                pub=e.pending['public'];assert pub==prompts[pub['ticket']]
                answer=replies[pub['ticket']];rec=byticket[pub['ticket']]
                restore_rng(e.rng)
                # Request intervention: same snapshot/plan/delay, different wait strategy.
                if e.has_llm:
                    for kind in ['wait_rl','wait_old']:
                        interventions.append(dict(seed=m['seed'],ticket=pub['ticket'],experiment='waiting_strategy',
                            **branch(e,kind,answer['plan'],rec['wait'],rec['adopted'])))
                if rec['validator_action']==0:
                    initial=rng_state();arrival=cloudpickle.loads(cloudpickle.dumps(e));restore_rng(initial)
                    left=rec['wait'];first=True
                    while left:
                        orders=pub['frame']['wait'] if first else local_candidate(arrival.env,arrival.high)
                        n=min(20,left);execute(arrival.env,orders,n,people=[],phase='original_wait');left-=n;first=False
                    for kind in ['reject','accept']:
                        interventions.append(dict(seed=m['seed'],ticket=pub['ticket'],experiment='verifier_veto',
                            **branch(arrival,kind,answer['plan'],horizon=200)))
                    arrival.env.close();restore_rng(initial)
                e.respond(answer,driver)
                # One cycle of continued approved assignments vs immediate RL switch.
                if rec['adopted'] and e.env.w.t<600:
                    restore_rng(e.rng)
                    for kind in ['reject','keep_old']:
                        interventions.append(dict(seed=m['seed'],ticket=pub['ticket'],experiment='post_formal_handover',
                            **branch(e,kind)))
            assert e.fb.eval_steps==original
            # Coherent queue-announcement perturbation at the same public state.
            sensitivity=[]
            for f in e.frames:
                vals=[]
                for queue in [0,6]:
                    x=features_relational(f);delta=2*(queue-f['delay_prediction']['network_queue'])
                    x[10:13]+=delta/40;x[16]=queue/6
                    with torch.no_grad():
                        logits,_=gate(torch.tensor(x)[None],torch.tensor([[True,f['delay_prediction']['available']]]))
                    vals.append(float(logits.softmax(-1)[0,1]))
                sensitivity.append(dict(t=f['t'],prob_low_queue=vals[0],prob_high_queue=vals[1],
                    delta=vals[1]-vals[0]))
            result=dict(seed=m['seed'],replay_exact=True,frames=e.frames,
                personnel_ticks=e.person_ticks,interventions=interventions,queue_sensitivity=sensitivity)
            dest.write_text(json.dumps(result))
            e.env.close()
        print(json.dumps(dict(seed=m['seed'],replay_exact=True,branches=len(interventions))),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--replay',action='store_true');args=ap.parse_args()
    aggregate()
    if args.replay:
        analyze_replays()


if __name__=='__main__':main()
