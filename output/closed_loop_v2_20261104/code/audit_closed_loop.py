"""Replay saved Codex v2 decisions exactly, with read-only execution diagnostics."""
import argparse
import gzip
import json
import math
import random
from pathlib import Path
import numpy as np
import torch
from experiments.complementarity.closed_loop import PublicFeedback
from experiments.local_allocator.environment import DistributedAllocatorEnv, frozen_actor
from lowlevel.task_spec import UavOrder
from webapp.personnel_control import PersonnelController

def read(path):
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'rt') as f:return [json.loads(x) for x in f]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    decisions=read(args.input/'decisions.jsonl')
    torch.set_num_threads(1);actor=frozen_actor();results=[]
    for seed in [19001001,19001002]:
        for delay in [0,10]:
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            trace=args.out/f'replay_{seed}_{delay}.jsonl.gz'
            env=DistributedAllocatorEnv(seed,4,actor,trajectory=str(trace))
            env.e.personnel_controller=PersonnelController(env.e)
            feedback=PublicFeedback()
            feedback.last_energy=np.array([u.e for u in env.e.uavs],float)
            dead_only=[];living_cov=[];stranded=[];phase={}
            original_coverage=env.e.update_communication_coverage
            def audit_coverage_phase():
                # Coverage is updated BEFORE people move. Compare energy masks
                # at that exact phase, not post-step person positions.
                original_coverage()
                e=env
                active=[u for u in e.e.uavs if u.e>0]
                covered=[];affected=[]
                for person in e.e.rescuers:
                    full_link=(math.hypot(person.x-e.e.base_pos[0],person.y-e.e.base_pos[1])<=e.e.base_comm_radius or
                        any(math.hypot(person.x-u.x,person.y-u.y)<=e.e.uav_comm_radius for u in e.e.uavs))
                    assert full_link==person.is_covered
                    alive_link=(math.hypot(person.x-e.e.base_pos[0],person.y-e.e.base_pos[1])<=e.e.base_comm_radius or
                        any(math.hypot(person.x-u.x,person.y-u.y)<=e.e.uav_comm_radius for u in active))
                    covered.append(alive_link)
                    if person.is_covered and not alive_link:affected.append(person.rescuer_id)
                phase.update(coverage=float(np.mean(covered)),affected=affected)
            env.e.update_communication_coverage=audit_coverage_phase
            def hook(e):
                feedback.hook(e)
                living_cov.append(phase['coverage'])
                if phase['affected']:dead_only.append(dict(t=e.w.t,person_ids=phase['affected']))
                for i,u in enumerate(e.e.uavs):
                    if u.e<=0 and not e.e.at_station(u.x,u.y) and i not in [x['uav'] for x in stranded]:
                        stranded.append(dict(t=e.w.t,uav=i,x=float(u.x),y=float(u.y)))
            env._audit_hook=hook
            for rec in [d for d in decisions if d['frame']['id']==f'{seed}/{delay}']:
                # The exact prompt is JSON: tuple targets serialize as lists.
                frame=json.loads(json.dumps(feedback.observe(env,delay)))
                assert frame==rec['frame'],(seed,delay,env.w.t,'public frame mismatch')
                if delay:env.step([o.task for o in env.w.orders],dict(duration=delay,hold_existing=True))
                d=rec['decision']
                env.step([UavOrder.from_llm_json(x).task for x in d['uavs']],dict(duration=20,
                    direct_orders=d['uavs'],personnel_orders=d.get('people',[]),task_source='codex_closed_loop_v2'))
            metric=env.metrics();env.close()
            original=[s for r in read(args.input/f'trace_{seed}_{delay}.jsonl.gz') for s in r['physical_steps']]
            replay=[s for r in read(trace) for s in r['physical_steps']]
            fields=['t','pos','C','X','L','actual','station_targets','notes','reward']
            assert len(original)==len(replay)==600
            matched=sum(all(a[k]==b[k] for k in fields) for a,b in zip(original,replay))
            assert matched==600,(seed,delay,'physical replay mismatch',matched)
            result=dict(seed=seed,delay=delay,matched_steps=matched,stranded=stranded,
                reported_coverage=metric['cov_mean'],coverage_excluding_depleted=float(np.mean(living_cov)),
                dead_only_person_steps=sum(len(x['person_ids']) for x in dead_only),
                dead_only_steps=dead_only,
                scope='Read-only same-trajectory coverage audit; does not simulate changed communication/map-sharing dynamics.')
            results.append(result)
            print(json.dumps({k:v for k,v in result.items() if k!='dead_only_steps'}),flush=True)
    (args.out/'audit_summary.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':main()
