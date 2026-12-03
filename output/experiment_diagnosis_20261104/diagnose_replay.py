"""Replay archived commands; ablations are fixed-plan diagnostics, not new LLM runs."""
import collections
import copy
import gzip
import json
import random
from pathlib import Path
import numpy as np
import torch
from joint_pilot import compact
from experiments.local_allocator.environment import DistributedAllocatorEnv, frozen_actor
from experiments.local_allocator.protocol import resolve_all
from lowlevel.obs_builder import shared_cache
from lowlevel.task_spec import UavOrder
from webapp.personnel_control import PersonnelController

ROOT = Path('out/individual_maps')
OUT = ROOT / 'diagnosis'
OUT.mkdir(exist_ok=True)

class ReleaseTerminal(PersonnelController):
    def prepare(self, tick):
        super().prepare(tick)
        for person in self.env.rescuers:
            rid = person.rescuer_id
            cmd = self.active.get(rid)
            if cmd and cmd['state'] in {'completed', 'expired'}:
                del self.active[rid]
                person.target_pos, person.status, person.cluster_anchor = None, 'idle', None
                person.cached_path = person.cached_path_target = None
                self.event(tick, rid, 'diagnostic_release', previous_state=cmd['state'])
        return set(self.active)

def run(seed, variant, actor):
    folder = ROOT / ('codex' if seed == 19001000 else 'codex_additional')
    decisions = [json.loads(x) for x in (folder / 'decisions.jsonl').read_text().splitlines()]
    decisions = [d for d in decisions if d['obs']['seed'] == seed and d['delay'] == 0]
    original = [json.loads(x) for x in gzip.open(folder / f'trace_{seed}_0.jsonl.gz', 'rt')]
    trace = OUT / f'replay_{seed}_{variant}.jsonl.gz'
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    e = DistributedAllocatorEnv(seed, 4, actor, trajectory=str(trace))
    pc = (ReleaseTerminal if variant == 'release_terminal' else PersonnelController)(e.e)
    e.e.personnel_controller = pc
    samples, people, interrupted = [], [], []
    def hook(env):
        samples.append(float((shared_cache(env.e)['M'] >= 0).mean()))
        people.append(dict(t=env.w.t, persons=[dict(
            id=r.rescuer_id, pos=[float(r.x),float(r.y)],
            covered=bool(r.is_covered),
            state=pc.active.get(r.rescuer_id, {}).get('state', 'auto'),
            task=pc.active.get(r.rescuer_id, {}).get('task', 'auto'),
            known_active=int(((r.map_info>0)&(r.map_info<2)).sum()),
            target=list(r.target_pos) if r.target_pos is not None else None,
        ) for r in env.e.rescuers]))
    e._audit_hook = hook
    for rec in decisions:
        obs = compact(e); obs['delay'] = 0
        orders = copy.deepcopy(rec['decision']['uavs'])
        actions = [UavOrder.from_llm_json(x).task for x in orders]
        if variant == 'refresh_explore':
            resolved = resolve_all(e.snapshot(), dict(enumerate(actions)))
            for i,a in enumerate(actions):
                if a == 0:
                    orders[i] = resolved[i]
        for i,(old,new) in enumerate(zip(e.w.orders, actions)):
            u=e.e.uavs[i]
            if old.task==2 and new!=2 and not e.e.at_station(u.x,u.y):
                interrupted.append(dict(t=e.w.t,uav=i,pos=[float(u.x),float(u.y)],energy=float(u.e),next=orders[i]))
        e.step(actions, {'duration':20, 'direct_orders':orders,
                        'personnel_orders':rec['decision'].get('people',[]),
                        'task_source':'codex_delay'})
    metrics=e.metrics(); metrics['explored_time_mean']=float(np.mean(samples))
    e.close()
    replay=[json.loads(x) for x in gzip.open(trace, 'rt')]
    # Being off a pad at the boundary does not imply charging never completed.
    # Exclude windows with any energy increase (a recharge may finish then drift).
    aborted=[]
    for item in interrupted:
        previous=next(r for r in replay if r['t']==item['t']-20)
        i=item['uav']
        energies=[previous['broadcast']['uavs'][i]['energy']]+[s['pos'][i][2] for s in previous['physical_steps']]
        if not any(b>a for a,b in zip(energies,energies[1:])):
            aborted.append(item)
    fields=['pos','C','X','L','actual','station_targets','notes']
    equal_steps=sum(all(a[k]==b[k] for k in fields)
                    for old,new in zip(original,replay)
                    for a,b in zip(old['physical_steps'],new['physical_steps']))
    counter=collections.Counter(p['state'] for tick in people for p in tick['persons'])
    terminal_fire=collections.Counter(p['state'] for tick in people for p in tick['persons']
                                     if p['known_active'] and p['state'] in {'completed','expired'})
    result=dict(seed=seed,variant=variant,
                matching_physical_steps=equal_steps,metrics=metrics,
                person_step_states=dict(counter),terminal_with_known_fire=dict(terminal_fire),
                charge_aborted_without_replenishment=aborted,events=pc.events)
    (OUT/f'detail_{seed}_{variant}.json').write_text(json.dumps(result,indent=2))
    with gzip.open(OUT/f'people_{seed}_{variant}.jsonl.gz','wt') as f:
        for x in people:f.write(json.dumps(x)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='events'}),flush=True)
    return result

if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--variants', nargs='+', default=['original','release_terminal'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[19001000,19001001,19001002])
    args=parser.parse_args()
    torch.set_num_threads(1)
    actor=frozen_actor()
    results=[run(seed,variant,actor) for variant in args.variants
             for seed in args.seeds]
    (OUT/('replay_'+'_'.join(args.variants)+'_summary.json')).write_text(json.dumps(results,indent=2))
