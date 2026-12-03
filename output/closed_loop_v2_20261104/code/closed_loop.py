"""Public observation / explicit decision loop for the in-session Codex planner.

This module computes observable feedback and candidate information only. It does
not select task labels, targets or personnel orders on the planner's behalf.
"""
import copy
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import convolve

from experiments.local_allocator.environment import DistributedAllocatorEnv, frozen_actor
from lowlevel.obs_builder import shared_cache, resolve_order_target
from lowlevel.task_spec import UavOrder
from webapp.personnel_control import PersonnelController

PROTOCOL = '''CLOSED_LOOP_CODEX_V2
You plan from the supplied public observation only. No true fire grid, future
trajectory or evaluation result is available in this interface. Every call must
jointly reconsider exploration, communication, energy and personnel deployment.
Output explicit UAV labels/targets, personnel commands and a short review of
observed progress and the intent of the next plan. Candidate points are optional
information, not a rule selecting the plan. You may choose any valid coordinate.

Cadence: delay=0 applies now for 20 steps. delay=10 applies this frozen observation's
decision 10 steps later, then executes 20 steps. No refreshing before application.
Anticipate energy and personnel movement during that delay. During waiting the
previous plan continues. An uncovered person's command is released to local auto.

Execution contract: UAV speed <=1 cell/axis/step; sensing is a square radius 4;
person speed .5; UAV-person communication is Euclidean radius 12; base radius 15.
UAV maps are shared globally, person maps only through covered UAV links or
person-person distance <10. No unknown fire => automatic people remain still.
LLM move/contain orders may deploy people proactively, but require delivery.
Personnel completed/expired orders HOLD until auto/replacement/coverage loss.
Inspect these every call and explicitly release or retask. contain chooses a
remembered local fire near its anchor (20-cell tolerance), then a safe approach.
Sector west/east means -x/+x, south/north means -y/+y. Auto is valid when adequate;
do not issue unnecessary commands that reset useful progress or gather everyone
onto the same already-contained fire. Inspect ALL people and ALL known fires.

Maintain useful targets until reached, depleted of information, blocked, or
superseded by a justified urgency. Do not shuttle between saturated tile centers.
Use region unknown counts AND candidate gain AND target gain to monitor value.
Preserve charging until replenished; provide relay relief before departure where
feasible. Coverage and exploration both matter; coverage alone is not success.
Consider travel time, energy, known fire distribution and personnel ETA jointly.

Frame schema (all rows retained in the exact saved prompt):
id = scene seed suffix/delay; t = snapshot time; D = simulated delay.
progress = [explored fraction, newly known cells since last request, mean coverage
since last request, current coverage]. wind = [cos,sin].
U rows = [id,x,y,energy,order,target_distance,return_margin,at_pad,
energy_gained_since_request,current_target_unknown_9x9,covered_person_ids].
order = [task 0/1/2, explicit_target_or_null, rescuer_id_or_null].
P rows = [id,x,y,covered,task,state,resolved_target,remaining_TTL,pending].
Telemetry uses the same globally available personnel positions/status convention
as the prior experiment; disconnected private fire maps are never exposed.
F rows = [cx,cy,known_active_cells,known_approach_W,E,S,N]; all uncontained clusters.
R rows = [tile_id,unknown_cells,candidate_x,candidate_y,unknown_in_candidate_9x9].
All 25 tiles are supplied; id=5*x_bin+y_bin; tile width=20. Candidate maximizes
unknown footprint in that tile, breaks ties toward center; it is not an assignment.
Stations are supplied initially. Return margin subtracts current nearest-pad cost.
Decision JSON list follows frame order; item = {uavs:[4 explicit orders],people:[],
review:"brief progress assessment and intent"}. Valid task aliases: explore,
patrol,relay,charge; personnel: move,contain,hold,retreat,auto. Every frame needs
a fresh reviewed response. Do not use a scripted policy in place of Codex.
'''

def rng_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state().clone()

def restore_rng(s):
    random.setstate(s[0]); np.random.set_state(s[1]); torch.set_rng_state(s[2])

def dump(x):
    return json.dumps(x, ensure_ascii=False, separators=(',',':'))

class PublicFeedback:
    def __init__(self):
        self.last_known = 0
        self.last_t = 0
        self.energy_gained = np.zeros(4, dtype=float)
        self.last_energy = None
        self.eval_steps = []

    def hook(self, env):
        # Evaluation fields are saved separately and never rendered to planner.
        M = shared_cache(env.e)['M']
        e = np.asarray([u.e for u in env.e.uavs], float)
        if self.last_energy is not None:
            self.energy_gained += np.maximum(0, e-self.last_energy)
        self.last_energy = e
        self.eval_steps.append(dict(t=env.w.t,
            burned=int((env.e.grid['burning_state']>0).sum()),
            exploration=float((M>=0).mean()), coverage=env.covs[-1]))

    def observe(self, env, delay):
        e, w = env.e, env.w
        c = shared_cache(e); M = c['M']; known = int((M>=0).sum())
        gains = convolve((M<0).astype(np.int32), np.ones((9,9),np.int32),
                         mode='constant', cval=0)
        regions=[]
        for a in range(5):
            for b in range(5):
                x0,y0=a*20,b*20
                tile=gains[x0:x0+20,y0:y0+20]
                candidates=np.argwhere(tile==tile.max())+np.array([x0,y0])
                center=np.array([x0+10,y0+10])
                target=candidates[np.argmin(((candidates-center)**2).sum(1))]
                regions.append([5*a+b,int((M[x0:x0+20,y0:y0+20]<0).sum()),
                                int(target[0]),int(target[1]),int(gains[tuple(target)])])
        uavs=[]
        for i,(u,o) in enumerate(zip(e.uavs,w.orders)):
            st=min(e.charging_stations,key=lambda st:env.rt.charging.steps_to_pad(u,st))
            cost=e.energy_cost_per_step(i)
            margin=u.e-cost*env.rt.charging.steps_to_pad(u,st)
            target=resolve_order_target(e,i,o,c)[0]
            td=max(abs(target[0]-u.x),abs(target[1]-u.y)) if target else 0
            gain=int(gains[min(99,max(0,round(target[0]))),min(99,max(0,round(target[1])))]) if target else 0
            links=[r.rescuer_id for r in e.rescuers if math.hypot(r.x-u.x,r.y-u.y)<=e.uav_comm_radius]
            uavs.append([i,round(float(u.x),1),round(float(u.y),1),round(float(u.e),1),
                         [o.task,o.target,o.rescuer_id],round(float(td),1),round(float(margin),1),
                         bool(e.at_station(u.x,u.y)),round(float(self.energy_gained[i]),1),gain,links])
        pc=e.personnel_controller; people=[]
        for r in e.rescuers:
            f=pc.person_frame(r);cmd=pc.active.get(r.rescuer_id)
            people.append([r.rescuer_id,round(float(r.x),1),round(float(r.y),1),bool(r.is_covered),
                           f['task'],f['state'],f['target'],
                           max(0,cmd['expires']-w.t) if cmd else None,bool(f['pending'])])
        fires=[]
        for cl in c['clusters']:
            cx,cy=cl['centroid'];aps=cl['approach'];directions=[]
            for dx,dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                qs=[q for q in aps if (q[0]-cx)*dx+(q[1]-cy)*dy>=abs((q[0]-cx)*dy-(q[1]-cy)*dx)]
                directions.append(list(min(qs,key=lambda q:math.hypot(q[0]-cx,q[1]-cy))) if qs else None)
            fires.append([round(cx,1),round(cy,1),cl['size'],*directions])
        recent=env.covs[self.last_t:w.t]
        frame=dict(id=f'{env.seed}/{delay}',t=w.t,D=delay,
                   progress=[round(known/M.size,4),known-self.last_known,
                             round(float(np.mean(recent)),3) if recent else None,
                             round(float(np.mean([r.is_covered for r in e.rescuers])),3)],
                   wind=[round(math.cos(e.wind_direction),2),round(math.sin(e.wind_direction),2)],
                   U=uavs,P=people,F=fires,R=regions)
        self.last_known,self.last_t=known,w.t
        self.energy_gained[:]=0
        return frame

def validate(decision, env):
    if not isinstance(decision.get('review'),str) or not decision['review'].strip():
        raise ValueError('A brief observed-progress review is required')
    orders=decision.get('uavs')
    if not isinstance(orders,list) or len(orders)!=4:raise ValueError('Four UAV orders required')
    for o in orders:
        if o.get('task') not in ['explore','patrol','relay','charge']:raise ValueError('Invalid task')
        if o['task'] in ['explore','patrol'] and o.get('target') is None:raise ValueError('Explicit sensing target required')
        if o['task']=='relay' and o.get('target') is None and o.get('rescuer_id') is None:raise ValueError('Relay recipient required')
        if o.get('target') is not None and not (len(o['target'])==2 and all(isinstance(x,(int,float)) and math.isfinite(x) and 0<=x<100 for x in o['target'])):raise ValueError('Invalid point')
    env.e.personnel_controller.normalize(decision.get('people',[]))

def main():
    import argparse,sys
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    (out/'planner_protocol.txt').write_text(PROTOCOL)
    torch.set_num_threads(1);actor=frozen_actor();runs=[]
    for seed in [19001001,19001002]:
        for delay in [0,10]:
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            env=DistributedAllocatorEnv(seed,4,actor,trajectory=str(out/f'trace_{seed}_{delay}.jsonl.gz'))
            env.e.personnel_controller=PersonnelController(env.e)
            feedback=PublicFeedback();feedback.last_energy=np.array([u.e for u in env.e.uavs],float)
            env._audit_hook=feedback.hook
            runs.append(dict(env=env,delay=delay,feedback=feedback,rng=rng_state(),calls=0))
    print(PROTOCOL,flush=True)
    print('STATIONS '+dump([list(map(float,s)) for s in runs[0]['env'].e.charging_stations]),flush=True)
    while any(r['env'].w.t<600 for r in runs):
        active=[r for r in runs if r['env'].w.t<600];frames=[]
        for r in active:
            restore_rng(r['rng'])
            frames.append(r['feedback'].observe(r['env'],r['delay']))
            r['rng']=rng_state()
        prompt='ROUND '+dump(frames)
        with (out/'exact_prompts.jsonl').open('a') as f:f.write(dump(dict(prompt=prompt,sha256=hashlib.sha256(prompt.encode()).hexdigest()))+'\n')
        print(prompt,flush=True)
        while True:
            line=sys.stdin.readline()
            if not line:raise RuntimeError('Planner disconnected; incomplete run')
            try:
                decisions=json.loads(line)
                if len(decisions)!=len(active):raise ValueError('Wrong decision count')
                for r,d in zip(active,decisions):validate(d,r['env'])
                break
            except (ValueError,TypeError,KeyError) as error:
                print('INVALID '+str(error)+'; resubmit the entire decision list without advancing.',flush=True)
        for r,frame,d in zip(active,frames,decisions):
            env=r['env'];restore_rng(r['rng']);t=env.w.t
            if r['delay']:env.step([o.task for o in env.w.orders],dict(duration=r['delay'],hold_existing=True))
            applied=env.w.t
            env.step([UavOrder.from_llm_json(o).task for o in d['uavs']],dict(duration=20,direct_orders=d['uavs'],personnel_orders=d.get('people',[]),task_source='codex_closed_loop_v2'))
            with (out/'decisions.jsonl').open('a') as f:f.write(dump(dict(frame=frame,decision=d,requested_t=t,applied_t=applied,delay=r['delay']))+'\n')
            r['rng']=rng_state();r['calls']+=1
    # Evaluate only after ALL four independent trajectories have completed.
    for r in runs:
        env=r['env'];metrics=env.metrics();steps=r['feedback'].eval_steps
        metrics.update(delay=r['delay'],planner_version='closed_loop_v2',calls=r['calls'],
                       explored_time_mean=float(np.mean([s['exploration'] for s in steps])))
        metrics['fusion']=.5*(metrics['cov_mean']+metrics['explored_time_mean'])
        with (out/'metrics.jsonl').open('a') as f:f.write(dump(metrics)+'\n')
        with (out/f'eval_{env.seed}_{r["delay"]}.jsonl').open('w') as f:
            for s in steps:f.write(dump(s)+'\n')
        (out/f'personnel_events_{env.seed}_{r["delay"]}.json').write_text(dump(env.e.personnel_controller.events))
        env.close()
    print('COMPLETE: all four 600-step runs saved; evaluation may now be read.',flush=True)

if __name__=='__main__':main()
