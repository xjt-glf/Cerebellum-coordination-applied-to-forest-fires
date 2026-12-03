"""Shared planning/receipt repair, frozen gate, two prespecified regressions."""
import argparse
import copy
import json
import math
from pathlib import Path

import cloudpickle
import numpy as np
import torch

from . import execution, four_arm, three_action as three, three_action_model as model, train
from .three_action_report import digest
from ..mac_gate import run
from ..mac_gate.runtime import actors, RUNTIME
from ..mac_gate.model import parameter_hash

ROOT=train.REPO/'output/planning_loop_revision_20261118'
SOURCE=train.REPO/'output/three_action_gate_20261117/frozen.pt'
SEEDS=[19200008,19200009]
MODES=['reference_eval','policy_eval']
VERSION='planning_loop_v1_frozen_gate_local_receipt_check'
PROTOCOL=three.PROTOCOL+'''
SHARED PLANNING LOOP REVISION v1 (both LLM arms):
Keep distinct spatial survey responsibilities. R enumerates all 25 tiles;
planning.zones summarizes unknown fractions and fresh survey footprints. Do not
abandon a whole unknown quadrant merely because the first fire is discovered.
Use moving scouts to cover gaps; preserve unfinished useful survey destinations
unless urgent escort/energy requirements justify a documented change. A scout
that has arrived must receive a new informative target or explicit useful relay.
Distribute crews using observed fire fronts, approachable sides, delivered crew
positions, existing assignments and travel time (speed .5). Avoid moving all ten
people across a scene to every new front. Preserve useful advancing subteams,
stage reserves on covered central corridors, and leave enough UAV capacity for
the resulting number of separated ground teams. Do not assume unseen fires.
planning.fronts lists per-front straight-line ETA estimates from public telemetry
and nearest front assignments; they are lower bounds, not path guarantees.
Budget prediction P90 for relay/charge handovers; a relay is relieved only when
the replacement's observed geometry/energy supports the moving team. Explicit
explore targets may provide more precise bridge positions than a relay actor.
Read all mission waypoints and progress before issuing new personnel commands.
Project movement during the predicted wait, avoid rearward staging points, and
prefer a nearby accessible contain side to a long detour whenever feasible.
Only move/retreat waypoints are routes; contain ignores those routes and chooses
an approach on the receiving person's map. Unknown/burned shortcuts are unsafe.
At actual personnel receipt the shared local executor may remove redundant
intermediate waypoints only when the straight shortcut is fully known healthy
on that person's private map. It can replace a burned waypoint with the legacy
safe projection and records the change. Target selection remains the planner's;
no hidden global fire state or another person's map is available to this repair.
No rule forces an LLM request; latency, all-accept verifier and 20-step formal
execution remain as before. Review survey balance, crew allocation/progress and
delay/relay handover in every plan's review. Same effort and rights for both arms.
'''


def known_clear_segment(map_info, a, b):
    """Conservative supercover: unknown cells and any affected cells block."""
    a,b=np.asarray(a,float),np.asarray(b,float)
    steps=max(1,int(np.max(np.abs(b-a))*4)+1)
    for p in np.linspace(a,b,steps+1):
        # Include both cells at a rounding boundary, preventing corner cuts.
        lo=np.floor(p+.5-1e-8).astype(int);hi=np.floor(p+.5+1e-8).astype(int)
        for x in range(lo[0],hi[0]+1):
            for y in range(lo[1],hi[1]+1):
                if not (0<=x<map_info.shape[0] and 0<=y<map_info.shape[1]):return False
                if map_info[x,y]!=0:return False
    return True


def trim_route(position, points, map_info):
    points=copy.deepcopy(points);removed=[]
    # Waypoints carry route geometry, not independent service objectives.
    # Keep the final destination, and never bypass an unknown/affected corridor.
    while len(points)>1:
        old=math.dist(position,points[0])+math.dist(points[0],points[1])
        shortcut=math.dist(position,points[1])
        if old-shortcut<=2 or not known_clear_segment(map_info,position,points[1]):break
        removed.append(points.pop(0))
    return points,removed


class PersonnelController(execution.PersonnelController):
    def prepare(self,tick):
        result=super().prepare(tick)
        for p in self.env.rescuers:
            cmd=self.active.get(p.rescuer_id)
            if not cmd or cmd['task'] not in ['move','retreat'] or cmd.get('receipt_checked'):continue
            # Local receipt: using one's own location/map is permitted even when
            # those data were unavailable to the delayed remote planner.
            before=copy.deepcopy(cmd['waypoints']);points=copy.deepcopy(before)
            for i,point in enumerate(points):
                x,y=map(round,point)
                if p.map_info[x,y]>0:
                    safe=self._safe_goal(point,p)
                    if safe is not None:
                        points[i]=list(safe)
                        self.event(tick,p.rescuer_id,'receipt_safe_projection',old=point,new=list(safe),order_id=cmd['order_id'])
            points,removed=trim_route((p.x,p.y),points,p.map_info)
            cmd['waypoints']=points;cmd['index']=0;cmd['receipt_checked']=True
            if points[-1]!=before[-1]:cmd['target']=copy.deepcopy(points[-1])
            if removed:
                self.event(tick,p.rescuer_id,'receipt_route_trim',removed=removed,remaining=points,
                    position=[p.x,p.y],order_id=cmd['order_id'])
            if before!=points:p.cached_path=p.cached_path_target=None
        return result


class Episode(three.Episode):
    def __init__(self,*args):
        super().__init__(*args)
        self.env.e.personnel_controller=PersonnelController(self.env.e)
        self.env.capture_telemetry(initial=True)
        self.survey_seen=np.full((100,100),-1,np.int32)

    def mark_survey(self):
        # Aircraft coordinates and sensing geometry are public; no true grid.
        for u in self.env.e.uavs:
            if u.e<=0:continue
            x,y=int(round(u.x)),int(round(u.y));r=int(self.env.e.sense_radius)
            self.survey_seen[max(0,x-r):min(100,x+r+1),max(0,y-r):min(100,y+r+1)]=self.env.w.t

    def hook(self,env):
        super().hook(env);self.mark_survey()

    def public(self,cost=train.COST):
        f=super().public(cost);t=f['t'];zones=[]
        for r in f['R']:
            xb,yb=divmod(r[0],5);seen=self.survey_seen[xb*20:(xb+1)*20,yb*20:(yb+1)*20]
            zones.append([r[0],round(r[1]/400,2),round(float(((seen>=0)&(t-seen<=60)).mean()),2)])
        fronts=[]
        for i,cl in enumerate(f['F']):
            estimates=[];assigned=[]
            for p in f['P']:
                approaches=[q for q in cl[3:] if q is not None]
                eta=min((math.dist(p[1:3],q)*2 for q in approaches),default=math.dist(p[1:3],cl[:2])*2)
                estimates.append([p[0],round(eta),p[4]])
                if p[7] is not None and p[5]!='auto':
                    nearest=min(range(len(f['F'])),key=lambda j:math.dist(p[7],f['F'][j][:2]))
                    if nearest==i and math.dist(p[7],cl[:2])<25:assigned.append(p[0])
            fronts.append(dict(i=i,assigned=assigned,eta=estimates))
        f['planning']=dict(zones=zones,fronts=fronts,
            receipt_rule='Private-map known-clear shortcut; final destination retained unless burned safe projection',
            zones_schema='tile,unknown_fraction,fraction_sensed_last60; tile=5*xbin+ybin',
            eta_schema='person_id,straight_line_lower_bound_steps,telemetry_age')
        return f


def configure():
    three.ROOT=train.ROOT=four_arm.ROOT=ROOT
    three.VERSION=VERSION
    four_arm.SEEDS=SEEDS;four_arm.MODES=MODES


class Driver(four_arm.Driver):
    def __init__(self):
        self.low,self.high=actors();ck=torch.load(SOURCE,map_location='cpu',weights_only=False)
        self.gate=model.Gate();self.gate.load_state_dict(ck['model']);self.updates=4
        self.frozen_hash=parameter_hash(self.gate);self.scene=0;self.phase='evaluation'
        self.finished=[];self.metrics=[];self.cache={}
        sources=[Path(__file__),Path(three.__file__),Path(model.__file__),Path(execution.__file__),Path(four_arm.__file__)]
        run.atomic(ROOT/'preregister.json',dict(seeds=SEEDS,modes=MODES,horizon=600,
            source_checkpoint=str(SOURCE.relative_to(train.REPO)),checkpoint_sha256=digest(SOURCE),
            model_hash=self.frozen_hash,policy_hash=parameter_hash(self.gate.policy),
            new_training=False,optimizer_steps=0,environment_version=VERSION,
            unchanged='Fire/terrain/person speed/maps/communication, low actor, gate input dimension and weights, variable latency, QH/QR/L semantics, all-accept verifier, 20-step formal cycle',
            changed='Common public survey/allocation feedback, common planning protocol, local private-map receipt route validation',
            indices={str(s):1002+i for i,s in enumerate(SEEDS)},
            planning='Same assistant, immutable own public snapshot only, equal full planning effort; no old seed-specific fire coordinates in protocol or code',
            criteria='Report both paired regressions and all outcomes, before/after fire and coverage; not an unseen-seed win-rate estimate. Do not train gate in this run.',
            source_sha256={p.name:digest(p) for p in sources},runtime_manifest_sha256=digest(RUNTIME/'manifest.json')))
        (ROOT/'planner_protocol.txt').write_text(PROTOCOL)
        self.start_scene()

    def start_scene(self):
        self.episodes=[Episode(SEEDS[self.scene],mode,1002+self.scene,self.low,self.high) for mode in MODES]
        assert len({e.environment_initial_sha256 for e in self.episodes})==1


def main():
    from . import planning_loop as app
    torch.set_num_threads(1);app.configure()
    ap=argparse.ArgumentParser();ap.add_argument('--start',action='store_true');ap.add_argument('--answers');a=ap.parse_args()
    (ROOT/'private').mkdir(parents=True,exist_ok=True)
    if a.start:
        assert not (ROOT/'private/driver.pkl').exists();d=app.Driver()
    else:d=cloudpickle.loads((ROOT/'private/driver.pkl').read_bytes())
    cfg=json.loads((ROOT/'preregister.json').read_text())
    for name,h in cfg['source_sha256'].items():assert digest(Path(__file__).parent/name)==h,name
    assert digest(SOURCE)==cfg['checkpoint_sha256']
    visible={p['ticket']:p for p in d.events()};answers=[]
    if a.answers:
        for ticket,plan in json.loads(Path(a.answers).read_text()).items():
            answers.append(dict(ticket=ticket,context_sha256=visible[ticket]['context_sha256'],plan=plan))
    print(run.dumps(d.advance(answers)))


if __name__=='__main__':main()
