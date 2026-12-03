"""Versioned execution repair shared by both learned and always-LLM arms.

No historical runtime file is modified. Person map access, link loss and local
navigation retain the frozen environment's semantics. Feedback reaches the brain
only through CausalEnv's existing delivered telemetry cache.
"""
import copy
import math
from collections import deque

from ..mac_gate.runtime import CausalEnv, old_wait_plan
from webapp.personnel_control import PersonnelController as LegacyController

VERSION='joint_control_v3_completion_progress_causal_telemetry'


def canonical_route(command):
    points=copy.deepcopy(command.get('waypoints',[]))
    target=command.get('target')
    if target is not None and (not points or list(points[-1])!=list(target)):
        if len(points)>=8:raise ValueError('Final target must fit within eight waypoints')
        points.append(list(target))
    return points


def route_length(position,points):
    length=0.;previous=position
    for point in points:
        length+=math.dist(previous,point);previous=point
    return float(length)


class PersonnelController(LegacyController):
    def __init__(self,env):
        super().__init__(env)
        self.progress_history={};self.progress={};self.last_event={}

    def event(self,tick,rid,kind,**extra):
        super().event(tick,rid,kind,**extra)
        self.last_event[rid]=dict(t=tick,kind=kind,reason=extra.get('reason'))

    def normalize(self,orders):
        normalized=super().normalize(orders)
        for command in normalized:
            command['waypoints']=canonical_route(command)
        return normalized

    def prepare(self,tick):
        super().prepare(tick)
        for person in self.env.rescuers:
            cmd=self.active.get(person.rescuer_id)
            if not cmd:continue
            reason=None
            if cmd['state']=='expired':reason='expired'
            elif cmd['state']=='completed' and cmd['task']!='hold':reason='completed'
            if reason:
                del self.active[person.rescuer_id]
                person.target_pos,person.status,person.cluster_anchor=None,'idle',None
                person.cached_path=person.cached_path_target=None
                self.event(tick,person.rescuer_id,'automatic_release',reason=reason,order_id=cmd['order_id'])
        return set(self.active)

    def after_move(self,tick):
        super().after_move(tick)
        for person in self.env.rescuers:
            rid=person.rescuer_id;cmd=self.active.get(rid);position=(float(person.x),float(person.y))
            if cmd and cmd['task'] in ['move','retreat']:
                points=cmd['waypoints'][cmd['index']:]
                signature=(cmd['order_id'],'route')
            else:
                points=[person.target_pos] if person.target_pos is not None else []
                signature=(cmd['order_id'] if cmd else 'auto',tuple(points[0]) if points else None)
            remaining=route_length(position,points)
            previous=self.progress_history.get(rid)
            if previous is None or previous[0]!=signature:
                previous=(signature,deque(maxlen=21));self.progress_history[rid]=previous
            history=previous[1];history.append((tick,position,remaining))
            elapsed=tick-history[0][0]
            improvement=history[0][2]-remaining
            displacement=math.dist(history[0][1],position)
            # Detect net failure to approach a stable goal, including oscillation.
            stalled=bool(points and remaining>1.5 and elapsed>=20 and improvement<.5)
            was_stalled=self.progress.get(rid,{}).get('stalled',False)
            if stalled and not was_stalled:
                self.event(tick,rid,'progress_stalled',remaining=remaining,improvement=improvement,displacement=displacement)
                person.cached_path=person.cached_path_target=None
            if stalled and cmd and cmd['task']!='hold' and cmd['state'] not in ['completed','expired','working']:
                cmd['state']='blocked'
            self.progress[rid]=dict(remaining=remaining,improvement=improvement,
                displacement=displacement,window=elapsed,stalled=stalled,
                order_age=tick-cmd['received_tick'] if cmd else 0)

    def person_frame(self,person):
        frame=super().person_frame(person)
        frame['execution_progress']=copy.deepcopy(self.progress.get(person.rescuer_id,{}))
        frame['execution_event']=copy.deepcopy(self.last_event.get(person.rescuer_id))
        return frame


def install(env):
    env.e.personnel_controller=PersonnelController(env.e)
    env.capture_telemetry(initial=True)


def delivered_missions(env):
    """Never query the live controller for an uncovered person's state."""
    result=[]
    for pid in sorted(env.telemetry):
        packet=env.telemetry[pid];q=packet['frame'];g=q.get('execution_progress',{})
        ev=q.get('execution_event')
        if ev and ev['kind']=='automatic_release':
            # The event payload records the acknowledgement; no hidden target.
            outcome=ev['reason']
        else:outcome=ev['kind'] if ev else 'none'
        result.append(dict(id=pid,packet_t=packet['t'],order_age=g.get('order_age',0),
            remaining=g.get('remaining',0),progress=g.get('improvement',0),movement=g.get('displacement',0),
            stalled=g.get('stalled',False),window=g.get('window',0),
            outcome=outcome,outcome_age=env.w.t-ev['t'] if ev else 600,
            waypoints=copy.deepcopy(q.get('waypoints',[]))))
    return result


def background_orders(env,frame,has_llm,always_old=False):
    """RL supplies free assignments; preserve finite valid work commitments.

    This executor never forces a request or acceptance. Both arms share it.
    Always-LLM keeps all valid old assignments while waiting, as specified.
    """
    rl=copy.deepcopy(frame['rl']);old,fallback=old_wait_plan(env,rl,has_llm)
    protected=[]
    people={p[0]:p for p in frame['P']}
    for u in frame['U']:
        i=u[0];task=u[4][0]
        keep=bool(always_old and i not in fallback)
        if task==2 and 0<u[3]<570:
            rl[i]=dict(task='charge');protected.append(i);continue
        if has_llm and i not in fallback and env.ages[i]<100:
            if task==0:keep=True
            elif task==1 and u[6]>60:
                ids=set(u[10]);ids.add(u[4][2])
                # A deliberate reacquisition trip must be allowed to reach the
                # last reported position even when that packet is already old.
                # This never substitutes the person's hidden current position.
                keep=keep or u[5]>12 or any(pid in people and people[pid][4]<=40 and
                    (people[pid][5] in ['move','contain','retreat','hold'] or people[pid][7] is not None)
                    for pid in ids)
        if keep:rl[i]=old[i];protected.append(i)
    return rl,protected
