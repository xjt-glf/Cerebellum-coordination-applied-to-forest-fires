import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cloudpickle
import numpy as np
import torch

from . import train,execution as ex,models
from ..mac_gate.runtime import actors,execute,restore_rng
from ..mac_gate.model import parameter_hash


def fixture_orders(frame):
    orders=copy.deepcopy(frame['rl'])
    for o in orders:
        o['task']={'fire_sensing':'explore','comm_relay':'relay','recharge':'charge'}.get(o['task'],o['task'])
    return orders


class JointControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);cls.low,cls.high=actors()
    def episode(self,index=0,mode='learned'):
        return train.Episode(19039990,mode,index,self.low,self.high)

    def test_completion_and_expiry_release_but_hold_persists(self):
        e=self.episode();pc=e.env.e.personnel_controller;p=e.env.e.rescuers[0]
        p.is_covered=True;pc.enqueue([dict(person_ids=[p.rescuer_id],task='move',target=[p.x,p.y])],0)
        pc.prepare(0);pc.before_move(0);self.assertEqual(pc.active[p.rescuer_id]['state'],'completed')
        self.assertNotIn(p.rescuer_id,pc.prepare(1));self.assertEqual(p.status,'idle')
        pc.enqueue([dict(person_ids=[p.rescuer_id],task='hold',valid_for_ticks=3)],1)
        pc.prepare(1);pc.before_move(1);self.assertIn(p.rescuer_id,pc.prepare(2))
        self.assertNotIn(p.rescuer_id,pc.prepare(4));e.env.close()

    def test_lost_link_cancels_and_private_feedback_stays_private(self):
        e=self.episode();pc=e.env.e.personnel_controller;p=e.env.e.rescuers[0]
        p.is_covered=True;pc.enqueue([dict(person_ids=[p.rescuer_id],task='move',target=[10,50])],0);pc.prepare(0)
        e.env.capture_telemetry();delivered=ex.delivered_missions(e.env)
        p.is_covered=False;pc.prepare(1)
        self.assertNotIn(p.rescuer_id,pc.active)
        pc.progress[p.rescuer_id]=dict(remaining=777,stalled=True)
        self.assertEqual(ex.delivered_missions(e.env),delivered)
        p.is_covered=True;e.env.capture_telemetry()
        self.assertNotEqual(ex.delivered_missions(e.env),delivered);e.env.close()

    def test_oscillation_is_reported_as_stall(self):
        e=self.episode();pc=e.env.e.personnel_controller;p=e.env.e.rescuers[0]
        p.is_covered=True;p.x=10.;p.y=50.
        pc.enqueue([dict(person_ids=[p.rescuer_id],task='move',target=[30,50])],0);pc.prepare(0)
        for t in range(22):
            p.x=10.+.2*(t%2);p.target_pos=(30,50);pc.after_move(t)
        self.assertTrue(pc.progress[p.rescuer_id]['stalled'])
        self.assertEqual(pc.active[p.rescuer_id]['state'],'blocked');e.env.close()

    def test_final_target_is_part_of_executed_route(self):
        e=self.episode();pc=e.env.e.personnel_controller
        c=pc.normalize([dict(person_ids=[1],task='move',target=[40,40],waypoints=[[20,30]])])[0]
        self.assertEqual(c['waypoints'],[[20.,30.],[40.,40.]])
        e.env.close()

    def test_waypoint_coordinates_and_success_age_change_features(self):
        e=self.episode();f=e.public();g=copy.deepcopy(f)
        self.assertEqual(len(models.gate_features(f)),models.GATE_DIM)
        g['acceptance_feedback'].update(adopted_age=0,adopted=1,last_result=1)
        self.assertFalse(np.array_equal(models.gate_features(f),models.gate_features(g)))
        plan=dict(uavs=f['rl'],people=[dict(person_ids=[1],task='move',target=[40,40],waypoints=[[20,30],[40,40]])])
        other=copy.deepcopy(plan);other['people'][0]['waypoints'][0]=[5,95]
        a=models.validator_features(f,f,plan,0);b=models.validator_features(f,f,other,0)
        self.assertEqual(len(a),models.VALIDATOR_DIM);self.assertFalse(np.array_equal(a,b));e.env.close()

    def test_exact_replay_delayed_observation_and_new_reward(self):
        torch.manual_seed(12);d=SimpleNamespace(gate=models.Gate(),validator=models.Validator(),updates=0)
        a=self.episode(mode='always_llm');b=cloudpickle.loads(cloudpickle.dumps(a))
        with tempfile.TemporaryDirectory() as tmp,patch.object(train,'ROOT',Path(tmp)):
            for _ in range(3):
                for e in [a,b]:e.advance(d)
                self.assertEqual(a.pending['public'],b.pending['public'])
                p=a.pending['public'];answer=dict(ticket=p['ticket'],context_sha256=p['context_sha256'],
                    plan=dict(uavs=fixture_orders(p['frame']),people=[],review='Synthetic regression fixture, not LLM experiment data.'))
                for e in [a,b]:
                    e.pending['sample'].update(delay=10,failure=False);e.respond(answer,d)
                self.assertEqual(a.fb.eval_steps,b.fb.eval_steps)
                self.assertEqual(a.last_adopted,p['frame']['t']+10)
                self.assertEqual(a.validator_rows[-1]['arrival_frame']['t'],p['frame']['t']+10)
            expected=-(a.fb.eval_steps[-1]['burned']-a.initial_burn)/100
            self.assertAlmostEqual(sum(r['fire'] for r in a.reward_steps),expected)
        a.env.close();b.env.close()

    def test_real_rollout_has_on_policy_updates_for_both_networks(self):
        # All plans here are explicitly synthetic unit-test fixtures. No result
        # or trajectory is copied into the assistant-planned training run.
        torch.manual_seed(42);d=SimpleNamespace(gate=models.Gate(),validator=models.Validator(),updates=0)
        e=self.episode(index=8)
        with tempfile.TemporaryDirectory() as tmp,patch.object(train,'ROOT',Path(tmp)):
            (Path(tmp)/'private').mkdir()
            while e.env.w.t<600:
                e.advance(d)
                if e.pending:
                    p=e.pending['public']
                    e.respond(dict(ticket=p['ticket'],context_sha256=p['context_sha256'],
                        plan=dict(uavs=fixture_orders(p['frame']),people=[],review='Synthetic unit-test policy only.')),d)
            e.finish()
        for model,seq in [(d.gate,e.rows),(d.validator,e.validator_rows)]:
            before=model.actor.weight.detach().clone()
            opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.0003)
            log=models.ppo_update(model,opt,[seq],epochs=2)
            self.assertLess(log['actual_policy_logprob_error'],1e-5)
            self.assertNotEqual(log['before_hash'],log['after_hash'])
            self.assertFalse(torch.equal(before,model.actor.weight))


if __name__=='__main__':unittest.main()
