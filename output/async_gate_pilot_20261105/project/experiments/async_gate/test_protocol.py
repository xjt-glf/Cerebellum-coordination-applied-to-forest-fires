import copy
import json
import tempfile
import unittest
from pathlib import Path
import cloudpickle
import numpy as np
import torch
from .core import *
from .runner import Run

class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);cls.low=frozen_actor();cls.high=load('research_outputs/allocator_actor_obs_v3.pt')
    def make(self,seed=19002000):
        seed_all(seed);return CausalEnv(seed,4,self.low)
    def test_depleted_aircraft_cannot_sense_or_exchange_maps_or_cover(self):
        e=self.make();p=e.e.rescuers[0];p.x=p.y=75.;p.map_info[60,60]=1
        for u in e.e.uavs:u.x=u.y=75;u.e=0;u.map_info[:]=-1
        before=e.e.uavs[0].map_info.copy()
        e.e.write_local_fire_to_uav_map(e.e.uavs[0]);e.e.fuse_team_maps_partial();e.e.update_communication_coverage()
        self.assertFalse(p.is_covered);np.testing.assert_array_equal(before,e.e.uavs[0].map_info)
        e.e.uavs[0].e=600;e.e.update_communication_coverage()
        self.assertTrue(p.is_covered);self.assertEqual(e.e.uavs[0].map_info[60,60],1)
        self.assertEqual(e.e.uavs[1].map_info[60,60],-1)
    def test_hidden_changes_do_not_change_highlevel_inputs(self):
        a=self.make();b=copy.deepcopy(a)
        for e in [a,b]:e.e.rescuers[0].is_covered=False
        r=b.e.rescuers[0];r.x=r.y=83.;r.target_pos=(90,90);r.status='moving';r.map_info[:]=1
        b.e.grid['burning_state'][:]=1
        ra=local_candidate(a,self.high);rb=local_candidate(b,self.high)
        self.assertEqual(ra,rb)
        self.assertEqual(Feedback().frame(a,ra,ra),Feedback().frame(b,rb,rb))
    def test_complete_snapshot_restores_and_replays_each_step(self):
        a=self.make();rl=local_candidate(a,self.high);execute(a,rl,10,auto_orders(a),'warmup')
        state=rng_state();b=cloudpickle.loads(cloudpickle.dumps(a))
        for _ in range(20):
            restore_rng(state);execute(a,rl,1,phase='replay');after_a=rng_state()
            restore_rng(state);execute(b,rl,1,phase='replay');after_b=rng_state()
            # Structured-array equality treats identical legacy NaNs as unequal;
            # exact byte comparison also verifies NaN payloads and every field.
            self.assertEqual(a.e.grid.tobytes(),b.e.grid.tobytes())
            np.testing.assert_array_equal(a.lowobs,b.lowobs)
            self.assertEqual(a.telemetry,b.telemetry)
            for x,y in zip(a.e.rescuers,b.e.rescuers):
                self.assertEqual((x.x,x.y,x.target_pos),(y.x,y.y,y.target_pos))
                np.testing.assert_array_equal(x.map_info,y.map_info)
            self.assertEqual(a.covs,b.covs)
            self.assertEqual(after_a[0],after_b[0]);np.testing.assert_array_equal(after_a[1][1],after_b[1][1])
            state=after_a
    def test_timing_timeout_rejection_and_truncation(self):
        self.assertEqual(cycle_times(30,'L')['end'],50)
        for choice in ['QH','QR']:
            q=cycle_times(30,choice);self.assertEqual((q['returned'],q['start'],q['end']),(40,40,60))
        self.assertEqual(cycle_times(30,'QR',accepted=False)['source'],'RL')
        q=cycle_times(30,'QR',delay=25);self.assertEqual((q['wait'],q['end']),(25,75))
        q=cycle_times(30,'QR',delay=50);self.assertTrue(q['late_discard']);self.assertEqual(q['end'],90)
        self.assertEqual(cycle_times(595,'QR')['end'],600)
    def test_actual_cycles_frozen_observation_and_legality_fallback(self):
        for seed in [19002000,19002001]:
            with tempfile.TemporaryDirectory() as d:
                root=Path(d);(root/'private').mkdir()
                r=Run(root,seed,'B','test',self.low,self.high);r.advance()
                original=copy.deepcopy(r.pending['public'])
                plan=dict(uavs=r.pending['rl'],people=[],review='test only')
                r.respond(dict(plan=plan))
                self.assertEqual(r.env.w.t,30);self.assertTrue(r.cycles[-1]['accepted'])
                saved=json.loads((root/'public_prompts.jsonl').read_text().splitlines()[0]);saved.pop('sha256')
                self.assertEqual(original,saved)
                r.advance();r.respond(dict(plan=dict(uavs=[],review='invalid test')))
                self.assertEqual(r.env.w.t,60);self.assertFalse(r.cycles[-1]['accepted'])
                self.assertEqual(r.cycles[-1]['formal_start'],40);r.env.close()
    def test_old_plan_continuation_does_not_reissue_people(self):
        e=self.make();rl=local_candidate(e,self.high)
        w,ids=old_wait_plan(e,rl,False);self.assertEqual(w,rl);self.assertEqual(ids,[0,1,2,3])
        e.e.personnel_controller.enqueue([dict(person_ids=[1],task='hold')],0)
        execute(e,rl,2,phase='formal');serial=e.e.personnel_controller.serial
        execute(e,[o.to_dict() for o in e.w.orders],10,phase='waiting',hold=True)
        self.assertEqual(e.e.personnel_controller.serial,serial)
    def test_fixed_comparators_and_unconstrained_gate(self):
        for seed in SEEDS:
            for arm in ['C','D']:
                seq=schedule(arm,seed);self.assertEqual(seq.count('Q'),12)
                self.assertEqual(sum(30 if x=='Q' else 20 for x in seq),600)
        self.assertIsNone(schedule('E',SEEDS[0]))

if __name__=='__main__':unittest.main()
