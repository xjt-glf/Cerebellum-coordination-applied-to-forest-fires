import copy
import hashlib
import json
import time
import unittest

import cloudpickle
import numpy as np
import torch

from .runtime import (ROOT,CausalEnv,Feedback,actors,seed_all,execute,local_candidate,rng_state,restore_rng)
from .latency import Latency,timing
from .model import Gate,advantages,features,features_relational,update
from .run import Episode


def digest(e):
    state=dict(grid=e.e.grid.tobytes(),people=[(p.x,p.y,p.target_pos,p.status,p.map_info.tobytes(),
        p.cached_path,p.cached_path_target) for p in e.e.rescuers],
        uavs=[(u.x,u.y,u.e,u.map_info.tobytes()) for u in e.e.uavs],
        telemetry=e.telemetry,commands=e.e.personnel_controller.__dict__.copy(),
        low=e.lowobs.tobytes(),orders=[o.to_dict() for o in e.w.orders],cov=e.covs,
        goals=e.rt.goals.current,charging=e.rt.charging.targets)
    state['commands'].pop('env')
    return hashlib.sha256(cloudpickle.dumps(state)).hexdigest()


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);cls.low,cls.high=actors()
    def make(self):
        seed_all(19003000);return CausalEnv(19003000,4,self.low)

    def test_boundaries_and_corners_are_reachable(self):
        e=self.make();p=e.e.rescuers[0];e.e.write_local_fire_to_rescuer_map=lambda r:None;p.map_info[:]=0
        for start,target in [((98.5,50),(99,50)),((.5,50),(0,50)),((50,98.5),(50,99)),
                             ((50,.5),(50,0)),((98.5,98.5),(99,99)),((.5,.5),(0,0)),
                             ((.5,98.5),(0,99)),((98.5,.5),(99,0))]:
            p.x,p.y=start;p.target_pos=target;p.status='commanded';p.cached_path=None;p.cached_path_target=None
            for _ in range(3):e.e.move_rescuers_one_step()
            self.assertLess(np.linalg.norm(np.asarray([p.x,p.y])-target),.5+1e-7)
        e.e.personnel_controller.normalize([dict(person_ids=[p.rescuer_id],task='move',target=[99,0])])

    def test_local_switch_preserves_person_command(self):
        e=self.make();p=e.e.rescuers[0]
        pc=e.e.personnel_controller;pc.enqueue([dict(person_ids=[p.rescuer_id],task='hold',valid_for_ticks=200)],0)
        rl=local_candidate(e,self.high);execute(e,rl,1,people=[])
        cmd=copy.deepcopy(pc.active[p.rescuer_id]);execute(e,local_candidate(e,self.high),20,people=[])
        self.assertEqual(pc.active[p.rescuer_id]['order_id'],cmd['order_id'])
        self.assertEqual(pc.active[p.rescuer_id]['expires'],cmd['expires'])

    def test_private_truth_and_future_do_not_change_public_gate(self):
        a=Episode(19003000,'train',0,self.low,self.high);b=cloudpickle.loads(cloudpickle.dumps(a))
        for e in [a,b]:e.env.e.rescuers[0].is_covered=False
        p=b.env.e.rescuers[0];p.x=p.y=83.;p.map_info[:]=1;b.env.e.grid['burning_state'][:]=1
        b.net.server[:]=1;b.net.network[1:]=1
        fa=a.public(.001);fb=b.public(.001)
        self.assertEqual(fa,fb);np.testing.assert_array_equal(features(fa),features(fb))
        np.testing.assert_array_equal(features_relational(fa),features_relational(fb))

    def test_relational_features_capture_candidate_responder(self):
        e=Episode(19003000,'train',0,self.low,self.high);a=e.public(.001);b=copy.deepcopy(a)
        a['rl'][0]={'task':'relay','rescuer_id':1}
        b['rl'][0]={'task':'relay','rescuer_id':2}
        # The old features lose this distinction; the new public relationship
        # encoding must preserve it without changing the existing prefix.
        np.testing.assert_array_equal(features(a),features(b))
        va,vb=features_relational(a),features_relational(b)
        np.testing.assert_array_equal(va[:len(features(a))],features(a))
        self.assertFalse(np.array_equal(va,vb))
        self.assertEqual(len(va),541)

    def test_delay_distribution_and_timing(self):
        e=Episode(19003000,'train',0,self.low,self.high);f=e.public(.001)
        near=copy.deepcopy(f);far=copy.deepcopy(f)
        for u in near['U']:u[1:3]=[0,50]
        for u in far['U']:u[1:3]=[100,50]
        self.assertGreater(e.net.public(far)['mean'],e.net.public(near)['mean']+7)
        self.assertTrue(timing(0,40)['accepted']);self.assertEqual(timing(0,41)['status'],'timeout')
        self.assertFalse(timing(590,10)['accepted']);self.assertEqual(timing(590,10)['formal_steps'],0)
        for d in [0,5,10,20]:self.assertEqual(timing(0,d)['wait'],d)
        self.assertEqual(timing(0,10,True)['status'],'failure')

    def test_gae_duration_and_real_parameter_update(self):
        rows=[dict(features=[0.,1.],mask=[True,True],action=i%2,log_prob=-np.log(2),value=.1,
                   reward=.01*i,terminal=i==7,duration=20 if i%2 else 35) for i in range(8)]
        adv,ret=advantages(rows);self.assertAlmostEqual(float(adv[-1]),-.03,places=6)
        self.assertAlmostEqual(float(adv[-2]),.06+.997**35*(-.03),places=6)
        model=Gate(2);opt=torch.optim.Adam(model.parameters(),lr=.0003)
        log=update(model,opt,rows);self.assertNotEqual(log['before_hash'],log['after_hash'])

    def test_complete_600_step_replay_and_personal_maps(self):
        a=self.make();b=cloudpickle.loads(cloudpickle.dumps(a));state=rng_state()
        for _ in range(30):
            restore_rng(state);oa=local_candidate(a,self.high);execute(a,oa,20,people=[]);after=rng_state()
            restore_rng(state);ob=local_candidate(b,self.high);execute(b,ob,20,people=[])
            self.assertEqual(oa,ob);self.assertEqual(digest(a),digest(b));state=after
        self.assertEqual(a.w.t,600)


if __name__=='__main__':unittest.main()
