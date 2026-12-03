import copy
import random
import unittest
import numpy as np
import torch
from experiments.complementarity.closed_loop import PublicFeedback, dump, validate
from experiments.local_allocator.environment import DistributedAllocatorEnv, frozen_actor
from webapp.personnel_control import PersonnelController

class ClosedLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.actor=frozen_actor()

    def make_env(self):
        random.seed(123);np.random.seed(123);torch.manual_seed(123)
        env=DistributedAllocatorEnv(123,4,self.actor)
        env.e.personnel_controller=PersonnelController(env.e)
        return env

    def test_public_frame_ignores_hidden_fire_and_disconnected_private_maps(self):
        env=self.make_env()
        original=PublicFeedback().observe(env,10)
        env.e.grid['burning_state'][...]=1
        for person in env.e.rescuers:
            self.assertFalse(person.is_covered)
            person.map_info[...]=1
        altered=PublicFeedback().observe(env,10)
        self.assertEqual(dump(original),dump(altered))
        self.assertEqual(len(original['R']),25)
        self.assertEqual(len(original['P']),10)

    def test_delay_does_not_mutate_frozen_frame(self):
        env=self.make_env();observer=PublicFeedback()
        frozen=observer.observe(env,10);saved=dump(frozen)
        env.step([0]*4,dict(duration=10,hold_existing=True))
        self.assertEqual(env.w.t,10)
        self.assertEqual(dump(frozen),saved)
        self.assertNotEqual(dump(observer.observe(env,10)),saved)

    def test_invalid_batch_is_rejected_before_execution(self):
        env=self.make_env();d=dict(uavs=[dict(task='explore',target=[30,30])]*4,people=[],review='Observe and explore')
        validate(d,env)
        bad=copy.deepcopy(d);bad['uavs'][0]['target']=[float('nan'),3]
        with self.assertRaises(ValueError):validate(bad,env)
        self.assertEqual(env.w.t,0)

if __name__=='__main__':unittest.main()
