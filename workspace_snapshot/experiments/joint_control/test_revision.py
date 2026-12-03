import unittest
import numpy as np
import torch
from .revision import Decoupled,fit_value,full_returns,TEST,TRAIN
from ..mac_gate.model import parameter_hash

class CreditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def test_complete_returns_do_not_discount_long_wait(self):
        rows=[dict(reward=-.1,duration=5),dict(reward=-.3,duration=100),dict(reward=.02,duration=20)]
        np.testing.assert_allclose(full_returns(rows),[-.38,-.28,.02],atol=1e-6)
    def test_critic_optimization_cannot_move_actor(self):
        torch.manual_seed(1);m=Decoupled('gate');before=parameter_hash(m.policy)
        x=np.random.default_rng(2).normal(size=(16,1021)).astype(np.float32)
        y=np.linspace(-1,0,16,dtype=np.float32)
        with torch.no_grad():lp=m(torch.tensor(x))[0].clone();v=m(torch.tensor(x))[1].clone()
        fit_value(m.value,[dict(x=x,y=y)],epochs=5)
        with torch.no_grad():after,newv=m(torch.tensor(x))
        self.assertEqual(before,parameter_hash(m.policy));self.assertTrue(torch.equal(lp,after));self.assertFalse(torch.equal(v,newv))
    def test_fixed_failures_not_training_seeds(self):
        self.assertEqual(TEST,[19030001,19030008,19030000]);self.assertFalse(set(TEST)&set(TRAIN))

if __name__=='__main__':unittest.main()
