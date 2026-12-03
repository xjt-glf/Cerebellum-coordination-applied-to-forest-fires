import copy
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from .model import Gate, parameter_hash
from .online_anchored import ppo_update_batch

class AnchoredPPOTests(unittest.TestCase):
    def test_actual_on_policy_update_does_not_modify_frozen_teacher(self):
        torch.set_num_threads(1); torch.manual_seed(34)
        model=Gate(5); teacher=copy.deepcopy(model); old=parameter_hash(model); reference=parameter_hash(teacher)
        episodes=[]
        for j in range(2):
            rows=[]
            for i in range(5):
                x=np.array([j/2,i/5,.2,.3,.4],dtype=np.float32); mask=[True,True]; a=(i+j)%2
                with torch.no_grad():
                    logits,v=model(torch.tensor(x)[None],torch.tensor([mask]))
                    lp=float(torch.distributions.Categorical(logits=logits).log_prob(torch.tensor([a])))
                rows.append(dict(features=x.tolist(),mask=mask,action=a,log_prob=lp,value=float(v[0]),
                    reward=.2 if a else -.1,duration=20,terminal=i==4,policy_hash=old))
            episodes.append(SimpleNamespace(done=True,rows=rows))
        opt=torch.optim.Adam(model.parameters(),lr=1e-4)
        result=ppo_update_batch(model,opt,episodes,teacher)
        self.assertNotEqual(result['after_hash'],old)
        self.assertEqual(parameter_hash(teacher),reference)
        self.assertTrue(all(np.isfinite(e['anchor_kl']) for e in result['epochs']))
        with self.assertRaises(AssertionError): ppo_update_batch(model,opt,episodes,teacher)
