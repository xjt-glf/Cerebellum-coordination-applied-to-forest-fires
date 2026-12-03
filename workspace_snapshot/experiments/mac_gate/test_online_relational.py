import copy
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from .model import Gate,parameter_hash
from .online_relational import calibrate_critic,ppo_update_batch

class OnlinePPOTests(unittest.TestCase):
    def test_critic_calibration_cannot_change_actor_and_uses_episode_holdout(self):
        torch.set_num_threads(1);torch.manual_seed(22)
        model=Gate(5);opt=torch.optim.Adam(model.parameters(),lr=1e-4)
        xs=torch.tensor([[0.,.1,.2,.3,.4],[.1,.2,.3,.4,.5]])
        with torch.no_grad():before=model(xs,torch.ones((2,2),dtype=torch.bool))[0].clone()
        sequences=[]
        for j in range(3):
            sequences.append([dict(features=xs[i%2].tolist(),reward=.1,terminal=i==3) for i in range(4)])
        report=calibrate_critic(model,opt,sequences)
        with torch.no_grad():after=model(xs,torch.ones((2,2),dtype=torch.bool))[0]
        self.assertTrue(torch.equal(before,after));self.assertEqual(report['validation_episodes'],1)
        if report['accepted']:self.assertLess(report['validation_mse_candidate'],report['validation_mse_before'])

    def test_real_update_and_off_policy_rejection(self):
        torch.set_num_threads(1);torch.manual_seed(13)
        model=Gate(5);h=parameter_hash(model);eps=[]
        for j in range(2):
            rows=[]
            for i in range(5):
                x=np.array([j/2,i/5,.2,.3,.4],dtype=np.float32);mask=[True,True];action=(i+j)%2
                with torch.no_grad():
                    logits,value=model(torch.tensor(x)[None],torch.tensor([mask]))
                    lp=float(torch.distributions.Categorical(logits=logits).log_prob(torch.tensor([action])))
                rows.append(dict(features=x.tolist(),mask=mask,action=action,log_prob=lp,value=float(value[0]),
                    reward=(.2 if action else -.1)+i*.01,duration=20+i,terminal=i==4,policy_hash=h))
            eps.append(SimpleNamespace(done=True,rows=rows))
        opt=torch.optim.Adam(model.parameters(),lr=1e-4)
        log=ppo_update_batch(model,opt,eps)
        self.assertEqual(log['episodes'],2);self.assertEqual(log['decisions'],10);self.assertEqual(log['optimizer_steps'],4)
        self.assertNotEqual(log['before_hash'],log['after_hash']);self.assertLess(log['initial_logprob_max_error'],1e-5)
        with self.assertRaises(AssertionError):ppo_update_batch(model,opt,eps)

if __name__=='__main__':unittest.main()
