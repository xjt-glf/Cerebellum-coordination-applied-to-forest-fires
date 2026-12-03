import copy,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import cloudpickle
import numpy as np
import torch
from ..mac_gate import run
from ..mac_gate.model import Gate,parameter_hash
from ..mac_gate.runtime import actors,rng_state,restore_rng
from ..mac_gate.test_mac_gate import digest
from . import runner
from .model import Validator,encode,update

class ValidatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);cls.low,cls.high=actors()
        c=torch.load(runner.GATE,map_location='cpu',weights_only=False)
        cls.gate=Gate(541);cls.gate.load_state_dict(c['model'])
    def episode(self):return runner.Episode(19019998,'train',0,self.low,self.high)
    def test_public_peek_is_observational_and_encoding_causal(self):
        e=self.episode();before=digest(e.env);f=e.peek(.001)
        self.assertEqual(before,digest(e.env));self.assertEqual(e.fb.last_t,0)
        plan=dict(uavs=f['rl'],people=[]);x=encode(f,f,plan,0)
        changed=copy.deepcopy(f);changed['private_future_delay']=99;changed['true_fire']='not observable'
        np.testing.assert_array_equal(x,encode(f,changed,plan,0))
        arrival=copy.deepcopy(f);arrival['t']=10
        self.assertFalse(np.array_equal(x,encode(f,arrival,plan,10)))
        with self.assertRaises(AssertionError):encode(f,arrival,plan,9)
        self.assertEqual(x.shape,(1933,))
    def test_accept_all_preserves_original_execution(self):
        a=run.Episode(19019997,'ppo_eval',0,self.low,self.high)
        b=runner.Episode(19019997,'accept_all',0,self.low,self.high)
        driver=SimpleNamespace(model=self.gate,validator=Validator(),cost=.001,updates=0)
        with tempfile.TemporaryDirectory() as tmp,patch.object(run,'ROOT',Path(tmp)),patch.object(runner,'ROOT',Path(tmp)):
            a.advance(driver);b.advance(driver)
            self.assertIsNotNone(a.pending);self.assertEqual(a.pending['public'],b.pending['public'])
            for e in [a,b]:e.pending['sample']['delay']=10;e.pending['sample']['failure']=False
            p=a.pending['public'];response=dict(ticket=p['ticket'],context_sha256=p['context_sha256'],plan=dict(uavs=p['frame']['rl'],people=[],review='Protocol-equivalence test with the public RL proposal.'))
            a.respond(response,driver);b.respond(response,driver)
            self.assertEqual(digest(a.env),digest(b.env));self.assertEqual(a.fb.eval_steps,b.fb.eval_steps)
            self.assertEqual(b.request_log[-1]['validator_action'],1)
    def test_paired_branches_repeat_without_mutating_live_state(self):
        e=self.episode();f=e.peek(.001);plan=dict(uavs=f['rl'],people=[])
        before=digest(e.env);r1,s1=e.paired(plan);r2,s2=e.paired(plan)
        self.assertEqual(before,digest(e.env));self.assertEqual(r1,r2);self.assertEqual(s1,s2)
        self.assertEqual(s1[0]['end'],s1[1]['end']);self.assertEqual(s1[0]['end'],80)
    def test_ppo_updates_parameters_and_rejects_stale_rollouts(self):
        torch.manual_seed(1);m=Validator();opt=torch.optim.Adam(m.parameters(),lr=.0003);h=parameter_hash(m)
        rows=[]
        for i in range(4):
            x=np.random.default_rng(i).normal(0,.1,1933).astype(np.float32)
            with torch.no_grad():
                logits,v,q=m(torch.tensor(x)[None]);lp=float(torch.distributions.Categorical(logits=logits).log_prob(torch.tensor([i%2])))
            rows.append(dict(features=x.tolist(),action=i%2,log_prob=lp,value=float(v[0]),policy_hash=h,
                reward=-.01*i,terminal=i==3,duration=40,paired_returns=[-.1,-.02] if i%2 else [-.02,-.1]))
        ep=SimpleNamespace(validator_rows=rows);result=update(m,opt,[ep])
        self.assertNotEqual(h,parameter_hash(m));self.assertLess(result['initial_logprob_error'],1e-5)
        with self.assertRaises(AssertionError):update(m,opt,[ep])

if __name__=='__main__':unittest.main()
