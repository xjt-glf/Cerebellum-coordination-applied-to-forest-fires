import copy,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from ..mac_gate import run
from ..mac_gate.runtime import actors
from ..mac_gate.model import Gate
from ..mac_gate.test_mac_gate import digest
from . import runner as base,followup as f
from .model import Validator

class FollowupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);cls.low,cls.high=actors();cls.gate=Gate(541)
        cls.gate.load_state_dict(torch.load(base.GATE,map_location='cpu',weights_only=False)['model'])
    def test_split_execution_matches_frozen_existing_arms(self):
        for mode in ['accept_all','validator']:
            v=Validator();v.load_state_dict(torch.load(f.CHECKPOINT,map_location='cpu',weights_only=False)['model'])
            d=SimpleNamespace(model=self.gate,validator=v,cost=.001,updates=8)
            a=base.Episode(19019997,mode,0,self.low,self.high);b=f.Episode(19019997,mode,0,self.low,self.high)
            with tempfile.TemporaryDirectory() as t,patch.object(run,'ROOT',Path(t)),patch.object(base,'ROOT',Path(t)),patch.object(f,'ROOT',Path(t)):
                a.advance(d);b.advance(d);self.assertEqual(a.pending['public'],b.pending['public'])
                p=a.pending['public'];answer=dict(ticket=p['ticket'],context_sha256=p['context_sha256'],plan=dict(uavs=p['frame']['rl'],people=[],review='Protocol equivalence check.'))
                a.respond(answer,d);b.respond(answer,d)
                self.assertEqual(digest(a.env),digest(b.env));self.assertEqual(a.fb.eval_steps,b.fb.eval_steps)
                self.assertEqual(a.validator_rows[0]['features'],b.validator_rows[0]['features'])
    def test_assistant_pause_and_both_actions_match_existing_execution(self):
        for action in [0,1]:
            v=Validator()
            with torch.no_grad():v.actor.weight.zero_();v.actor.bias.copy_(torch.tensor([10.,-10.]) if action==0 else torch.tensor([-10.,10.]))
            d=SimpleNamespace(model=self.gate,validator=v,cost=.001,updates=8)
            a=base.Episode(19019997,'validator',0,self.low,self.high);b=f.Episode(19019997,'assistant',0,self.low,self.high)
            with tempfile.TemporaryDirectory() as t,patch.object(run,'ROOT',Path(t)),patch.object(base,'ROOT',Path(t)),patch.object(f,'ROOT',Path(t)):
                a.advance(d);b.advance(d);p=a.pending['public']
                for e in [a,b]:e.pending['sample'].update(delay=10,failure=False)
                answer=dict(ticket=p['ticket'],context_sha256=p['context_sha256'],plan=dict(uavs=p['frame']['rl'],people=[],review='Assistant protocol check.'))
                a.respond(answer,d);b.respond(answer,d)
                self.assertEqual(b.env.w.t,p['frame']['t']+10)
                vp=b.verify_pending;self.assertNotIn('prob_accept',vp);self.assertNotIn('private_sample',vp)
                bad=dict(ticket=vp['ticket'],context_sha256='wrong',decision='accept',reason='test')
                with self.assertRaises(AssertionError):b.verify(bad,d)
                b.verify(dict(ticket=vp['ticket'],context_sha256=vp['context_sha256'],decision='accept' if action else 'reject',reason='Explicit test action.'),d)
                self.assertEqual(digest(a.env),digest(b.env));self.assertEqual(a.fb.eval_steps,b.fb.eval_steps)
                self.assertIsNone(b.verify_pending)
    def test_visible_frontier_hides_future(self):
        events=[dict(t=30,public='future'),dict(t=20,public='now'),dict(t=20,public='same_time')]
        self.assertEqual([e['public'] for e in f.visible_events(events)],['now','same_time'])

if __name__=='__main__':unittest.main()
