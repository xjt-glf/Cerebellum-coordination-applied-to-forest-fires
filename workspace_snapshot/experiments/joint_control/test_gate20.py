import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from . import gate20, three_action as three, three_action_model as model
from ..mac_gate.runtime import actors


class ObservedEpisode(gate20.Episode):
    def execute(self,orders,n,people=None,phase='',hold=False):
        self.executions.append((self.env.w.t,phase,n,hold))
        return super().execute(orders,n,people,phase,hold)


class Gate20Contract(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=patch.object(three,'ROOT',Path(self.tmp.name))
        self.root.start()
        self.addCleanup(self.root.stop)
        self.e=ObservedEpisode(19800001,'contract',1,*actors())
        self.e.executions=[]
        self.addCleanup(self.e.env.close)
        self.driver=SimpleNamespace(gate=model.Gate(),updates=0)

    def advance(self,*actions):
        with patch.object(torch,'multinomial',side_effect=[torch.tensor([a]) for a in actions]) as chooser:
            self.e.advance(self.driver)
            self.assertEqual(chooser.call_count,len(actions))
        return self.e.pending['public']

    def respond(self,p,delay):
        self.e.pending['sample'].update(delay=delay,failure=False)
        self.e.respond(dict(ticket=p['ticket'],context_sha256=p['context_sha256'],
            plan=dict(uavs=[{'task':'charge'} for _ in range(4)],people=[],review='Protocol test plan')),self.driver)

    def test_local_twice_then_rl_until_mid_window_return(self):
        p=self.advance(0,0,2)
        self.assertEqual([r['duration'] for r in self.e.rows],[20,20])
        self.assertEqual([r['t'] for r in self.e.rows],[0,20])
        self.assertEqual(p['frame']['t'],40)
        self.assertEqual(self.e.requests,1)
        self.assertEqual(p['frame']['wait'],p['frame']['rl'])
        with patch.object(gate20,'local_candidate',wraps=gate20.local_candidate) as raw:
            self.respond(p,27)
            self.assertEqual(raw.call_count,1)  # second RL planning window, at t=60
        waits=[r for r in self.e.execution_log if r['phase']=='waiting']
        self.assertEqual([(r['t'],r['duration'],r['source']) for r in waits],[(40,20,'local_rl'),(60,7,'local_rl')])
        self.assertEqual(self.e.last_adopted,67)
        self.assertEqual(self.e.env.w.t,87)

    def test_hold_previous_local_plan_without_ever_receiving_llm(self):
        e=self.e
        self.assertFalse(e.can_hold())
        p=self.advance(0,1)
        self.assertTrue(e.can_hold());self.assertFalse(e.has_llm)
        previous=[o.to_dict() for o in e.env.w.orders]
        self.assertEqual(p['frame']['wait'],previous)
        with patch.object(gate20,'local_candidate',side_effect=AssertionError('RL entered hold')):
            self.respond(p,27)
            self.assertIn((20,'waiting',27,True),e.executions)
        waits=[r for r in e.execution_log if r['phase']=='waiting']
        self.assertEqual([(r['t'],r['duration'],r['orders']) for r in waits],[(20,27,previous)])
        self.assertEqual(e.last_adopted,47)
        self.assertEqual(e.env.w.t,67)

    def test_timeout_preserves_wait_controller(self):
        p=self.advance(2)
        self.respond(p,47)
        rec=self.e.request_log[-1]
        self.assertEqual((rec['status'],rec['wait'],rec['adopted']),('timeout',40,False))
        self.assertTrue(all(r['source']=='local_rl' for r in self.e.execution_log))
