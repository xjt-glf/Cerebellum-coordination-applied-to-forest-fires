import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from ..mac_gate import run
from ..mac_gate.runtime import actors
from ..mac_gate.test_mac_gate import digest
from . import baseline_suite as suite, followup as f, runner as base


class SuiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.low, cls.high = actors()
        gate, validator = suite.models()
        cls.driver = SimpleNamespace(model=gate,validator=validator,cost=.001,updates=8)

    def test_old_plan_baseline_matches_existing_protocol(self):
        a = run.Episode(19019997,'A',19,self.low,self.high)
        b = suite.BaselineEpisode(19019997,'llm_old',19,self.low,self.high)
        with tempfile.TemporaryDirectory() as tmp, patch.object(run,'ROOT',Path(tmp)):
            for turn in range(3):
                a.advance(self.driver); b.advance(self.driver)
                self.assertEqual(a.pending['public'],b.pending['public'])
                p = a.pending['public']
                if turn == 0:
                    self.assertEqual(p['frame']['wait'],p['frame']['rl'])
                answer = dict(ticket=p['ticket'],context_sha256=p['context_sha256'],
                    plan=dict(uavs=p['frame']['rl'],people=[],review='Test fixture, not experimental LLM data.'))
                for e in [a,b]:
                    e.pending['sample'].update(delay=10,failure=False)
                    e.respond(answer,self.driver)
                self.assertEqual(digest(a.env),digest(b.env))
                self.assertEqual(a.fb.eval_steps,b.fb.eval_steps)
        a.env.close(); b.env.close()

    def test_arms_use_frozen_implementations(self):
        for mode,kind in [('rl','R'),('h3','H'),('llm_old','A')]:
            e = suite.episode(19019997,mode,0,self.low,self.high)
            self.assertEqual(e.kind,kind)
            self.assertIs(type(e).advance,run.Episode.advance)
            e.env.close()
        e = suite.episode(19019997,'gate_validator',0,self.low,self.high)
        self.assertIs(type(e),f.Episode)
        e.env.close()

    def test_seed_and_metric_contract(self):
        self.assertEqual(len(suite.SEEDS),10)
        self.assertEqual(len(set(suite.SEEDS)),10)
        self.assertEqual(len(suite.MODES),4)
        self.assertIs(suite.BaselineEpisode.hook,base.Episode.hook)


if __name__ == '__main__':
    unittest.main()
