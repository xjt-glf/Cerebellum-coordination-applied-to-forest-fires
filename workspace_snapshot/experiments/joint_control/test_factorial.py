import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import factorial, revision, train
from ..mac_gate.runtime import actors


class FactorialTests(unittest.TestCase):
    def test_qh_applies_only_during_pending_wait(self):
        for variant in factorial.VARIANTS:
            e=object.__new__(factorial.Episode);e.variant=variant;e.env=object();e.has_llm=True
            for phase in ['waiting','local','rejected_or_failed']:
                with patch.object(train.ex,'background_orders',return_value=([],[])) as fn:
                    e.orders({},phase)
                    self.assertEqual(fn.call_args.kwargs['always_old'],phase=='waiting' and variant.endswith('QH'))

    def test_initial_common_frames_and_first_response_replay(self):
        torch.set_num_threads(1)
        ck=torch.load(revision.ROOT/'frozen.pt',map_location='cpu',weights_only=False);nets={}
        for kind in ('gate','validator'):
            net=revision.Decoupled(kind);net.load_state_dict(ck[kind]);net.eval();nets[kind]=net
        d=SimpleNamespace(**nets,updates=ck['updates']);low,high=actors();episodes=[]
        answers={a['context_sha256']:a for a in map(json.loads,(revision.ROOT/'responses.jsonl').read_text().splitlines())}
        with tempfile.TemporaryDirectory() as tmp,patch.object(train,'ROOT',Path(tmp)):
            for v in factorial.VARIANTS:
                e=factorial.Episode(19030000,v,3020+v.startswith('always'),low,high)
                e.advance(d);pub=e.pending['public'];source=answers[pub['context_sha256']]
                e.respond(dict(ticket=pub['ticket'],context_sha256=pub['context_sha256'],plan=source['plan']),d)
                self.assertEqual(e.rejected,0);self.assertEqual(e.adopted,1)
                self.assertTrue(all(r['controller']=='QR' for r in e.execution_log if r['phase']!='waiting'))
                episodes.append(e)
        for i,j in [(0,1),(2,3)]:
            self.assertEqual(episodes[i].fb.eval_steps,episodes[j].fb.eval_steps)
            self.assertTrue(torch.equal(episodes[i].sample_rng.get_state(),episodes[j].sample_rng.get_state()))
            self.assertEqual(episodes[i].request_log[0]['private_sample'],episodes[j].request_log[0]['private_sample'])
        for e in episodes:e.env.close()


if __name__=='__main__':unittest.main()
