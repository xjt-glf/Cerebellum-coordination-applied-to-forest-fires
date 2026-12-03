import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import ablation, revision, train
from ..mac_gate.runtime import actors


class VerifierAblationTests(unittest.TestCase):
    def test_selection_and_exact_tie(self):
        self.assertEqual(ablation.selection(torch.tensor([.2,.8]),'verifier_argmax'),1)
        self.assertEqual(ablation.selection(torch.tensor([.8,.2]),'verifier_argmax'),0)
        self.assertEqual(ablation.selection(torch.tensor([.5,.5]),'verifier_argmax'),0)
        self.assertEqual(ablation.selection(torch.tensor([.8,.2]),'accept_all'),1)

    def test_only_verifier_choice_changes_first_source_response(self):
        torch.set_num_threads(1)
        ck=torch.load(revision.ROOT/'frozen.pt',map_location='cpu',weights_only=False)
        nets={}
        for kind in ('gate','validator'):
            net=revision.Decoupled(kind);net.load_state_dict(ck[kind]);net.eval();nets[kind]=net
        d=SimpleNamespace(**nets,updates=ck['updates'])
        answers={a['context_sha256']:a for a in map(json.loads,(revision.ROOT/'responses.jsonl').read_text().splitlines())}
        low,high=actors();episodes=[]
        with tempfile.TemporaryDirectory() as tmp,patch.object(train,'ROOT',Path(tmp)):
            for variant in ('source','verifier_argmax','accept_all'):
                e=(train.Episode(ablation.SEED,'learned',ablation.INDEX,low,high) if variant=='source'
                   else ablation.Episode(ablation.SEED,variant,ablation.INDEX,low,high))
                e.advance(d);pub=e.pending['public']
                self.assertEqual(pub['frame']['t'],10)
                source=answers[pub['context_sha256']]
                e.respond(dict(ticket=pub['ticket'],context_sha256=pub['context_sha256'],plan=source['plan']),d)
                episodes.append(e)
        self.assertEqual([e.validator_rows[0]['action'] for e in episodes],[0,1,1])
        self.assertEqual(len({e.validator_rows[0]['prob_accept'] for e in episodes}),1)
        self.assertTrue(all(torch.equal(episodes[0].sample_rng.get_state(),e.sample_rng.get_state()) for e in episodes))
        self.assertTrue(all(torch.equal(episodes[0].validator_rng.get_state(),e.validator_rng.get_state()) for e in episodes))
        self.assertEqual(episodes[1].fb.eval_steps,episodes[2].fb.eval_steps)
        self.assertEqual(episodes[1].peek(),episodes[2].peek())
        for e in episodes:e.env.close()


if __name__=='__main__':unittest.main()
