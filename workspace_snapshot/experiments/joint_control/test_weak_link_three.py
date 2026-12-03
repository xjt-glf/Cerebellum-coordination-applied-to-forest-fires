"""Regression for the action contract. A local decision cannot reserve a future call."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from . import three_action as three, planning_loop as loop, three_action_model as model
from ..mac_gate.runtime import actors


class ActionContract(unittest.TestCase):
    def test_two_freely_chosen_local_actions_before_a_request(self):
        torch.set_num_threads(1)
        d=SimpleNamespace(gate=model.Gate(),updates=0)
        with tempfile.TemporaryDirectory() as tmp, patch.object(three,'ROOT',Path(tmp)):
            e=loop.Episode(19800001,'contract',1,*actors())
            try:
                choices=[torch.tensor([a]) for a in [0,0,2]]
                with patch.object(torch,'multinomial',side_effect=choices) as choose:
                    e.advance(d)
                self.assertEqual(choose.call_count,3)
                self.assertEqual([r['action'] for r in e.rows],[0,0])
                self.assertEqual([r['duration'] for r in e.rows],[5,5])
                self.assertEqual(e.requests,1)
                self.assertEqual(e.pending['public']['frame']['t'],10)
                self.assertEqual(e.wait_action,'QR')
                self.assertEqual(e.pending['row']['mask'],[True,False,True])
            finally:e.env.close()


if __name__=='__main__':unittest.main()
