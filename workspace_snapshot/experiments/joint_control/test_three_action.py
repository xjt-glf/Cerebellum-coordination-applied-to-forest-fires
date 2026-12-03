import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cloudpickle
import numpy as np
import torch

from . import audit, three_action as t, three_action_model as model, train
from ..mac_gate.runtime import actors,restore_rng


class Tests(unittest.TestCase):
    def test_cold_start_mask_preserves_request_mass(self):
        torch.manual_seed(5);net=model.Gate();x=torch.zeros(1,model.DIM)
        p=net(x,torch.tensor([[True,False,True]]))[0].softmax(-1)[0]
        np.testing.assert_allclose(p.detach().numpy(),[.2,0,.8],atol=1e-6)
        p=net(x,torch.tensor([[True,False,False]]))[0].softmax(-1)[0]
        np.testing.assert_allclose(p.detach().numpy(),[1,0,0],atol=1e-6)

    def test_branch_replay_and_rng_separation(self):
        torch.set_num_threads(1);low,high=actors();d=SimpleNamespace(gate=model.Gate(),updates=0)
        with tempfile.TemporaryDirectory() as tmp,patch.object(t,'ROOT',Path(tmp)),patch.object(train,'ROOT',Path(tmp)):
            e=t.Episode(900991,'reference_test',999,low,high);e.advance(d)
            a=cloudpickle.loads(cloudpickle.dumps(e));b=cloudpickle.loads(cloudpickle.dumps(e))
            pub=e.pending['public'];f=pub['frame'];x=model.features(f)
            self.assertEqual(x.shape,(model.DIM,))
            poisoned=copy.deepcopy(f);poisoned['private_sample']={'delay':1000000};poisoned['true_map']='forbidden'
            np.testing.assert_array_equal(x,model.features(poisoned))
            plan={'uavs':f['rl'],'people':[],'review':'Synthetic fixture for replay test only; not an experiment planner response.'}
            answer=dict(ticket=pub['ticket'],context_sha256=pub['context_sha256'],plan=plan)
            a.respond(answer,d);b.respond(answer,d)
            self.assertEqual(a.fb.eval_steps,b.fb.eval_steps);audit.assert_equivalent(a,b)
            self.assertEqual(a.adopted,1);self.assertEqual(a.rejected,0)
            a.has_llm=True;a.wait_action='QH';b.has_llm=True;b.wait_action='QR'
            for ep in [a,b]:
                restore_rng(ep.rng);ep.background(10,phase='waiting')
                self.assertTrue(ep.rng_checks>0)
            self.assertTrue(all(r['controller']=='QH' for r in a.execution_log[-2:]))
            self.assertTrue(all(r['controller']=='QR' for r in b.execution_log[-2:]))
            for ep in [a,b,e]:ep.env.close()


if __name__=='__main__':unittest.main()
