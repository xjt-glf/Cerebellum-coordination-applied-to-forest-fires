import copy, json, unittest, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from . import followup as f
from .value_model import encode,batch,ActionValue

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=json.loads((f.ROOT/'public_verifications.jsonl').read_text().splitlines()[0])
    def encoded(self,p):return encode(p['request_frame'],p['arrival_frame'],p['plan'],p['elapsed'])
    def test_task_alias_preserved_and_waypoint_positions_distinguishable(self):
        a=copy.deepcopy(self.p);b=copy.deepcopy(a)
        a['plan']['uavs'][0]={'task':'explore','target':[50,50]}
        b['plan']['uavs'][0]={'task':'patrol','target':[50,50]}
        for x,y in zip(self.encoded(a),self.encoded(b)):np.testing.assert_array_equal(x,y)
        a['plan']['people']=[dict(person_ids=[1],task='move',target=[50,50],waypoints=[[10,20]])]
        b=copy.deepcopy(a);b['plan']['people'][0]['waypoints']=[[20,10]]
        self.assertFalse(np.array_equal(self.encoded(a)[2],self.encoded(b)[2]))
    def test_identical_actions_have_identical_value(self):
        p=copy.deepcopy(self.p);p['plan']=dict(uavs=p['arrival_frame']['rl'],people=[])
        x=self.encoded(p);model=ActionValue([a.shape for a in x])
        with torch.no_grad():q=model(*batch([x]))
        np.testing.assert_allclose(q.numpy(),0,atol=1e-7)
    def test_truth_and_archived_return_are_not_inputs(self):
        p=copy.deepcopy(self.p);q=copy.deepcopy(p)
        q.update(true_fire='forbidden',paired_returns=[100,-100]);q['arrival_frame']['private_truth']=[99]*100
        for a,b in zip(self.encoded(p),self.encoded(q)):np.testing.assert_array_equal(a,b)

    def test_compact_features_preserve_task_alias_and_ignore_private_fields(self):
        from .compact_value import features
        p=copy.deepcopy(self.p);q=copy.deepcopy(p)
        p['plan']['uavs'][0]={'task':'explore','target':[50,50]}
        q['plan']['uavs'][0]={'task':'patrol','target':[50,50]}
        q['arrival_frame']['private_truth']=[99]*100
        a=lambda z:features(z['request_frame'],z['arrival_frame'],z['plan'],z['elapsed'])
        np.testing.assert_array_equal(a(p),a(q))

    def test_value_policy_both_actions_match_original_runtime(self):
        from . import evaluate_value as ev,runner as base
        from .model import Validator
        from ..mac_gate import run
        from ..mac_gate.model import Gate
        from ..mac_gate.runtime import actors
        from ..mac_gate.test_mac_gate import digest
        torch.set_num_threads(1);low,high=actors();gate=Gate(541)
        gate.load_state_dict(torch.load(base.GATE,map_location='cpu',weights_only=False)['model'])
        for action in [0,1]:
            v=Validator()
            with torch.no_grad():v.actor.weight.zero_();v.actor.bias.copy_(torch.tensor([10.,-10.]) if action==0 else torch.tensor([-10.,10.]))
            policy=SimpleNamespace(decide=lambda *args:(action,{'test_only':True}))
            d=SimpleNamespace(model=gate,validator=v,cost=.001,updates=8,value_policy=policy,value_hash='test-only')
            a=f.Episode(19019997,'validator',0,low,high);b=ev.Episode(19019997,'value',0,low,high)
            with tempfile.TemporaryDirectory() as tmp,patch.object(run,'ROOT',Path(tmp)),patch.object(f,'ROOT',Path(tmp)):
                a.advance(d);b.advance(d);p=a.pending['public'];self.assertEqual(p,b.pending['public'])
                response=dict(ticket=p['ticket'],context_sha256=p['context_sha256'],plan=dict(uavs=p['frame']['rl'],people=[],review='Integration check.'))
                a.respond(response,d);b.respond(response,d)
                self.assertEqual(digest(a.env),digest(b.env));self.assertEqual(a.fb.eval_steps,b.fb.eval_steps)
                self.assertEqual(b.mode,'value');self.assertEqual(b.validator_rows[-1]['action'],action)
                self.assertEqual(b.validator_rows[-1]['policy_hash'],'test-only')

if __name__=='__main__':unittest.main()
