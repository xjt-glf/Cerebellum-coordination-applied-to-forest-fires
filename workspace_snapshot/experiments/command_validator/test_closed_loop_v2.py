import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import closed_loop_v2 as v2, baseline_suite as suite, followup, runner
from ..mac_gate import run
from ..mac_gate.model import parameter_hash
from ..mac_gate.runtime import actors


class ClosedLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.low,cls.high=actors();gate,validator=suite.models()
        cls.driver=SimpleNamespace(model=gate,validator=validator,cost=.001,updates=8)

    def episode(self):
        return v2.Episode(19019997,'closed_loop_v2',567,self.low,self.high)

    def test_public_feedback_and_delay(self):
        e=self.episode();f=e.public(.001)
        self.assertEqual(v2.supervision(f,.1,None,{})[1],'initial_joint_deployment')
        f['t']=160;f['F']=[[50,50,10,None,None,None,None]];f['gate_history']=[None,None,0]
        self.assertTrue(v2.supervision(f,.1,None,{})[0])
        f['delay_prediction']['mean']=30
        self.assertFalse(v2.supervision(f,.1,None,{})[0])
        f['delay_prediction']['available']=False
        self.assertFalse(v2.supervision(f,.9,None,{})[0])
        e.env.close()

    def test_completed_transit_release_requires_fresh_link(self):
        e=self.episode();f=e.public(.001)
        for p in f['P']:
            p[3]=True;p[4]=0;p[5]='move';p[6]='completed'
        f['P'][0][5]='hold';f['P'][1][3]=False;f['P'][2][4]=30
        before=copy.deepcopy(f)
        orders,people,kept=v2.local_execution(f,True)
        self.assertEqual(people,[dict(person_ids=list(range(4,11)),task='auto')])
        self.assertEqual(f,before)
        e.env.close()

    def test_escort_and_charge_continuity(self):
        e=self.episode();f=e.public(.001)
        f['P'][0][4]=0;f['P'][0][5]='move';f['P'][0][6]='active';f['P'][0][8]=100
        f['U'][0][4]=[1,None,1];f['U'][0][6]=150
        f['U'][1][4]=[2,[10,10],None];f['U'][1][3]=300
        orders,_,kept=v2.local_execution(f,True)
        self.assertEqual(orders[0],dict(task='relay',rescuer_id=1))
        self.assertEqual(orders[1],dict(task='charge',target=[10,10]))
        self.assertEqual(kept,[0,1])
        f['U'][1][4]=[2,None,None]
        self.assertEqual(v2.local_execution(f,True)[0][1],dict(task='charge'))
        f['U'][0][6]=30;f['U'][1][3]=580
        self.assertEqual(v2.local_execution(f,True)[2],[])
        e.env.close()

    def test_arrival_delay_and_frozen_weights(self):
        e=self.episode()
        with tempfile.TemporaryDirectory() as tmp,patch.object(v2,'ROOT',Path(tmp)),patch.object(run,'ROOT',Path(tmp)),patch.object(followup,'ROOT',Path(tmp)),patch.object(runner,'ROOT',Path(tmp)):
            e.advance(self.driver);p=e.pending['public']
            self.assertEqual(p['frame']['t'],0)
            e.pending['sample'].update(delay=10,failure=False)
            answer=dict(ticket=p['ticket'],context_sha256=p['context_sha256'],plan=dict(uavs=p['frame']['rl'],people=[],review='Synthetic protocol test only.'))
            e.respond(answer,self.driver)
            self.assertEqual(e.env.w.t,30)
            self.assertEqual(e.validator_rows[0]['t'],10)
            self.assertEqual(len(e.fb.eval_steps),30)
            self.assertEqual(parameter_hash(self.driver.model),followup.EXPECTED_GATE)
            self.assertEqual(parameter_hash(self.driver.validator),followup.EXPECTED_VALIDATOR)
        e.env.close()


if __name__=='__main__':unittest.main()
