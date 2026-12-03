import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cloudpickle
import numpy as np
import torch

from . import audit, planning_loop as p, three_action as t, three_action_model as model, train
from ..mac_gate.runtime import actors


class Tests(unittest.TestCase):
    def test_route_trim_respects_unknown_and_fire(self):
        m=np.zeros((100,100),np.float32)
        route=[[81,70],[81,40],[76,26]]
        trimmed,removed=p.trim_route([75,63],route,m)
        self.assertEqual(trimmed,[[81,40],[76,26]]);self.assertEqual(removed,route[:1])
        self.assertEqual(route,[[81,70],[81,40],[76,26]])
        for blocked in [-1,1,2,3]:
            bad=m.copy();bad[78,51]=blocked
            same,removed=p.trim_route([75,63],route,bad)
            self.assertEqual(same,route);self.assertFalse(removed)

    def test_projection_has_reachable_completion_target(self):
        person=SimpleNamespace(rescuer_id=1,x=20.,y=20.,is_covered=True,map_info=np.zeros((100,100)),
            target_pos=None,status='idle',cluster_anchor=None,cached_path=None,cached_path_target=None)
        person.map_info[22,22]=1
        env=SimpleNamespace(rescuers=[person],grid_size=(100,100))
        pc=p.PersonnelController(env)
        pc.enqueue([dict(person_ids=[1],task='move',target=[22,22])],0)
        pc.prepare(1);cmd=pc.active[1]
        self.assertNotEqual(cmd['target'],[22,22]);self.assertEqual(cmd['target'],cmd['waypoints'][-1])
        self.assertEqual(person.map_info[tuple(map(round,cmd['target']))],0)

    def test_frozen_features_and_replay(self):
        torch.set_num_threads(1);low,high=actors();driver=SimpleNamespace(gate=model.Gate(),updates=0)
        with tempfile.TemporaryDirectory() as tmp,patch.object(t,'ROOT',Path(tmp)),patch.object(train,'ROOT',Path(tmp)):
            e=p.Episode(901889,'reference_test',1002,low,high)
            e.advance(driver);pub=e.pending['public'];f=pub['frame'];self.assertEqual(len(f['planning']['zones']),25)
            old=copy.deepcopy(f);old.pop('planning');np.testing.assert_array_equal(model.features(f),model.features(old))
            a=cloudpickle.loads(cloudpickle.dumps(e));b=cloudpickle.loads(cloudpickle.dumps(e))
            answer=dict(ticket=pub['ticket'],context_sha256=pub['context_sha256'],plan=dict(uavs=f['rl'],people=[],review='Synthetic replay fixture, not an experimental brain.'))
            a.respond(answer,driver);b.respond(answer,driver);audit.assert_equivalent(a,b)
            np.testing.assert_array_equal(a.survey_seen,b.survey_seen)
            for ep in [e,a,b]:ep.env.close()


if __name__=='__main__':unittest.main()
