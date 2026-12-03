import copy
import unittest
import numpy as np
from lowlevel.env_wrapper import TaskConditionedEnv

class PersonnelMapTests(unittest.TestCase):
 def setUp(self):
  self.w=TaskConditionedEnv(num_uavs=2,num_rescuers=2,n_fire_seeds=1,n_fire_seeds_range=None,spread_steps=0,replan_every=0,seed=812);self.w.reset();self.e=self.w.env
  self.a,self.b=self.e.rescuers
  self.a.x,self.a.y=20.,20.;self.b.x,self.b.y=30.,20.
  for u in self.e.uavs:u.x,u.y=90,90;u.map_info[:]=-1
  self.a.map_info[:]=-1;self.b.map_info[:]=-1
 def test_distance_strict_and_uav_coverage(self):
  self.a.map_info[2,2]=1;self.e.update_communication_coverage();self.assertEqual(self.b.map_info[2,2],-1)
  self.b.x=29.9;self.e.update_communication_coverage();self.assertEqual(self.b.map_info[2,2],1)
  self.b.x=40.;self.b.map_info[:]=-1;self.e.uavs[0].x,self.e.uavs[0].y=40.,20.;self.e.uavs[1].map_info[4,4]=1
  self.e.update_communication_coverage();self.assertEqual(self.b.map_info[4,4],1);self.assertEqual(self.a.map_info[4,4],-1)
 def test_hidden_true_fire_does_not_change_path_or_target(self):
  self.a.map_info[:]=0;self.a.map_info[25,25]=1
  c=self.e.active_fire_clusters(map_info=self.a.map_info)[0]
  t1=self.e._perimeter_target(self.a,c);p1=self.e.bfs_path_avoid_fire((20,20),(25,24),self.a.map_info)
  self.e.grid['burning_state'][21:25,20:25]=1
  t2=self.e._perimeter_target(self.a,c);p2=self.e.bfs_path_avoid_fire((20,20),(25,24),self.a.map_info)
  self.assertEqual(t1,t2);self.assertEqual(p1,p2)
 def test_no_known_fire_stays_idle_without_order(self):
  self.e.grid['burning_state'][:]=0
  self.e.uavs[0].x,self.e.uavs[0].y=int(self.a.x),int(self.a.y)
  start=(self.a.x,self.a.y)
  for _ in range(10):self.w.step([8,8])
  self.assertEqual((self.a.x,self.a.y),start)
 def test_brain_can_command_movement_without_known_fire(self):
  from webapp.personnel_control import PersonnelController
  self.e.grid['burning_state'][:]=0
  self.e.uavs[0].x,self.e.uavs[0].y=int(self.a.x),int(self.a.y)
  c=PersonnelController(self.e);self.e.personnel_controller=c
  c.enqueue([{'person_ids':[self.a.rescuer_id],'task':'move','target':[25,25]}],0)
  start=(self.a.x,self.a.y)
  for _ in range(10):self.w.step([8,8])
  self.assertNotEqual((self.a.x,self.a.y),start)
if __name__=='__main__':unittest.main()
