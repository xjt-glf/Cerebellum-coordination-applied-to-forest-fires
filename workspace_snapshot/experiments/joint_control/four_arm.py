"""Five prespecified new scenes, four frozen controllers, no optimizer."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import cloudpickle
import numpy as np
import torch

from . import three_action as three, three_action_model as model, train
from ..mac_gate import run
from ..mac_gate.model import parameter_hash
from ..mac_gate.runtime import actors, restore_rng, rng_state, RUNTIME

SOURCE = three.ROOT
ROOT = train.REPO/'output/three_action_four_arm_20261117'
SEEDS = [19200006,19200007,19200008,19200009,19200010]
MODES = ['rl_eval','h3_eval','reference_eval','policy_eval']


def configure():
    three.ROOT=ROOT; train.ROOT=ROOT


class Episode(three.Episode):
    def __init__(self,seed,mode,index,low,high):
        super().__init__(seed,mode,index,low,high)
        if mode=='h3_eval':self.kind='H'

    def advance(self,driver):
        if self.mode not in ['rl_eval','h3_eval']:
            return super().advance(driver)
        restore_rng(self.rng)
        while self.env.w.t<600:
            f=self.public()
            row=dict(t=self.env.w.t,features=model.features(f).tolist(),mask=[True,False,False],
                action=0,log_prob=0.,value=0.,probabilities=[1.,0.,0.],
                policy_hash='fixed_h3' if self.mode=='h3_eval' else 'frozen_allocator_rl',policy_version=4)
            self.background(min(train.LOCAL_WINDOW,600-self.env.w.t),f)
            self.finish_cycle(row,0.)
        self.rng=rng_state()


class Driver:
    events=three.Driver.events
    respond=three.Driver.respond

    def __init__(self):
        self.low,self.high=actors()
        checkpoint=torch.load(SOURCE/'frozen.pt',map_location='cpu',weights_only=False)
        self.gate=model.Gate();self.gate.load_state_dict(checkpoint['model'])
        self.updates=4;self.scene=0;self.phase='evaluation'
        self.finished=[];self.metrics=[];self.cache={}
        self.frozen_hash=parameter_hash(self.gate)
        run.atomic(ROOT/'preregister.json',dict(seeds=SEEDS,modes=MODES,horizon=600,
            source_checkpoint=str((SOURCE/'frozen.pt').relative_to(train.REPO)),
            checkpoint_sha256=hashlib.sha256((SOURCE/'frozen.pt').read_bytes()).hexdigest(),
            policy_hash=checkpoint['policy_hash'],model_hash=checkpoint['model_hash'],
            new_training=False,optimizer_steps=0,acceptance='Every legal successful returned plan',
            environment_version=three.VERSION,local_assignment_interval=5,
            rl='Frozen high-level allocator, common goal resolver and low-level actor; no LLM personnel commands',
            h3='Frozen H3 allocator through the same goal resolver and low-level actor; no LLM personnel commands',
            reference='Always request; valid old-plan wait, cold-start RL; same variable latency',
            gate='Frozen three-action PPO, seeded categorical; L/QH/QR; no parameter updates',
            planning='Same in-session assistant, frozen public snapshot only, equal effort in both LLM arms',
            protocol='600 physical steps, 20-step formal plan, 40-step timeout; same maps, personnel and energy rules',
            all_results_retained=True,seed_selection='Five new development seeds fixed before any rollout; previous canceled 19200005 skipped',
            prior_three_pair_pilot=str(SOURCE.relative_to(train.REPO)),
            source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(three.__file__),Path(model.__file__),Path(train.ex.__file__)]},
            runtime_manifest_sha256=hashlib.sha256((RUNTIME/'manifest.json').read_bytes()).hexdigest()))
        (ROOT/'planner_protocol.txt').write_text(three.PROTOCOL)
        self.start_scene()

    def start_scene(self):
        seed=SEEDS[self.scene]
        self.episodes=[Episode(seed,m,1000+self.scene,self.low,self.high) for m in MODES]
        assert len({e.environment_initial_sha256 for e in self.episodes})==1

    def advance(self,answers):
        visible={p['ticket']:p for p in self.events()}
        for a in answers:
            assert visible[a['ticket']]['context_sha256']==a['context_sha256']
            e=next(e for e in self.episodes if e.pending and e.pending['public']['ticket']==a['ticket'])
            self.respond(e,a)
        while self.phase!='complete':
            for e in self.episodes:
                if not e.done and not e.pending:e.advance(self)
                if not e.done and e.env.w.t==600:
                    m=e.finish();self.metrics.append(m);run.append(ROOT/'private/metrics.jsonl',m)
            if all(e.done for e in self.episodes):
                self.finished.extend(self.episodes);self.scene+=1
                if self.scene==len(SEEDS):self.phase='complete';break
                self.start_scene();continue
            reused=False
            for p in self.events():
                if p['context_sha256'] in self.cache:
                    e=next(e for e in self.episodes if e.pending and e.pending['public']['ticket']==p['ticket'])
                    self.respond(e,dict(ticket=p['ticket'],context_sha256=p['context_sha256'],plan=copy.deepcopy(self.cache[p['context_sha256']])))
                    reused=True
            if not reused:break
        assert parameter_hash(self.gate)==self.frozen_hash
        run.atomic(ROOT/'pending.json',self.events())
        status=dict(phase=self.phase,completed_scenes=self.scene,total_scenes=len(SEEDS),
            completed_trajectories=len(self.metrics),completed_steps=600*len(self.metrics),
            pending=len(self.events()),new_training=False,optimizer_steps=0)
        run.atomic(ROOT/'status.json',status)
        p=ROOT/'private/driver.pkl';tmp=p.with_suffix('.tmp');tmp.write_bytes(cloudpickle.dumps(self));tmp.replace(p)
        return status


def main():
    # Instantiate from the imported module so cloudpickle does not freeze old
    # __main__ globals by value in subsequent resumptions.
    from . import four_arm as app
    torch.set_num_threads(1);app.configure()
    ap=argparse.ArgumentParser();ap.add_argument('--start',action='store_true');ap.add_argument('--answers');a=ap.parse_args()
    (ROOT/'private').mkdir(parents=True,exist_ok=True)
    if a.start:
        assert not (ROOT/'private/driver.pkl').exists();d=app.Driver()
    else:d=cloudpickle.loads((ROOT/'private/driver.pkl').read_bytes())
    visible={p['ticket']:p for p in d.events()};answers=[]
    if a.answers:
        for ticket,plan in json.loads(Path(a.answers).read_text()).items():
            answers.append(dict(ticket=ticket,context_sha256=visible[ticket]['context_sha256'],plan=plan))
    print(run.dumps(d.advance(answers)))


if __name__=='__main__':main()
