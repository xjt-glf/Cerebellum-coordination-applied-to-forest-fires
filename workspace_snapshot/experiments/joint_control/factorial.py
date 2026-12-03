"""Frozen request-policy x waiting-controller diagnostic; no optimizer updates."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import cloudpickle
import torch

from . import ablation, revision, train
from ..mac_gate import run
from ..mac_gate.model import parameter_hash
from ..mac_gate.runtime import actors, execute

ROOT = train.REPO / 'output/joint_control_factorial_20261117'
SEEDS = [19030000, 19200000, 19200001, 19200002]
VARIANTS = ['always_QH', 'always_QR', 'gate_QH', 'gate_QR']


class Episode(ablation.Episode):
    def __init__(self, seed, variant, index, low, high):
        super().__init__(seed, 'accept_all', index, low, high)
        assert variant in VARIANTS
        self.variant = variant
        self.key = self.key.removesuffix('-accept_all') + '-' + variant
        self.mode = 'always_llm' if variant.startswith('always') else 'learned'

    def orders(self, frame, phase):
        return train.ex.background_orders(self.env, frame, self.has_llm,
            always_old=(phase == 'waiting' and self.variant.endswith('QH')))

    def public(self, cost=train.COST):
        f = super().public(cost)
        orders, protected = self.orders(f, 'waiting')
        f['wait'] = orders
        f['execution_contracts'] = [[int(self.env.ages[i]), i in protected,
            self.env.w.t-self.last_adopted if self.last_adopted is not None else 600] for i in range(4)]
        return f

    def background(self, n, frame=None, phase='local'):
        first = True
        while n and self.env.w.t < 600:
            f = frame if first and frame is not None else self.peek()
            orders, protected = self.orders(f, phase)
            k = min(train.LOCAL_WINDOW, n, 600-self.env.w.t)
            self.execution_log.append(dict(t=self.env.w.t,duration=k,phase=phase,protected=protected,
                controller='QH' if phase=='waiting' and self.variant.endswith('QH') else 'QR',
                orders=copy.deepcopy(orders)))
            execute(self.env, orders, k, people=[], phase=f'v3_{phase}')
            n -= k; first = False

    def respond(self, answer, driver):
        original = torch.multinomial
        def choose(input, num_samples, *args, **kwargs):
            sampled = original(input, num_samples, *args, **kwargs)
            if kwargs.get('generator') is not self.validator_rng:
                return sampled
            assert num_samples == 1 and input.ndim == 1 and len(input) == 2
            self.interventions.append(dict(t=self.env.w.t,ticket=answer['ticket'],
                p_accept=float(input[1]),sampled_action=int(sampled.item()),chosen_action=1))
            return torch.ones_like(sampled)
        with patch.object(torch, 'multinomial', choose):
            train.Episode.respond(self, answer, driver)


class Driver:
    def __init__(self):
        self.low, self.high = actors()
        ck = torch.load(revision.ROOT/'frozen.pt',map_location='cpu',weights_only=False)
        for kind in ('gate','validator'):
            net=revision.Decoupled(kind);net.load_state_dict(ck[kind]);net.eval()
            assert parameter_hash(net)==ck[kind+'_hash'];setattr(self,kind,net)
        self.updates=ck['updates'];self.hashes={k:parameter_hash(getattr(self,k)) for k in ('gate','validator')}
        self.scene=0;self.metrics=[];self.finished=[];self.cache={};self.origins={}
        for source in [revision.ROOT, ablation.ROOT]:
            for a in map(json.loads,(source/'responses.jsonl').read_text().splitlines()):
                h=a['context_sha256']
                if h in self.cache:assert self.cache[h]==a['plan']
                self.cache[h]=a['plan'];self.origins[h]=str(source.relative_to(train.REPO))
        run.atomic(ROOT/'preregister.json',dict(seeds=SEEDS,variants=VARIANTS,horizon=600,
            purpose='Development diagnostic only; all four scenes retained, not final win-rate testing',
            fixed_hashes=self.hashes,environment=train.ex.VERSION,new_training=False,
            acceptance='Every legal successful return; sampled verifier draw consumed for gate arms only',
            request='Always when eligible vs same frozen stochastic gate; local checks every5 and formal20',
            waiting='QH old valid orders vs QR RL + common commitment protection; only while pending',
            other_phases='Identical QR common executor during local and failure fallback phases',
            historical_feature_contract='Legacy last_choice encodes any request as QR in all arms',
            planning='Same full-capability assistant; immutable public snapshot only, equal effort',
            reuse='Only exact full public context SHA256, same original planner protocol',
            rng='Same scene initialization; same per-time gateway latency tape; paired gate RNG within QH/QR. Dynamic environment RNG remains action-dependent.',
            prior_baselines='Historical results only reused after exact replay; failures may differ because all failure fallback is now common QR',
            source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}))
        (ROOT/'planner_protocol.txt').write_text(train.PROTOCOL)
        self.start_scene()

    def start_scene(self):
        seed=SEEDS[self.scene]
        # Preserve source gate stream on the old regression seed. Within each
        # policy pair, QH/QR use identical indices and initial RNG states.
        gate_index=3020 if self.scene==0 else 4000+10*self.scene
        self.episodes=[Episode(seed,v,gate_index+(v.startswith('always')),self.low,self.high) for v in VARIANTS]

    def events(self):
        ps=[e.pending['public'] for e in self.episodes if e.pending]
        if not ps:return []
        t=min(p['frame']['t'] for p in ps)
        return [p for p in ps if p['frame']['t']==t]

    def respond(self, e, a, origin):
        h=a['context_sha256'];assert h not in self.cache or self.cache[h]==a['plan']
        e.respond(a,self);self.cache[h]=a['plan'];self.origins.setdefault(h,origin)
        run.append(ROOT/'plan_provenance.jsonl',dict(ticket=a['ticket'],context_sha256=h,origin=origin))

    def advance(self, answers):
        visible={p['ticket']:p for p in self.events()}
        for a in answers:
            assert visible[a['ticket']]['context_sha256']==a['context_sha256']
            e=next(e for e in self.episodes if e.pending and e.pending['public']['ticket']==a['ticket'])
            self.respond(e,a,'assistant_public_snapshot')
        while True:
            for e in self.episodes:
                if not e.done and not e.pending:e.advance(self)
                if not e.done and e.env.w.t==600:
                    m=e.finish();m.update(variant=e.variant,phase='diagnostic');self.metrics.append(m)
                    run.append(ROOT/'private/metrics.jsonl',m)
                    run.atomic(ROOT/'private'/e.key/'interventions.json',e.interventions)
            if all(e.done for e in self.episodes):
                self.finished.extend(self.episodes)
                self.scene+=1
                if self.scene==len(SEEDS):break
                self.start_scene();continue
            reused=False
            for pub in self.events():
                h=pub['context_sha256']
                if h in self.cache:
                    e=next(e for e in self.episodes if e.pending and e.pending['public']['ticket']==pub['ticket'])
                    self.respond(e,dict(ticket=pub['ticket'],context_sha256=h,plan=self.cache[h]),self.origins[h])
                    reused=True
            if not reused:break
        for k,h in self.hashes.items():assert parameter_hash(getattr(self,k))==h
        run.atomic(ROOT/'pending.json',self.events())
        status=dict(phase='complete' if self.scene==len(SEEDS) else 'diagnostic',
            scene=self.scene,seeds_completed=self.scene,completed=len(self.metrics),
            pending=len(self.events()),new_training=False)
        run.atomic(ROOT/'status.json',status)
        p=ROOT/'private/driver.pkl';tmp=p.with_suffix('.tmp');tmp.write_bytes(cloudpickle.dumps(self));tmp.replace(p)
        return status


def main():
    torch.set_num_threads(1);train.ROOT=ROOT
    ap=argparse.ArgumentParser();ap.add_argument('--start',action='store_true');ap.add_argument('--answers')
    a=ap.parse_args();(ROOT/'private').mkdir(parents=True,exist_ok=True)
    if a.start:
        assert not (ROOT/'private/driver.pkl').exists();d=Driver()
    else:d=cloudpickle.loads((ROOT/'private/driver.pkl').read_bytes())
    visible={p['ticket']:p for p in d.events()};answers=[]
    if a.answers:
        for ticket,plan in json.loads(Path(a.answers).read_text()).items():
            answers.append(dict(ticket=ticket,context_sha256=visible[ticket]['context_sha256'],plan=plan))
    print(run.dumps(d.advance(answers)))


if __name__=='__main__':main()
