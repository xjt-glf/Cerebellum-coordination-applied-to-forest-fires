"""Frozen-policy verifier deployment ablation; no training or new rule policy.

Only the sampling of the verifier action changes. The original actor probability,
gate RNG, environment, background execution and all reward calculations remain
those of the source experiment. Plans are reused only for identical public hashes.
"""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import cloudpickle
import torch

from . import revision, train
from ..mac_gate import run
from ..mac_gate.model import parameter_hash
from ..mac_gate.runtime import actors

ROOT = train.REPO / 'output/joint_control_ablation_20261117'
SOURCE = revision.ROOT
SEED = 19030000
INDEX = 3020  # Same gate and verifier random streams as the source learned run.
VARIANTS = ['verifier_argmax', 'accept_all']


def selection(probabilities, variant):
    if variant == 'verifier_argmax':
        return int(probabilities.argmax().item())  # Exact ties select rejection.
    if variant == 'accept_all':
        return 1
    raise ValueError(variant)


class Episode(train.Episode):
    def __init__(self, seed, variant, index, low, high):
        super().__init__(seed, 'learned', index, low, high)
        self.variant = variant
        self.key += '-' + variant
        self.interventions = []

    def respond(self, answer, driver):
        original = torch.multinomial

        def choose(input, num_samples, *args, **kwargs):
            sampled = original(input, num_samples, *args, **kwargs)
            if kwargs.get('generator') is not self.validator_rng:
                return sampled
            assert num_samples == 1 and input.ndim == 1 and len(input) == 2
            chosen = selection(input, self.variant)
            self.interventions.append(dict(t=self.env.w.t, ticket=answer['ticket'],
                p_accept=float(input[1]), sampled_action=int(sampled.item()), chosen_action=chosen))
            return torch.full_like(sampled, chosen)

        # The real draw is consumed before overriding ONLY this verifier RNG.
        # Low-level actor and gate sampling are never intercepted by this branch.
        with patch.object(torch, 'multinomial', choose):
            super().respond(answer, driver)


class Driver:
    def __init__(self):
        self.low, self.high = actors()
        ck = torch.load(SOURCE / 'frozen.pt', map_location='cpu', weights_only=False)
        for kind in ('gate', 'validator'):
            net = revision.Decoupled(kind)
            net.load_state_dict(ck[kind]); net.eval()
            assert parameter_hash(net) == ck[kind + '_hash']
            setattr(self, kind, net)
        self.updates = ck['updates']
        self.hashes = {kind: parameter_hash(getattr(self, kind)) for kind in ('gate', 'validator')}
        self.episodes = [Episode(SEED, v, INDEX, self.low, self.high) for v in VARIANTS]
        self.cache = {}
        self.cache_origins = {}
        self.metrics = []
        for line in (SOURCE / 'responses.jsonl').read_text().splitlines():
            a = json.loads(line)
            if a['ticket'].startswith('4c25fe5094-'):
                self.cache[a['context_sha256']] = a['plan']
                self.cache_origins[a['context_sha256']] = 'source_same_public_context'
        run.atomic(ROOT / 'preregister.json', dict(seed=SEED, index=INDEX, horizon=600,
            variants=VARIANTS, source_stochastic='4c25fe5094', source_always_llm='874b69ea79',
            source_frozen_sha256=hashlib.sha256((SOURCE/'frozen.pt').read_bytes()).hexdigest(),
            fixed_hashes=self.hashes,
            intervention='verifier deployment action only; actual probability logged unchanged',
            gate='unchanged seeded stochastic gate; same seed+887+3020 stream',
            verifier_rng='source random draw consumed, then action overridden',
            environment=train.ex.VERSION, new_training=False,
            reuse='Only plans with exactly matching immutable public-context hashes',
            planning='Assistant full planning from public snapshot only, equal standard across arms',
            interpretation='One known-failure diagnostic, not win-rate/generalization evidence',
            tie_rule='verifier argmax ties select reject; fire ties are not wins'))

    def events(self):
        ps = [e.pending['public'] for e in self.episodes if e.pending]
        if not ps:
            return []
        t = min(p['frame']['t'] for p in ps)
        return [p for p in ps if p['frame']['t'] == t]

    def respond(self, e, answer, origin):
        h = answer['context_sha256']
        old = self.cache.get(h)
        assert old is None or old == answer['plan']
        e.respond(answer, self)
        self.cache[h] = answer['plan']
        self.cache_origins.setdefault(h, origin)
        run.append(ROOT/'plan_provenance.jsonl', dict(ticket=answer['ticket'],context_sha256=h,origin=origin))

    def advance(self, answers):
        visible = {p['ticket']: p for p in self.events()}
        for a in answers:
            assert visible[a['ticket']]['context_sha256'] == a['context_sha256']
            e = next(e for e in self.episodes if e.pending and e.pending['public']['ticket'] == a['ticket'])
            self.respond(e, a, 'assistant_public_snapshot')
        while True:
            for e in self.episodes:
                if not e.done and not e.pending:
                    e.advance(self)
                if not e.done and e.env.w.t == 600:
                    m = e.finish(); m.update(variant=e.variant,phase='diagnostic')
                    self.metrics.append(m)
                    run.append(ROOT/'private/metrics.jsonl',m)
                    run.atomic(ROOT/'private'/e.key/'interventions.json',e.interventions)
            if all(e.done for e in self.episodes):
                break
            reused = False
            for pub in self.events():
                h = pub['context_sha256']
                if h in self.cache:
                    e = next(e for e in self.episodes if e.pending and e.pending['public']['ticket'] == pub['ticket'])
                    self.respond(e,dict(ticket=pub['ticket'],context_sha256=h,plan=self.cache[h]),self.cache_origins[h])
                    reused = True
            if not reused:
                break
        for kind, want in self.hashes.items():
            assert parameter_hash(getattr(self, kind)) == want
        run.atomic(ROOT/'pending.json', self.events())
        status = dict(phase='complete' if all(e.done for e in self.episodes) else 'diagnostic',
                      seed=SEED, completed=len(self.metrics),pending=len(self.events()),new_training=False)
        run.atomic(ROOT/'status.json',status)
        p=ROOT/'private/driver.pkl'; tmp=p.with_suffix('.tmp')
        tmp.write_bytes(cloudpickle.dumps(self));tmp.replace(p)
        return status


def main():
    torch.set_num_threads(1); train.ROOT = ROOT
    ap=argparse.ArgumentParser();ap.add_argument('--start',action='store_true');ap.add_argument('--answers')
    args=ap.parse_args();(ROOT/'private').mkdir(parents=True,exist_ok=True)
    if args.start:
        assert not (ROOT/'private/driver.pkl').exists()
        d=Driver()
    else:
        d=cloudpickle.loads((ROOT/'private/driver.pkl').read_bytes())
    visible={p['ticket']:p for p in d.events()};answers=[]
    if args.answers:
        for ticket,plan in json.loads(Path(args.answers).read_text()).items():
            answers.append(dict(ticket=ticket,context_sha256=visible[ticket]['context_sha256'],plan=plan))
    print(run.dumps(d.advance(answers)))


if __name__=='__main__':main()
