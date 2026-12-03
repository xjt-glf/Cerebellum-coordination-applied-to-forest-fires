"""Post-hoc exact replay and fixed-plan waiting probes; never trains a model.

True spatial states are diagnostic outputs only. Original public inputs, plans,
latency samples, checkpoint, and experiment artifacts remain untouched.
"""
import copy
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cloudpickle
import numpy as np
import torch

from . import audit, four_arm as app, three_action as three, three_action_model as model, train
from .three_action_report import csv_file, digest, unique_jsonl
from ..mac_gate import run
from ..mac_gate.model import parameter_hash
from ..mac_gate.runtime import actors

OUT = train.REPO / 'output/three_action_failure_diagnosis_20261118'
SEEDS = [19200008, 19200009]


def region_labels(env):
    seeds = np.asarray(env.e.fire_seeds)
    xy = np.indices(env.e.grid.shape)
    return ((xy[..., None] - seeds.T[:, None, None, :]) ** 2).sum(0).argmin(-1)


def snapshot(e):
    env = e.env
    g = env.e.grid['burning_state']
    labels = region_labels(env)
    people = []
    for p in env.e.rescuers:
        cmd = env.e.personnel_controller.active.get(p.rescuer_id, {})
        people.append(dict(id=p.rescuer_id, x=p.x, y=p.y, covered=bool(p.is_covered),
            task=cmd.get('task', 'auto'), state=cmd.get('state', 'auto'),
            target=copy.deepcopy(p.target_pos), waypoints=copy.deepcopy(cmd.get('waypoints', []))))
    return dict(t=env.w.t, burned=int((g > 0).sum()),
        regions=[dict(region=i, origin=list(map(int, seed)),
            affected=int(((g > 0) & (labels == i)).sum()),
            extinguished=int(((g == 3) & (labels == i)).sum()),
            observed_active=int(((env.e.team_map_info > 0) & (env.e.team_map_info < 2) & (labels == i)).sum()))
            for i, seed in enumerate(env.e.fire_seeds)], people=people,
        uavs=[dict(id=i, x=u.x, y=u.y, energy=u.e) for i, u in enumerate(env.e.uavs)])


class DiagnosticEpisode(app.Episode):
    def __init__(self, *args):
        super().__init__(*args)
        self.diagnostic_steps = [snapshot(self)]

    def hook(self, env):
        super().hook(env)
        self.diagnostic_steps.append(snapshot(self))


def outcome(e, start):
    steps = e.fb.eval_steps[start:]
    s = snapshot(e)
    events = [x for x in e.env.e.personnel_controller.events if x['t'] >= start]
    return dict(end=s['t'], burned=s['burned'], regions=[x['affected'] for x in s['regions']],
        mean_coverage=float(np.mean([x['coverage'] for x in steps])),
        final_exploration=steps[-1]['exploration'],
        coverage_fallback_events=sum(x['event'] == 'coverage_fallback' for x in events),
        end_people=s['people'])


def main():
    torch.set_num_threads(1)
    app.configure()
    OUT.mkdir(exist_ok=True)
    original = cloudpickle.loads((app.ROOT / 'private/driver.pkl').read_bytes())
    config = json.loads((app.ROOT / 'preregister.json').read_text())
    ckpath = train.REPO / config['source_checkpoint']
    ckhash = digest(ckpath)
    assert ckhash == config['checkpoint_sha256']
    for name, h in config['source_sha256'].items():
        assert digest(Path(__file__).parent / name) == h, name
    gate = model.Gate()
    gate.load_state_dict(torch.load(ckpath, map_location='cpu', weights_only=False)['model'])
    driver = SimpleNamespace(gate=gate, updates=4)
    assert parameter_hash(gate) == config['model_hash']
    answers, duplicates = unique_jsonl(app.ROOT / 'responses.jsonl', 'ticket')
    pubs, duplicate_public = unique_jsonl(app.ROOT / 'public_prompts.jsonl', 'ticket')
    assert not duplicates and not duplicate_public
    low, high = actors()
    results, probes, regional, chronology = [], [], [], []
    for source in original.finished:
        if source.seed not in SEEDS or source.mode not in ['reference_eval', 'policy_eval']:
            continue
        e = DiagnosticEpisode(source.seed, source.mode, source.index, low, high)
        with tempfile.TemporaryDirectory() as tmp, patch.object(three, 'ROOT', Path(tmp)), patch.object(train, 'ROOT', Path(tmp)):
            (Path(tmp) / 'private').mkdir()
            while e.env.w.t < 600:
                e.advance(driver)
                if not e.pending:
                    continue
                pub = e.pending['public']
                assert run.dumps(pub) == run.dumps(pubs[pub['ticket']]), pub['ticket']
                # Local causal probe: same arrival plan, latency and initial state;
                # change only waiting execution, then stop at this cycle's end.
                alt = None
                if source.mode == 'policy_eval' and e.has_llm and e.pending['sample']['delay'] + e.env.w.t < 600:
                    alt = cloudpickle.loads(cloudpickle.dumps(e))
                    assert audit.state(alt) == audit.state(e)
                    alt.wait_action = 'QR' if e.wait_action == 'QH' else 'QH'
                e.respond(answers[pub['ticket']], driver)
                if alt is not None:
                    alt.respond(answers[pub['ticket']], driver)
                    actual, changed = outcome(e, pub['frame']['t']), outcome(alt, pub['frame']['t'])
                    assert actual['end'] == changed['end']
                    probes.append(dict(seed=e.seed, ticket=pub['ticket'], t=pub['frame']['t'],
                        actual_action=e.request_log[-1]['choice'], alternative_action=alt.wait_action,
                        delay=e.request_log[-1]['wait'], actual=actual, alternative=changed,
                        delta_burn_alternative_minus_actual=changed['burned']-actual['burned'],
                        delta_coverage_alternative_minus_actual=changed['mean_coverage']-actual['mean_coverage']))
                    alt.env.close()
            m = e.finish()
        for field in ['rows', 'validator_rows', 'request_log', 'reward_steps', 'execution_log']:
            assert getattr(e, field) == getattr(source, field), (e.key, field)
        assert e.fb.eval_steps == source.fb.eval_steps
        assert e.env.e.personnel_controller.events == source.env.e.personnel_controller.events
        terminal_sha = audit.assert_equivalent(e, source)
        run.atomic(OUT / f'{e.key}_spatial_trace.json', e.diagnostic_steps)
        event_counts = Counter(x['event'] for x in e.env.e.personnel_controller.events)
        q = e.request_log
        delays = [x['private_sample']['delay'] for x in q]
        stages = {}
        for x in e.execution_log:
            key = x['phase'] + '_' + x['controller']
            stages[key] = stages.get(key, 0) + x['duration']
        results.append(dict(seed=e.seed, mode=e.mode, replay_exact=True, terminal_sha256=terminal_sha,
            fire=m['burned_cells'], coverage=m['cov_mean'], exploration=m['mean_exploration'],
            requests=len(q), status_counts=dict(Counter(x['status'] for x in q)),
            action_counts=m['action_counts'], phases=stages,
            mean_sampled_delay=float(np.mean(delays)), max_sampled_delay=max(delays),
            max_request_gap=max(b['snapshot_t']-a['snapshot_t'] for a,b in zip(q,q[1:])),
            person_events=dict(event_counts), reward_components={k:sum(x[k] for x in e.reward_steps)
                for k in ['fire','coverage','exploration','depletion','disconnect']}))
        for s in e.diagnostic_steps:
            for r in s['regions']:
                regional.append(dict(seed=e.seed,mode=e.mode,t=s['t'],**r))
        for x in q:
            pub=pubs[x['ticket']]; plan=answers[x['ticket']]['plan']
            chronology.append(dict(seed=e.seed,mode=e.mode,t=x['snapshot_t'],arrival=x['snapshot_t']+x['wait'],
                action=x['choice'],status=x['status'],F=pub['frame']['F'],
                P=pub['frame']['P'],missions=pub['frame']['missions'],U=pub['frame']['U'],plan=plan))
        print(run.dumps(dict(replayed=e.key,fire=m['burned_cells'],probes=len(probes))),flush=True)
    assert digest(ckpath)==ckhash and parameter_hash(gate)==config['model_hash']
    run.atomic(OUT/'summary.json',dict(results=results,replayed=4,original_steps=2400,
        new_training=False,optimizer_steps=0,checkpoint_sha256=ckhash,
        probe_count=len(probes),probe_scope='Same-state/same-plan/same-delay QH vs QR until one cycle ends; not a full-episode treatment effect',
        spatial_partition='Nearest initial fire center, disjoint and exhaustive; post-hoc accounting, not causal attribution'))
    run.atomic(OUT/'waiting_probes.json',probes)
    csv_file(OUT/'regional_curves.csv',regional)
    run.atomic(OUT/'request_chronology.json',chronology)
    run.atomic(OUT/'source_hashes.json',{str(p.relative_to(train.REPO)):digest(p) for p in
        [app.ROOT/'private/driver.pkl',app.ROOT/'responses.jsonl',app.ROOT/'public_prompts.jsonl',ckpath,Path(__file__)]})


if __name__=='__main__':
    main()
