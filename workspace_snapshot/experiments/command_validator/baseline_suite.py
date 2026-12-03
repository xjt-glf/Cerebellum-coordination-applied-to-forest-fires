"""Preregistered four-arm evaluation; human-reviewed public-only LLM inbox.

No seed search, automatic planner, training, or outcome-based exclusion occurs here.
"""
import argparse
import copy
import hashlib
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cloudpickle
import torch

from ..mac_gate import run
from ..mac_gate.model import Gate, parameter_hash
from ..mac_gate.runtime import actors, VERSION, RUNTIME
from . import followup as f, runner as base
from .model import Validator

ROOT = base.REPO / 'output/gate_validator_baselines_20261116'
SEEDS = list(range(19030000, 19030010))
MODES = ['rl', 'h3', 'llm_old', 'gate_validator']


class BaselineEpisode(run.Episode):
    # The same diagnostic reward is logged in all arms; no weights are updated.
    hook = base.Episode.hook

    def __init__(self, seed, mode, index, low, high):
        super().__init__(seed, dict(rl='R', h3='H', llm_old='A')[mode], index, low, high)
        self.mode = mode
        self.verify_pending = None

    def finish(self):
        m = super().finish()
        m.update(mode=self.mode, adopted=sum(r['accepted'] for r in self.request_log),
                 rejected=0, validator_decisions=0,
                 task_return=sum(r['reward'] for r in self.reward_steps))
        run.atomic(ROOT / 'private' / self.key / 'metrics.json', m)
        return m


def episode(seed, mode, index, low, high):
    cls = f.Episode if mode == 'gate_validator' else BaselineEpisode
    return cls(seed, mode, index, low, high)


def models():
    gate = Gate(541)
    gate.load_state_dict(torch.load(base.GATE, map_location='cpu', weights_only=False)['model'])
    validator = Validator()
    validator.load_state_dict(torch.load(f.CHECKPOINT, map_location='cpu', weights_only=False)['model'])
    for m in [gate, validator]:
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
    assert parameter_hash(gate) == f.EXPECTED_GATE
    assert parameter_hash(validator) == f.EXPECTED_VALIDATOR
    return gate, validator


class Driver(f.Driver):
    def __init__(self):
        self.low, self.high = actors()
        self.model, self.validator = models()
        self.cost = .001
        self.updates = 8
        self.seed_index = 0
        self.metrics = []
        self.cache = {}
        self.phase = 'evaluation'
        # Written before constructing any evaluation environment.
        config = dict(seeds=SEEDS, modes=MODES, horizon=600, training=False,
            gate_checkpoint=str(base.GATE), gate_hash=f.EXPECTED_GATE,
            validator_checkpoint=str(f.CHECKPOINT), validator_hash=f.EXPECTED_VALIDATOR,
            environment_version=VERSION, runtime_manifest_sha256=hashlib.sha256(
                (RUNTIME / 'manifest.json').read_bytes()).hexdigest(),
            seed_selection='Ten consecutive new seeds declared before simulation; all retained.',
            primary_metric='burned_cells at physical step 600; lower is better',
            secondary_metrics=['mean_exploration', 'cov_mean', 'fusion', 'requests', 'adopted', 'rejected'],
            success='Strictly fewer burned cells than each of the three baselines; ties are not wins.',
            timeout=40, formal_steps=20, gate_frequency='At cycle boundaries, not every physical step',
            latency='Frozen synthetic distance/queue/server variable latency; actual delay hidden until arrival',
            llm_old_wait='Keep valid old UAV assignments. Bootstrap and finished/invalid assignments use RL. '
                         'Personnel missions persist. Immediate next request after the 20-step formal window.',
            gate_wait='RL; original frozen verifier accepts/rejects the whole returned plan',
            planner='Same in-session assistant and full UAV/personnel capability in both LLM arms; '
                    'explicit review of immutable public snapshots; no scripted plans or privileged state',
            display='Only earliest unresolved request time per scene. Opaque tickets; no arm/seed/outcome labels. '
                    'Waiting orders can indirectly reveal arm; not independent double blinding.',
            cache='Identical complete public context hash requires identical plan across arms',
            exclusions=[], model_selection=False,
            limitations=['Ten seeds and one frozen model initialization',
                         'Legacy low-level actor privileged features unchanged',
                         'Common initial RNG is not an action-independent exogenous event tape',
                         'One assistant implements and plans; behavioral arm clues remain visible'])
        run.atomic(ROOT / 'config.json', config)
        (ROOT / 'planner_protocol.txt').write_text(run.PROTOCOL +
            '\nThis evaluation uses equal planning effort in both LLM arms. '
            'Do not inspect private outcomes while planning. Preserve every seed.\n')
        self.start_scene()

    def start_scene(self):
        self.episodes = [episode(SEEDS[self.seed_index], m, 4000 + 10*self.seed_index+i,
                                 self.low, self.high) for i, m in enumerate(MODES)]

    def advance(self, answers):
        status = super().advance(answers)
        status.update(total=len(SEEDS)*len(MODES))
        run.atomic(ROOT / 'status.json', status)
        return status


def show():
    groups = {}
    for event in json.loads((ROOT / 'pending.json').read_text()):
        p = event['public']
        key = p['context_sha256']
        if key not in groups:
            frame = copy.deepcopy(p['frame'])
            frame['R'] = sorted(frame['R'], key=lambda r: r[4], reverse=True)[:8]
            # Lossless grouping of identical personnel telemetry for readability.
            people = {}
            for person in frame.pop('P'):
                value = person[1:]
                group = people.setdefault(run.dumps(value), dict(ids=[], state=value))
                group['ids'].append(person[0])
            frame['P_groups'] = list(people.values())
            # Actual waiting orders are retained; redundant proposals/history need
            # not identify the arm to the planner. Full frames remain archived.
            frame.pop('rl')
            frame.pop('gate_history')
            frame.pop('request_cost')
            frame['delay_prediction'] = {k: frame['delay_prediction'][k]
                for k in ['mean', 'p90', 'p_failure', 'p_timeout', 'available']}
            groups[key] = dict(tickets=[], frame=frame)
        groups[key]['tickets'].append(p['ticket'])
    for group in groups.values():
        print(run.dumps(group))


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def replay_one(m):
    """Independent process, deterministic archived-plan replay, no new LLM calls."""
    torch.set_num_threads(1)
    prompts = {p['ticket']:p for p in jsonl(ROOT/'public_prompts.jsonl')}
    replies = {r['ticket']:r for r in jsonl(ROOT/'responses.jsonl')}
    low, high = actors(); gate, validator = models()
    driver = SimpleNamespace(model=gate,validator=validator,cost=.001,updates=8)
    with tempfile.TemporaryDirectory() as temp, patch.object(run,'ROOT',Path(temp)), \
            patch.object(base,'ROOT',Path(temp)), patch.object(f,'ROOT',Path(temp)):
        e = episode(m['seed'],m['mode'],m['index'],low,high)
        while e.env.w.t < 600:
            e.advance(driver)
            if e.pending:
                p = e.pending['public']; assert p == prompts[p['ticket']]
                e.respond(replies[p['ticket']],driver)
        original = json.loads((ROOT/'private'/m['key']/'eval_steps.json').read_text())
        assert e.fb.eval_steps == original
        assert [s['t'] for s in original] == list(range(1,601))
        assert original[-1]['burned'] == m['burned_cells']
        cov = sum(s['coverage'] for s in original)/600
        exp = sum(s['exploration'] for s in original)/600
        assert abs(cov-m['cov_mean']) < 1e-10 and abs(exp-m['mean_exploration']) < 1e-10
        assert abs((cov+exp)/2-m['fusion']) < 1e-10
        if m['mode'] == 'gate_validator':
            old = json.loads((ROOT/'private'/m['key']/'validator_transitions.json').read_text())
            assert [r['action'] for r in e.validator_rows] == [r['action'] for r in old]
        assert len(e.request_log) == m['requests']
        e.env.close()
    assert parameter_hash(gate) == f.EXPECTED_GATE and parameter_hash(validator) == f.EXPECTED_VALIDATOR
    return m['key']


def audit():
    assert json.loads((ROOT/'status.json').read_text())['phase'] == 'complete'
    source_manifest = json.loads((ROOT/'policy_source_manifest.json').read_text())
    for name, expected in source_manifest['files'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name
    rows = jsonl(ROOT/'private/metrics.jsonl')
    assert len(rows) == 40 and len({(r['seed'],r['mode']) for r in rows}) == 40
    assert {(r['seed'],r['mode']) for r in rows} == {(s,m) for s in SEEDS for m in MODES}
    ps, rs = jsonl(ROOT/'public_prompts.jsonl'), jsonl(ROOT/'responses.jsonl')
    prompts = {p['ticket']:p for p in ps}; replies = {r['ticket']:r for r in rs}
    assert len(prompts) == len(ps) and len(replies) == len(rs) and set(prompts) == set(replies)
    cache = {}
    for p in ps:
        answer = replies[p['ticket']]
        assert f.sha(dict(protocol_version=p['protocol_version'],frame=p['frame'])) == p['context_sha256']
        assert p['context_sha256'] == answer['context_sha256']
        assert cache.setdefault(p['context_sha256'],answer['plan']) == answer['plan']
    from .audit_live_baseline_suite import evidence
    checks_path = ROOT/'replay_checks.jsonl'
    checked = {r['key']:r for r in jsonl(checks_path)} if checks_path.exists() else {}
    remaining = []
    for m in rows:
        if m['key'] in checked:
            assert checked[m['key']]['passed'] and checked[m['key']]['evidence'] == evidence(m)
        else:
            remaining.append(m)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, key in enumerate(pool.map(replay_one,remaining)):
            assert key == remaining[i]['key']
            print(run.dumps(dict(replayed=40-len(remaining)+i+1,total=40)),flush=True)
    result = dict(passed=True,replayed=40,physical_steps=24000,requests=len(prompts),
                  metrics_independently_recomputed=True,models_unchanged=True,
                  policy_sources_unchanged=True,exclusions=[])
    run.atomic(ROOT/'audit.json',result)
    print(run.dumps(result))


def main():
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument('--start',action='store_true'); ap.add_argument('--show',action='store_true')
    ap.add_argument('--answers'); ap.add_argument('--answer-json')
    ap.add_argument('--replay',action='store_true')
    args = ap.parse_args()
    if args.replay:
        audit(); return
    ROOT.mkdir(exist_ok=True); (ROOT/'private').mkdir(exist_ok=True)
    with patch.object(run,'ROOT',ROOT),patch.object(base,'ROOT',ROOT), \
            patch.object(f,'ROOT',ROOT),patch.object(f,'SEEDS',SEEDS):
        if args.show:
            show(); return
        if args.start:
            assert not (ROOT/'private/driver.pkl').exists(), 'Existing run: resume it'
            driver = Driver()
        else:
            driver = cloudpickle.loads((ROOT/'private/driver.pkl').read_bytes())
        answers = []
        if args.answers or args.answer_json:
            visible = {x['public']['ticket']:x['public'] for x in json.loads((ROOT/'pending.json').read_text())}
            plans = json.loads(Path(args.answers).read_text()) if args.answers else json.loads(args.answer_json)
            for ticket,plan in plans.items():
                answers.append(dict(ticket=ticket,context_sha256=visible[ticket]['context_sha256'],plan=plan))
        print(run.dumps(driver.advance(answers)))
        if args.answer_json:show()


if __name__ == '__main__':
    main()
