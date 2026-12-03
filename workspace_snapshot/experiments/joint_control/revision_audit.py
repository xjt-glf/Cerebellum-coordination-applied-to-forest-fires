"""Exact replay of all six frozen regression trajectories, without new plans."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cloudpickle
import torch

from . import audit, revision, train
from ..mac_gate import run
from ..mac_gate.model import parameter_hash
from ..mac_gate.runtime import actors


def main():
    torch.set_num_threads(1)
    root = revision.ROOT
    ck = torch.load(root / 'frozen.pt', map_location='cpu', weights_only=False)
    nets = {}
    for kind in ('gate', 'validator'):
        net = revision.Decoupled(kind)
        net.load_state_dict(ck[kind])
        net.eval()
        assert parameter_hash(net) == ck[kind + '_hash']
        nets[kind] = net
    driver = SimpleNamespace(**nets, updates=ck['updates'])
    saved = cloudpickle.loads((root / 'private/driver.pkl').read_bytes())
    assert saved.phase == 'complete'
    for kind, net in nets.items():
        assert parameter_hash(getattr(saved, kind)) == parameter_hash(net)
    terminal = {e.key: e for e in saved.episodes}
    answers = {a['ticket']: a for a in map(json.loads, (root / 'responses.jsonl').read_text().splitlines())}
    tests = [m for m in map(json.loads, (root / 'private/metrics.jsonl').read_text().splitlines()) if m['phase'] == 'test']
    assert len(tests) == 6
    assert {m['seed'] for m in tests} == set(revision.TEST)
    low, high = actors()
    records = []
    for m in tests:
        e = train.Episode(m['seed'], m['mode'], m['index'], low, high)
        assert e.key == m['key']
        with tempfile.TemporaryDirectory() as tmp, patch.object(train, 'ROOT', Path(tmp)):
            while e.env.w.t < 600:
                e.advance(driver)
                if e.pending:
                    pub = e.pending['public']
                    a = answers[pub['ticket']]
                    assert pub['context_sha256'] == a['context_sha256']
                    e.respond(a, driver)
            e.close_validator(terminal=True)
            fields = dict(transitions=e.rows, validator_transitions=e.validator_rows,
                          requests=e.request_log, reward_steps=e.reward_steps,
                          eval_steps=e.fb.eval_steps, execution_log=e.execution_log,
                          personnel_events=e.env.e.personnel_controller.events)
            for name, actual in fields.items():
                expected = json.loads((root / 'private' / e.key / (name + '.json')).read_text())
                assert json.loads(run.dumps(actual)) == expected, (e.key, name)
            assert len(e.fb.eval_steps) == 600
            assert e.fb.eval_steps[-1]['burned'] == m['burned_cells']
            digest = audit.assert_equivalent(e, terminal[e.key]) if e.key in terminal else None
        rec = dict(seed=e.seed, mode=e.mode, steps=600, requests=e.requests,
                   exact_logged_trajectory=True, canonical_terminal_sha256=digest)
        records.append(rec)
        print(run.dumps(rec), flush=True)
        e.env.close()
    result = dict(passed=True, trajectories=records,
                  gate_hash=parameter_hash(nets['gate']), validator_hash=parameter_hash(nets['validator']),
                  physical_steps=3600,
                  checks=['all public request hashes', 'all gate and validator transitions and probabilities',
                          'all request delays, outcomes and accepted actions', 'all 3600 rewards and metric steps',
                          'all personnel events and background execution records',
                          'full terminal state and RNG equality for last two retained in-memory episodes'],
                  limitation='Earlier four terminal objects were not retained; their complete logged trajectories were replayed exactly.')
    run.atomic(root / 'replay_audit.json', result)
    print(run.dumps(dict(passed=True, trajectories=6, physical_steps=3600)), flush=True)


if __name__ == '__main__':
    main()
