"""Replay every saved episode and PPO update without consulting a new planner."""
import copy
import hashlib
import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from . import run
from .model import Gate, parameter_hash, update
from .runtime import ROOT, actors


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def main():
    torch.set_num_threads(1)
    assert read(ROOT / 'status.json')['phase'] == 'complete'
    started = time.monotonic()
    metrics = lines(ROOT / 'private/metrics.jsonl')
    prompts = lines(ROOT / 'public_prompts.jsonl')
    responses = lines(ROOT / 'responses.jsonl')
    assert len({p['ticket'] for p in prompts}) == len(prompts) == len(responses)
    by_prompt = {p['ticket']: p for p in prompts}
    by_response = {p['ticket']: p for p in responses}
    assert by_prompt.keys() == by_response.keys()
    for p in prompts:
        context = dict(protocol_version=p['protocol_version'], frame=p['frame'])
        sha = hashlib.sha256(run.dumps(context).encode()).hexdigest()
        assert sha == p['context_sha256'] == by_response[p['ticket']]['context_sha256']
    low, high = actors()
    results = []
    with tempfile.TemporaryDirectory(prefix='brain-macgate-audit-') as tmp:
        isolated = Path(tmp)
        (isolated / 'private').mkdir()
        for m in sorted(metrics, key=lambda x: x['index']):
            episode_start = time.monotonic()
            version = m['index'] if m['kind'] == 'train' else 3
            checkpoint = ROOT / ('gate_initial.pt' if version == 0 else f'gate_update_{version:03d}.pt')
            saved = torch.load(checkpoint, weights_only=False, map_location='cpu')
            model = Gate(saved['dim']); model.load_state_dict(saved['model'])
            driver = SimpleNamespace(model=model, updates=version, cost=.001)
            with patch.object(run, 'ROOT', isolated):
                episode = run.Episode(m['seed'], m['kind'], m['index'], low, high)
                while episode.env.w.t < 600:
                    episode.advance(driver)
                    if episode.pending:
                        p = episode.pending['public']
                        assert p == by_prompt[p['ticket']], (m['key'], 'public context mismatch', p['ticket'])
                        episode.respond(copy.deepcopy(by_response[p['ticket']]), driver)
                new_metrics = episode.finish()
            for name in ['transitions', 'eval_steps', 'reward_steps', 'personnel_events', 'requests']:
                a = read(ROOT / 'private' / m['key'] / f'{name}.json')
                b = read(isolated / 'private' / m['key'] / f'{name}.json')
                if name == 'requests':
                    for records in [a, b]:
                        for row in records:
                            row.pop('response_wall_seconds', None)
                assert a == b, (m['key'], name, 'replay mismatch')
            for key in ['burned_cells', 'mean_exploration', 'cov_mean', 'fusion',
                        'total_reward', 'requests', 'accepted', 'depleted']:
                assert m[key] == new_metrics[key], (m['key'], key)
            # Recompute the objective independently from the physical trajectory.
            steps = episode.fb.eval_steps
            rs = episode.reward_steps
            objective = .5 * np.mean([s['coverage'] + s['exploration'] for s in steps])
            objective -= .5 * (steps[-1]['burned'] - m['initial_burn']) / 500
            objective -= m['depleted'] + .001 * m['requests']
            objective += sum(s['disconnect'] for s in rs)
            assert abs(objective - m['total_reward']) < 1e-12
            update_matches = None
            if m['kind'] == 'train':
                optimizer = torch.optim.Adam(model.parameters(), lr=.0003)
                optimizer.load_state_dict(saved['optimizer'])
                update(model, optimizer, episode.rows)
                expected = torch.load(ROOT / f'gate_update_{version+1:03d}.pt', weights_only=False)
                assert parameter_hash(model) == expected['parameter_hash'], 'PPO update mismatch'
                update_matches = True
            result = dict(key=m['key'], kind=m['kind'], seed=m['seed'], steps=600,
                prompts=m['requests'], recorded_trajectory_exact=True,
                objective_reconciles=True, ppo_update_exact=update_matches,
                replay_seconds=time.monotonic()-episode_start)
            results.append(result)
            print(json.dumps(result), flush=True)
    initial = torch.load(ROOT / 'gate_initial.pt', weights_only=False)
    final = torch.load(ROOT / 'gate_last.pt', weights_only=False)
    delta = {}
    for group in ['encoder', 'actor', 'critic']:
        differences = torch.cat([(final['model'][k]-v).flatten() for k,v in initial['model'].items() if k.startswith(group)])
        delta[group] = dict(l2=float(differences.norm()), max_abs=float(differences.abs().max()),
                            changed=int((differences != 0).sum()), total=differences.numel())
        assert delta[group]['changed'] > 0
    test = next(m for m in metrics if m['kind'] == 'gate')
    rows = read(ROOT / 'private' / test['key'] / 'transitions.json')
    x = torch.tensor([r['features'] for r in rows], dtype=torch.float32)
    mask = torch.tensor([r['mask'] for r in rows], dtype=torch.bool)
    distributions = {}
    for name, checkpoint in [('initial', initial), ('final', final)]:
        model = Gate(checkpoint['dim']); model.load_state_dict(checkpoint['model'])
        with torch.no_grad():
            logits, _ = model(x, mask)
            probs = logits.softmax(-1)[:, 1]
            entropy = torch.distributions.Categorical(logits=logits).entropy()
        distributions[name] = dict(mean=float(probs.mean()), min=float(probs.min()),
            max=float(probs.max()), mean_entropy=float(entropy.mean()))
    all_requests = [r for m in metrics for r in read(ROOT / 'private' / m['key'] / 'requests.json')]
    delays = np.array([r['private_sample']['delay'] for r in all_requests])
    statuses = {s: sum(r['status'] == s for r in all_requests) for s in sorted({r['status'] for r in all_requests})}
    report = dict(status='passed', episodes=results, total_replayed_steps=600*len(results),
        prompt_response_hashes_verified=len(prompts), parameter_delta=delta,
        frozen_gate_probability_on_heldout_states=distributions,
        request_statuses=statuses, delay=dict(min=int(delays.min()), max=int(delays.max()), mean=float(delays.mean())),
        seconds=time.monotonic()-started,
        excluded_nondeterministic_fields=['response_wall_seconds', 'metrics.seconds', 'metrics.timing'],
        scope='Exact recorded public contexts, transitions, physical metric trajectories, rewards, personnel events and request timing; exact three PPO checkpoint hashes. Hidden-state fork replay is separately tested.')
    run.atomic(ROOT / 'audit.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
