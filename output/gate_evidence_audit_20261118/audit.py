"""Read saved checkpoints and logs only. No fitting, simulator steps or requests."""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from workspace_snapshot.experiments.joint_control import three_action_model as gate
from workspace_snapshot.experiments.joint_control.fire_gate import report
from workspace_snapshot.experiments.joint_control.fire_gate.protocol import Banded

OUT = ROOT / 'output'
FIRST = OUT / 'fire_gate_five_bands_v1'
LAST = OUT / 'wait_gate_terminal_v1' / 'coordinate_repair'


def read(path):
    return json.loads(path.read_text())


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def rates(p):
    return [float(1 - p[0]), float(p[2] / (p[1] + p[2]))]


def describe(values):
    return dict(count=len(values), mean=mean(values), minimum=min(values), maximum=max(values))


def main():
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    ck = OUT / 'gate20_independent_19220409_12' / 'policy_2.pt'
    assert ck.read_bytes() == (OUT / 'gate20_ppo_20261118' / 'policy_2.pt').read_bytes()
    model = gate.Gate()
    frozen = torch.load(ck, map_location='cpu', weights_only=False)
    model.load_state_dict(frozen['model'])
    model.eval()
    bands = [[] for _ in range(5)]
    coverage, exploration, fire, first_actions, gaps = {}, {}, {}, [], []
    exposures = Counter()
    returned = Counter()
    by_result = {}
    pairsets = []
    for folder in [FIRST, LAST]:
        report.OUT = folder
        outcomes = []
        for band, cached in enumerate(csv_rows(folder / 'paired.csv')):
            seed = int(cached['seed'])
            arms = {}
            for arm in ['rl', 'h3', 'reference', 'old', 'policy']:
                row, steps, requests = report.audit('test', seed, arm, band)
                assert row['burn'] == int(cached[arm])
                arms[arm] = row
                if arm == 'old':
                    assert row['actor_hash'] == frozen['policy_hash']
                    returned.update(r['status'] for r in requests)
            assert len({v['initial'] for v in arms.values()}) == 1
            diff = arms['old']['burn'] - arms['reference']['burn']
            bands[band].append(diff)
            outcomes.append(diff)
            coverage[seed] = arms['old']['coverage'] - arms['reference']['coverage']
            exploration[seed] = arms['old']['exploration'] - arms['reference']['exploration']
            fire[seed] = {a:v['burn'] for a,v in arms.items()}
            root = folder / 'test' / 'runs' / f'{seed}_old'
            private = root / 'private' / read(root / 'result.json')['key']
            rows = read(private / 'transitions.json')
            prompts = {p['frame']['t']: p['frame'] for p in report.lines(root / 'public_prompts.jsonl')}
            channels = [Banded(seed + 70000, i) for i in range(5)]
            for r in rows:
                probs = r['probabilities']
                mask = torch.tensor([r['mask']])
                logits, _ = model(torch.tensor([r['features']]), mask)
                assert np.allclose(logits.softmax(-1)[0].numpy(), probs, atol=1e-6)
                exposures['all_decisions'] += 1
                exposures['requested'] += int(r['action'] != 0)
                if all(r['mask']):
                    first_actions.append([rates(probs)[0], int(np.argmax(probs)), r['action']])
                if r['t'] not in prompts:
                    continue
                f = prompts[r['t']]
                assert np.allclose(gate.features(f), r['features'], atol=1e-6)
                if not all(r['mask']):
                    continue
                comparisons = []
                for channel in channels:
                    pred = channel.public(f)
                    if channel.band == band:
                        assert pred == f['delay_prediction']
                    x = torch.from_numpy(gate.features(dict(f, delay_prediction=pred)))[None]
                    logits, _ = model(x, mask)
                    distribution = logits.softmax(-1)[0].numpy()
                    comparisons.append(rates(distribution) + [int(np.argmax(distribution))])
                gaps.append(dict(seed=seed, t=r['t'], last=f['acceptance_feedback']['last_result'],
                    request_high_minus_low=comparisons[-1][0]-comparisons[0][0],
                    request_span=np.ptp([c[0] for c in comparisons]),
                    wait_rl_span=np.ptp([c[1] for c in comparisons]),
                    argmax_changed=len(set(c[2] for c in comparisons))>1))
                by_result.setdefault(str(f['acceptance_feedback']['last_result']), []).append(rates(probs)[0])
        pairsets.append(outcomes)
    draft=csv_rows(OUT/'gate20_four_arm_19220406_08'/'planner_provenance.csv')
    head=read(LAST/'fit.json')['seed_heldout_predictions']
    raw=csv_rows(LAST/'decision_audit.csv')
    switches=sum(r['base_draw']!=r['selected'] for r in raw)
    assert all(int(row['identical_metric_steps'])==600 for row in csv_rows(LAST/'paired.csv'))
    recent = {a:mean(v[a] for s,v in fire.items() if s>=19220418) for a in fire[19220418]}
    result = dict(checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),
        historical_and_recent_differences=pairsets, delay_band_pairs=bands, two_panel_wins=sum(d<0 for ds in pairsets for d in ds),
        two_panel_fire_difference=mean(d for ds in pairsets for d in ds),recent_means=recent,
        logs=exposures, request_statuses=returned, all_legal_request_probability=describe([r[0] for r in first_actions]),
        all_legal_argmax_actions=Counter(['L','QH','QR'][r[1]] for r in first_actions),
        all_legal_sampled_actions=Counter(['L','QH','QR'][r[2]] for r in first_actions),
        full_frame_probe_count=len(gaps),request_span=describe([float(g['request_span']) for g in gaps]),
        request_high_minus_low=describe([float(g['request_high_minus_low']) for g in gaps]),
        wait_rl_span=describe([float(g['wait_rl_span']) for g in gaps]),argmax_changes=sum(g['argmax_changed'] for g in gaps),
        planner_request_frames_by_last_result={k:describe(v) for k,v in by_result.items()},
        waiter=dict(informative=sum(x['observed']!=0 for x in head),direction_correct=sum(x['estimate']*x['observed']>0 for x in head),
            model_mae=mean(abs(x['estimate']-x['observed']) for x in head),zero_mae=mean(abs(x['observed']) for x in head),
            switches=switches,decisions=len(raw)),
        legacy_draft_count=len(draft),legacy_draft_changed=sum(r['commands_differ_from_draft']=='True' for r in draft),
        legacy_draft_modes=Counter(v['input_mode'] for v in draft))
    delay_groups = {}
    for label, members in [('0-19',[0,1]),('20-29',[2]),('30-50',[3,4])]:
        samples = [row for seed,row in fire.items() if (seed-19220413)%5 in members]
        delay_groups[label] = dict(n=len(samples),
            always_beats_both_fast=sum(r['reference'] < min(r['rl'],r['h3']) for r in samples),
            both_fast_beat_always=sum(max(r['rl'],r['h3']) < r['reference'] for r in samples),
            old_beats_always=sum(r['old'] < r['reference'] for r in samples),
            old_beats_all=sum(r['old'] < min(r['rl'],r['h3'],r['reference']) for r in samples),
            gap_to_best_static=mean(r['old'] - min(r['rl'],r['h3'],r['reference']) for r in samples),
            gaps_old_minus_best=[r['old'] - min(r['rl'],r['h3'],r['reference']) for r in samples],
            means={a:mean(r[a] for r in samples) for a in ['rl','h3','reference','old']})
    result['delay_group_comparisons'] = delay_groups
    (HERE/'checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
if __name__=='__main__':
    main()
