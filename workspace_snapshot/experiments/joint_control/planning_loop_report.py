"""Audit all four completed planning regressions and export inspectable results."""
import csv
import json
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cloudpickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from . import audit, planning_loop as app, three_action as three, three_action_model as model, train
from .diagnose_four_arm_failures import snapshot
from .three_action_report import csv_file, digest, unique_jsonl
from ..mac_gate import run
from ..mac_gate.model import parameter_hash
from ..mac_gate.runtime import actors, RUNTIME

OLD = train.REPO / 'output/three_action_four_arm_20261117'
LABELS = {'reference_eval': 'Always LLM', 'policy_eval': 'Frozen PPO gate'}
COLORS = {'reference_eval': '#c5683e', 'policy_eval': '#16788b'}


class ReplayEpisode(app.Episode):
    """Post-hoc spatial accounting only; never used to generate a plan."""
    def __init__(self, *args):
        super().__init__(*args)
        self.spatial = [snapshot(self)]

    def hook(self, env):
        super().hook(env)
        self.spatial.append(snapshot(self))


def main():
    torch.set_num_threads(1)
    app.configure()
    root = app.ROOT
    out = root / 'report'
    out.mkdir(exist_ok=True)
    original_hash = digest(root / 'private/driver.pkl')
    d = cloudpickle.loads((root / 'private/driver.pkl').read_bytes())
    assert d.phase == 'complete' and len(d.finished) == 4
    assert {(e.seed, e.mode) for e in d.finished} == {(s, m) for s in app.SEEDS for m in app.MODES}
    cfg = json.loads((root / 'preregister.json').read_text())
    for name, h in cfg['source_sha256'].items():
        assert digest(Path(__file__).parent / name) == h, name
    assert digest(RUNTIME / 'manifest.json') == cfg['runtime_manifest_sha256']
    ckpath = train.REPO / cfg['source_checkpoint']
    assert digest(ckpath) == cfg['checkpoint_sha256']
    gate = model.Gate()
    gate.load_state_dict(torch.load(ckpath, map_location='cpu', weights_only=False)['model'])
    assert parameter_hash(gate) == parameter_hash(d.gate) == cfg['model_hash']
    assert parameter_hash(gate.policy) == cfg['policy_hash']
    driver = SimpleNamespace(gate=gate, updates=4)
    answers, ad = unique_jsonl(root / 'responses.jsonl', 'ticket')
    pubs, pd = unique_jsonl(root / 'public_prompts.jsonl', 'ticket')
    assert not ad and not pd and answers.keys() == pubs.keys()
    for ticket, p in pubs.items():
        assert p['context_sha256'] == train.sha({k: p[k] for k in ('protocol_version', 'frame')})
        assert answers[ticket]['context_sha256'] == p['context_sha256']
    low, high = actors()
    replays, rows, curves, events, requests, changes, regions, regional_curves = [], [], [], [], [], [], [], []
    for source in d.finished:
        e = ReplayEpisode(source.seed, source.mode, source.index, low, high)
        with tempfile.TemporaryDirectory() as tmp, patch.object(three, 'ROOT', Path(tmp)), patch.object(train, 'ROOT', Path(tmp)):
            (Path(tmp) / 'private').mkdir()
            while e.env.w.t < 600:
                e.advance(driver)
                if e.pending:
                    p = e.pending['public']
                    assert run.dumps(p) == run.dumps(pubs[p['ticket']]), p['ticket']
                    e.respond(answers[p['ticket']], driver)
            result = e.finish()
        for field in ['rows', 'validator_rows', 'request_log', 'reward_steps', 'execution_log']:
            assert getattr(e, field) == getattr(source, field), (e.key, field)
        assert e.fb.eval_steps == source.fb.eval_steps
        assert e.env.e.personnel_controller.events == source.env.e.personnel_controller.events
        assert np.array_equal(e.survey_seen, source.survey_seen)
        m = json.loads((root / 'private' / e.key / 'metrics.json').read_text())
        omit = {'seconds', 'timing'}
        assert {k: v for k, v in result.items() if k not in omit} == {k: v for k, v in m.items() if k not in omit}
        terminal_hash = audit.assert_equivalent(e, source)
        assert all(v['action'] == 1 for v in e.validator_rows)
        assert e.env.w._rng.getstate() == source.env.w._rng.getstate()
        assert audit.canonical(e.env.w._nprng.get_state()) == audit.canonical(source.env.w._nprng.get_state())
        assert e.env.rt.goals.rng.getstate() == source.env.rt.goals.rng.getstate()
        old = json.loads((OLD / 'private' / e.key / 'metrics.json').read_text())
        assert old['initial_state_sha256'] == m['initial_state_sha256']
        replays.append(dict(seed=e.seed, mode=e.mode, steps=600, exact=True, terminal_sha256=terminal_hash,
                            survey_seen_sha256=audit.canonical(e.survey_seen)['sha']))
        pc = Counter(x['event'] for x in e.env.e.personnel_controller.events)
        sc = Counter(x['status'] for x in e.request_log)
        delays = [q['private_sample']['delay'] for q in e.request_log]
        rows.append(dict(seed=e.seed, mode=e.mode, label=LABELS[e.mode], burned_cells=m['burned_cells'],
            initial_burn=m['initial_burn'], new_burned_cells=m['burned_cells']-m['initial_burn'],
            mean_exploration=m['mean_exploration'], mean_coverage=m['cov_mean'], fusion=m['fusion'],
            requests=m['requests'], adopted=m['adopted'], network_failures=sc['failure'],
            timeouts=sc['timeout'], horizon_censored=sc['terminal'], mean_sampled_delay=float(np.mean(delays)),
            min_sampled_delay=min(delays), max_sampled_delay=max(delays), p90_sampled_delay=float(np.percentile(delays, 90)),
            action_L=m['action_counts'][0], action_QH=m['action_counts'][1], action_QR=m['action_counts'][2],
            max_request_gap=max(b['snapshot_t']-a['snapshot_t'] for a, b in zip(e.request_log, e.request_log[1:])),
            coverage_fallback_events=pc['coverage_fallback'], receipt_route_trim_events=pc['receipt_route_trim'],
            receipt_safe_projection_events=pc['receipt_safe_projection'], completed_orders=pc['completed'],
            longest_disconnect=m['longest_disconnect'], depleted=m['depleted'], source=str(root / 'private' / e.key)))
        changes.append(dict(seed=e.seed, mode=e.mode, old_fire=old['burned_cells'], new_fire=m['burned_cells'],
            fire_change=m['burned_cells']-old['burned_cells'], old_coverage=old['cov_mean'], new_coverage=m['cov_mean'],
            coverage_change_pp=100*(m['cov_mean']-old['cov_mean']), old_exploration=old['mean_exploration'],
            new_exploration=m['mean_exploration'], exploration_change_pp=100*(m['mean_exploration']-old['mean_exploration'])))
        ce = cc = 0.
        for i, s in enumerate(e.fb.eval_steps, 1):
            ce += s['exploration']; cc += s['coverage']
            curves.append(dict(seed=e.seed, mode=e.mode, t=s['t'], burned=s['burned'], exploration=s['exploration'],
                coverage=s['coverage'], mean_exploration=ce/i, mean_coverage=cc/i))
        assert abs(ce/600-m['mean_exploration']) < 1e-10 and abs(cc/600-m['cov_mean']) < 1e-10
        for q in e.request_log:
            requests.append(dict(seed=e.seed, mode=e.mode, ticket=q['ticket'], snapshot_t=q['snapshot_t'],
                action=q['choice'], predicted_mean=q['prediction']['mean'], predicted_p90=q['prediction']['p90'],
                sampled_delay=q['private_sample']['delay'], sampled_failure=q['private_sample']['failure'],
                executed_wait=q['wait'], status=q['status'], adopted=q['adopted'], formal_steps=q['formal_steps']))
        for x in e.env.e.personnel_controller.events:
            events.append(dict(seed=e.seed, mode=e.mode, t=x['t'], person_id=x.get('person_id'),
                event=x['event'], detail=json.dumps(x, ensure_ascii=False)))
        for s in e.spatial:
            for r in s['regions']:
                regional_curves.append(dict(seed=e.seed, mode=e.mode, t=s['t'], region=r['region'],
                    affected=r['affected'], extinguished=r['extinguished']))
        for r in e.spatial[-1]['regions']:
            i = r['region']
            regions.append(dict(seed=e.seed, mode=e.mode, region=i, origin_x=r['origin'][0], origin_y=r['origin'][1],
                initial=e.spatial[0]['regions'][i]['affected'], final_affected=r['affected'],
                first_extinguished_step=next((s['t'] for s in e.spatial if s['regions'][i]['extinguished'] >
                    e.spatial[0]['regions'][i]['extinguished']), None)))
        run.atomic(out / f'{e.key}_spatial_trace.json', e.spatial)
        print(run.dumps(dict(replay_passed=len(replays), total=4, key=e.key)), flush=True)
    assert digest(root / 'private/driver.pkl') == original_hash
    assert digest(ckpath) == cfg['checkpoint_sha256'] and parameter_hash(gate) == cfg['model_hash']
    for seed in app.SEEDS:
        assert len({e.environment_initial_sha256 for e in d.finished if e.seed == seed}) == 1
    run.atomic(root / 'replay_audit.json', dict(passed=True, trajectories=replays, total_steps=2400,
        shared_initial_states=True, historical_initial_states_match=True, source_hashes_verified=True,
        public_hashes_verified=True, survey_history_verified=True, weights_unchanged=True, optimizer_steps=0,
        checkpoint_sha256=digest(ckpath), all_legal_successful_returns_accepted=True,
        answered_requests=len(answers), distinct_public_contexts=len({a['context_sha256'] for a in answers.values()})))
    pairs = []
    for seed in app.SEEDS:
        arms = {r['mode']: r for r in rows if r['seed'] == seed}
        p, b = arms['policy_eval'], arms['reference_eval']
        pairs.append(dict(seed=seed, always_fire=b['burned_cells'], gate_fire=p['burned_cells'],
            gate_minus_always=p['burned_cells']-b['burned_cells'],
            coverage_difference_pp=100*(p['mean_coverage']-b['mean_coverage']),
            exploration_difference_pp=100*(p['mean_exploration']-b['mean_exploration']),
            fusion_difference_pp=100*(p['fusion']-b['fusion'])))
    for name, data in [('comparison', rows), ('paired_differences', pairs), ('before_after', changes),
                       ('curves', curves), ('requests', requests), ('personnel_events', events),
                       ('regional_endpoints', regions), ('regional_curves', regional_curves),
                       ('receipt_repairs', [x for x in events if x['event'].startswith('receipt_')])]:
        csv_file(out / f'{name}.csv', data)
    summary = dict(seeds=app.SEEDS, trajectories=4, physical_steps=2400, new_training=False, optimizer_steps=0,
        paired_results=pairs, before_after=changes, replay_passed=4, all_results_retained=True,
        receipt_route_trims=sum(r['receipt_route_trim_events'] for r in rows),
        receipt_safe_projections=sum(r['receipt_safe_projection_events'] for r in rows),
        wins= sum(p['gate_minus_always'] < 0 for p in pairs), losses=sum(p['gate_minus_always'] > 0 for p in pairs),
        scope='Two known-failure development regressions; full planning package, not component causal attribution',
        over_80_percent_population_win_rate_established=False)
    run.atomic(out / 'summary.json', summary)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 3, figsize=(14.3, 7.5))
    for ri, seed in enumerate(app.SEEDS):
        for mode in app.MODES:
            cs = [r for r in curves if r['seed'] == seed and r['mode'] == mode]
            for ax, key in zip(axes[ri], ['burned', 'mean_exploration', 'mean_coverage']):
                ax.plot([r['t'] for r in cs], [r[key]*(1 if key == 'burned' else 100) for r in cs],
                    color=COLORS[mode], lw=2.2, ls='--' if mode == 'reference_eval' else '-', label=LABELS[mode])
        for ax, title in zip(axes[ri], ['Fire-affected cells', 'Mean exploration (%)', 'Mean coverage (%)']):
            ax.set(title=f'{seed} | {title}', xlabel='Simulation step', xlim=(0, 600)); ax.grid(alpha=.18)
        axes[ri, 1].set_ylim(0, 100); axes[ri, 2].set_ylim(0, 102)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(.5, .95), ncol=2, frameon=False)
    fig.suptitle('Shared planning-loop repair | Frozen gate, all-return acceptance', y=.995, fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, .91))
    for ext in ['png', 'pdf']: fig.savefig(out / f'paired_lines.{ext}', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, seed in zip(axes, app.SEEDS):
        for mode in app.MODES:
            cs = [r for r in curves if r['seed'] == seed and r['mode'] == mode]
            old_e = next(e for e in d.finished if e.seed == seed and e.mode == mode)
            old_cs = json.loads((OLD / 'private' / old_e.key / 'eval_steps.json').read_text())
            ax.plot([r['t'] for r in old_cs], [r['burned'] for r in old_cs], color=COLORS[mode],
                    alpha=.65, ls=':', label=LABELS[mode]+' / old')
            ax.plot([r['t'] for r in cs], [r['burned'] for r in cs], color=COLORS[mode],
                    lw=2.2, label=LABELS[mode]+' / repaired')
        ax.set(title=str(seed), xlabel='Simulation step', ylabel='Fire-affected cells', xlim=(0, 600)); ax.grid(alpha=.18)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .84))
    for ext in ['png', 'pdf']: fig.savefig(out / f'before_after_fire_lines.{ext}', dpi=180)
    plt.close(fig)
    table = '\n'.join(f"| {r['seed']} | {LABELS[r['mode']]} | {r['burned_cells']} | {r['mean_exploration']:.2%} | {r['mean_coverage']:.2%} | {r['fusion']:.2%} | {r['requests']} |" for r in rows)
    old_table = '\n'.join(f"| {r['seed']} | {LABELS[r['mode']]} | {r['old_fire']} → {r['new_fire']} | {r['fire_change']:+d} | {r['coverage_change_pp']:+.2f} |" for r in changes)
    (root / 'README.md').write_text(f'''# Shared planning-loop repair: two frozen-gate regressions

Both prespecified seeds ran to 600 physical steps in both arms. The same assistant generated full UAV and personnel plans from each request's own immutable public snapshot, including predicted variable latency, without consulting that branch's hidden fire grid or future delay sample. No gate training occurred. Every legal successful returned plan was accepted.

## Results

| Seed | Method | Fire-affected cells | Mean exploration | Mean coverage | Fusion | Requests |
|---|---|---:|---:|---:|---:|---:|
{table}

| Seed | Method | Old → repaired fire | Change | Coverage change (pp) |
|---|---|---:|---:|---:|
{old_table}

The gate's failure gap on 19200008 shrank from +42 to +7 cells; 19200009 changed from +1 to −27. Both arms improved fire area on both seeds, but coverage declined relative to the old experiments, particularly on 19200008. These are two known development failures, with one seeded gate trajectory each. They do not establish an 80% unseen-seed win rate, statistical significance, or a gate-only causal benefit.

Post-hoc regional accounting makes the improvement more concrete. On 19200008, the gate's southern first-extinguishing event moved from step 435 to 167 and southern fire-affected cells fell from 213 to 131. Its remaining +7-cell deficit consists of north +9, south −2 and west 0 relative to the repaired always-LLM arm. On 19200009, its middle first-extinguishing event moved from 316 to 192 and middle affected cells fell from 201 to 167; the repaired gate's −27-cell advantage consists of middle −22, southwest −3 and northeast −2. These are exhaustive geographic accounts, not isolated causal estimates of any one change. The old region definitions and measurements are preserved in `output/three_action_failure_diagnosis_20261118/regional_endpoints.csv`.

## Common changes and unchanged controls

- The same planning protocol in both arms adds 25-tile survey freshness/unknown-area feedback, observed-front personnel allocation, lower-bound arrival estimates, explicit inspection of mission progress, and forecast-delay-aware relay/charge handovers.
- The new personnel controller validates movement/retreat waypoints once at **actual local receipt** using only that person's private map and position. It trims an intermediate detour only if the shortcut is entirely known healthy and saves more than two cells; affected/unknown corridors block trimming. A burned waypoint's existing safe projection is made consistent with the completion target.
- This run recorded **{summary['receipt_route_trims']} route-trim events** and **{summary['receipt_safe_projections']} safe-projection events**. The latter path passed its unit check but was not exercised by these four rollouts. The 15 trim events are person-command events, not 15 independent experiments.
- Frozen checkpoint: `{cfg['source_checkpoint']}`; policy hash `{cfg['policy_hash']}`. Gate features and weights, local actor, allocator, fire physics, private-map communication, variable-delay model, 20-step plan execution, 5-step local action, 40-step timeout, and all-accept verifier were unchanged. This gate still decides at cycle boundaries, not every physical step.
- These improvements are a combined planning/execution package with manually adapted plans. They do not isolate survey, allocation, or waypoint repair effects. The gate receives its original features; the additional survey/allocation fields are for the planner. Request schedules and aircraft positions can yield different delay samples from the same unchanged latency law.
- Changes are isolated in `workspace_snapshot/experiments/joint_control/planning_loop.py`; historical runs and runtime source files were not overwritten. There was one canceled, unanswered setup before planning, preserved in `output/planning_loop_setup_unanswered_20261118` (zero answers and no evaluated episode outcomes).

## Remaining execution issues and next step

Coverage loss still cancels personnel missions and reconnection does not restore them automatically. Some issued plans therefore wait for local receipt, while other formerly active orders must be resent. The frozen low-level relay can also drift beyond the 12-cell communication boundary even with a relay task label, and completed scouts/fully charged aircraft can be reassigned during waiting. These unchanged mechanisms caused continuing command-delivery and coverage losses. Compact staging and verified relay handovers improved late-run coverage but did not remove earlier losses.

The result supports retaining this planning-loop repair as a development candidate. It is **not yet a fully validated joint fire-and-coverage improvement**: do not silently merge these two regressions into the old eight-seed table or claim the coverage issue is solved. Gate weights remain frozen pending review of this tradeoff. The next training change should evaluate L/QH/QR forks from the same actual state with a common continuation and sufficiently long fire/coverage credit horizon, not reuse a time-indexed reference trajectory as if it were a same-state advantage. Keep an explicit coverage guardrail and the same planner/acceptance rules in both arms; establish generalization on prespecified fresh seeds with all outcomes retained.

## Definitions, audit, and reproduction

Fire-affected cells is the existing cumulative `burned_cells` endpoint (includes active, burned-out and extinguished cells), not just burned-out cells. Mean coverage and mean exploration average all 600 post-step observations. Fusion = 0.5 × mean coverage + 0.5 × mean exploration. An empty public actionable-fire list does not imply a globally extinguished environment.

The five pre-run checks passed (three planning-loop tests plus two three-action tests). `replay_audit.json` exactly replays all four episodes: public contexts/answers, gate actions, rewards, every metric step, personnel events, final environment/RNG state, added survey history, source and checkpoint hashes. All four initial states match their respective historical seed/index. The immutable original driver was not changed by replay.

Use `report/requests.csv` for network failures versus horizon censoring: the final gate request on 19200009 reaches step 600 without execution and is **horizon-censored**, not a network failure, even though the legacy aggregate `failed` count includes it. Both 19200008 arms have one real network failure; neither 19200009 arm does.

Artifacts: `comparison.csv`, `before_after.csv`, `paired_differences.csv`, `curves.csv`, `requests.csv`, `personnel_events.csv`, `receipt_repairs.csv`; `paired_lines.png/.pdf` and `before_after_fire_lines.png/.pdf`. The regional and spatial traces were generated **only after all planning was finished**, for disjoint nearest-initial-fire accounting, not planner inputs or causal attribution.

```bash
.venv/bin/python -m workspace_snapshot.experiments.joint_control.planning_loop_report
```
''')
    files = [root/'README.md', root/'replay_audit.json', root/'preregister.json',
             *out.glob('*.csv'), *out.glob('*.png'), *out.glob('*.pdf'), out/'summary.json', Path(__file__)]
    run.atomic(out/'artifact_hashes.json', {str(p.relative_to(train.REPO)): digest(p) for p in files})
    print(run.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
