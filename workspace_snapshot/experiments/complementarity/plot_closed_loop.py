"""Validated line figures for archived and revised Codex decision loops."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEEDS = [19001000, 19001001, 19001002]
ARMS = ['RL', 'H3', 'Codex instant', 'Codex delay 10']
STYLES = {
    'RL': ('#3478B6', (0, (5, 2))),
    'H3': ('#23907D', (0, (1.5, 1.5))),
    'Codex instant': ('#DE7540', '-'),
    'Codex delay 10': ('#885DA8', (0, (6, 2, 1.5, 2))),
}

def read_jsonl(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt') as f:
        return [json.loads(line) for line in f if line.strip()]

def old_curve(trace, metric):
    steps = [s for r in read_jsonl(trace) for s in r['physical_steps']]
    t = np.array([s['t'] for s in steps])
    assert np.array_equal(t, np.arange(1, 601)), (trace, 'missing/duplicate steps')
    # L is actively burning, not cumulative affected area. Reconstruct the
    # latter from the unchanged reward coefficient and recorded final total.
    raw_inc = np.array([-s['reward']['burn'] / .020 for s in steps])
    inc = np.rint(raw_inc).astype(int)
    assert np.allclose(raw_inc, inc) and np.all(inc >= 0)
    initial_burned = int(metric['burned_cells'] - inc.sum())
    assert initial_burned >= 0
    burned = initial_burned + np.cumsum(inc)
    exploration = np.cumsum([s['X'] for s in steps]) / 10000
    coverage = np.array([s['C'] for s in steps])
    assert np.isclose(exploration[-1], metric['explored'])
    assert np.isclose(exploration.mean(), metric['explored_time_mean'])
    assert np.isclose(coverage.mean(), metric['cov_mean'])
    return pd.DataFrame(dict(t=t, burned=burned, exploration=exploration,
                             coverage=coverage)), initial_burned

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--old', type=Path, required=True)
    ap.add_argument('--new', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--audit', type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sources, curves, rows = [], [], []

    def add(seed, arm, version, metric, trace, direct=None):
        curve, initial = old_curve(trace, metric)
        if direct:
            observed = pd.DataFrame(read_jsonl(direct))
            for key in ['t', 'burned', 'exploration', 'coverage']:
                assert np.allclose(curve[key], observed[key]), (seed, arm, key)
        curve['exploration_mean_pct'] = curve.exploration.expanding().mean() * 100
        curve['coverage_mean_pct'] = curve.coverage.expanding().mean() * 100
        curve['seed'], curve['arm'], curve['version'] = seed, arm, version
        curves.append(curve)
        rows.append(dict(seed=seed, arm=arm, version=version,
            burned=int(curve.burned.iloc[-1]),
            exploration=curve.exploration_mean_pct.iloc[-1],
            coverage=curve.coverage_mean_pct.iloc[-1],
            fusion=.5*(curve.exploration_mean_pct.iloc[-1]+curve.coverage_mean_pct.iloc[-1]),
            final_explored_pct=curve.exploration.iloc[-1]*100,
            calls=metric.get('calls', 30 if metric.get('delay', 0)==0 else 20)))
        sources.append(dict(seed=seed, arm=arm, version=version, trace=str(trace.resolve()),
            sha256=hashlib.sha256(trace.read_bytes()).hexdigest(), initial_burned=initial))

    for kind, arm in [('mappo', 'RL'), ('h3', 'H3')]:
        for m in read_jsonl(args.old / 'baselines' / f'{kind}.jsonl'):
            if m['seed'] in SEEDS:
                add(m['seed'], arm, 'baseline', m,
                    args.old / 'baselines/traces' / f'{kind}_{m["seed"]}.jsonl.gz')
    for folder in ['codex', 'codex_additional']:
        for m in read_jsonl(args.old / folder / 'metrics.jsonl'):
            arm = 'Codex instant' if m['delay']==0 else 'Codex delay 10'
            add(m['seed'], arm, 'v1', m,
                args.old / folder / f'trace_{m["seed"]}_{m["delay"]}.jsonl.gz')
    new_metrics = read_jsonl(args.new / 'metrics.jsonl')
    assert len(new_metrics) == 4
    for m in new_metrics:
        assert m['t']==600 and m['calls']==(30 if m['delay']==0 else 20)
        arm = 'Codex instant' if m['delay']==0 else 'Codex delay 10'
        add(m['seed'], arm, 'v2', m,
            args.new / f'trace_{m["seed"]}_{m["delay"]}.jsonl.gz',
            args.new / f'eval_{m["seed"]}_{m["delay"]}.jsonl')
    decisions = read_jsonl(args.new / 'decisions.jsonl')
    assert len(decisions)==100
    for seed in SEEDS[1:]:
        for delay in [0, 10]:
            ds = [d for d in decisions if d['frame']['id']==f'{seed}/{delay}']
            assert [d['requested_t'] for d in ds] == list(range(0, 600, 20+delay))
            assert all(d['applied_t']==d['requested_t']+delay for d in ds)
    for p in read_jsonl(args.new / 'exact_prompts.jsonl'):
        assert hashlib.sha256(p['prompt'].encode()).hexdigest()==p['sha256']

    data, metrics = pd.concat(curves, ignore_index=True), pd.DataFrame(rows)
    data.to_csv(args.out / 'plot_data_all_steps.csv', index=False)
    metrics.to_csv(args.out / 'metrics_all_versions.csv', index=False)
    (args.out / 'plot_sources.json').write_text(json.dumps(sources, indent=2))
    selected = metrics[(metrics.version=='baseline') |
                       ((metrics.seed==SEEDS[0]) & (metrics.version=='v1')) |
                       (metrics.version=='v2')]
    selected.to_csv(args.out / 'comparison_metrics.csv', index=False)
    audit_note = ''
    if args.audit:
        affected = [r for r in json.loads(args.audit.read_text()) if r['dead_only_person_steps']]
        if affected:
            r = affected[0]
            audit_note = (f'Coverage includes depleted UAVs in the existing simulator: seed {r["seed"]}, delay {r["delay"]}: '
                f'{100*r["reported_coverage"]:.2f}% raw; {100*r["coverage_excluding_depleted"]:.2f}% excluding depleted links on the same trajectory.')
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11,
        'axes.titlesize':13, 'axes.labelsize':11, 'axes.spines.top':False,
        'axes.spines.right':False, 'axes.edgecolor':'#A5AFB8',
        'xtick.color':'#485463', 'ytick.color':'#485463', 'savefig.facecolor':'white'})
    columns = [('burned', 'Cumulative burned cells', 'Cells (lower is better)'),
               ('exploration_mean_pct', 'Average exploration', 'Running mean (%)'),
               ('coverage_mean_pct', 'Average communication coverage', 'Running mean (%)')]
    ymax = int(np.ceil(data.burned.max()/100)*100)
    fig, axes = plt.subplots(3, 3, figsize=(16, 11.8), sharex=True)
    for row, seed in enumerate(SEEDS):
        for col, (key, title, ylabel) in enumerate(columns):
            ax = axes[row, col]
            for arm in ARMS:
                version = 'baseline' if arm in ['RL', 'H3'] else ('v1' if row==0 else 'v2')
                d = data[(data.seed==seed)&(data.arm==arm)&(data.version==version)]
                color, ls = STYLES[arm]
                ax.plot(d.t, d[key], color=color, ls=ls, lw=2.1, label=arm)
            ax.set_xlim(0, 600); ax.set_ylim(0, ymax if col==0 else 100)
            ax.set_xticks([0, 100, 200, 300, 400, 500, 600])
            ax.grid(axis='y', alpha=.22); ax.set_axisbelow(True)
            if row==0: ax.set_title(title, pad=12, fontweight='bold')
            ax.set_ylabel(ylabel)
            if row==2: ax.set_xlabel('Simulation step')
        label = f'Seed {seed}\n' + ('Archived v1 case' if row==0 else 'Revised v2 loop')
        axes[row, 0].text(-.25, .5, label, transform=axes[row,0].transAxes,
                          va='center', ha='right', fontsize=12, fontweight='bold')
    fig.suptitle('Closed-loop planning: trajectories across three scenarios',
                 x=.55, y=.985, fontsize=19, fontweight='bold')
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.56,.954),
               ncol=4, frameon=False, handlelength=3.2, columnspacing=2.5)
    fig.subplots_adjust(left=.17, right=.98, bottom=.15, top=.89, hspace=.3, wspace=.23)
    fig.text(.17,.085,'Rates are time averages over steps 1–t; endpoints equal episode averages. Each curve is one 600-step rollout.\n'
             'Row 1 retains the archived Codex v1 case. Rows 2–3 use Codex v2 on development seeds; RL/H3 trajectories are reused.'
             + ('\n'+audit_note if audit_note else ''),
             fontsize=9.5, color='#536170', linespacing=1.5, va='top')
    fig.savefig(args.out / 'three_scenarios_3x3_lines.png', dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True)
    for row, seed in enumerate(SEEDS[1:]):
        for col, (key, title, ylabel) in enumerate(columns):
            ax=axes[row,col]
            for arm in ARMS[2:]:
                for version in ['v1','v2']:
                    d=data[(data.seed==seed)&(data.arm==arm)&(data.version==version)]
                    color=STYLES[arm][0]
                    ax.plot(d.t,d[key],color=color,ls='--' if version=='v1' else '-',
                        alpha=.6 if version=='v1' else 1, lw=1.8 if version=='v1' else 2.3,
                        label=f'{arm} · {version}')
            ax.set_xlim(0,600);ax.set_ylim(0,ymax if col==0 else 100)
            ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True)
            ax.set_ylabel(ylabel)
            if row==0:ax.set_title(title,pad=12,fontweight='bold')
            if row==1:ax.set_xlabel('Simulation step')
        axes[row,0].text(-.2,.5,f'Seed {seed}',transform=axes[row,0].transAxes,
            ha='right',va='center',fontsize=12,fontweight='bold')
    fig.suptitle('Before and after the closed-loop revision',x=.55,y=.985,fontsize=18,fontweight='bold')
    h,l=axes[0,0].get_legend_handles_labels()
    fig.legend(h,l,loc='upper center',bbox_to_anchor=(.56,.945),ncol=4,frameon=False,handlelength=3)
    fig.subplots_adjust(left=.16,right=.98,bottom=.17,top=.85,hspace=.3,wspace=.24)
    fig.text(.16,.09,'Same two development seeds; v1 = archived planner, v2 = revised feedback loop. One rollout per arm and version.\n'
             'This comparison evaluates a planning-system revision, not a newly trained model or held-out generalization.'
             + ('\n'+audit_note if audit_note else ''),fontsize=9.5,color='#536170',linespacing=1.4,va='top')
    fig.savefig(args.out/'before_after_2x3_lines.png',dpi=220);plt.close(fig)
    print(selected.to_string(index=False))
    print('VALIDATED: 100 decisions, four 600-step runs, delayed application times, prompt hashes, trace/direct agreement, metric endpoints.')

if __name__=='__main__':
    main()
