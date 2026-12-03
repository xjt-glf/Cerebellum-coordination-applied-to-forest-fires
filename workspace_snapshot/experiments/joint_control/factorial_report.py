"""Audit and export every preregistered frozen factorial trajectory."""
import csv
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import cloudpickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from . import audit, factorial, train
from ..mac_gate import run
from ..mac_gate.model import parameter_hash
from ..mac_gate.runtime import actors

LABELS = {'always_QH': 'Always request / hold plan',
          'always_QR': 'Always request / RL wait',
          'gate_QH': 'Frozen gate / hold plan',
          'gate_QR': 'Frozen gate / RL wait'}
COLORS = ['#bb5732', '#c99b23', '#176d9c', '#6c4da6']


def write_csv(path, rows):
    assert rows
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    torch.set_num_threads(1)
    root = factorial.ROOT; out = root/'report'; out.mkdir(exist_ok=True)
    d = cloudpickle.loads((root/'private/driver.pkl').read_bytes())
    expected = {(s, v) for s in factorial.SEEDS for v in factorial.VARIANTS}
    episodes = sorted(d.finished, key=lambda e: (factorial.SEEDS.index(e.seed), factorial.VARIANTS.index(e.variant)))
    assert len(episodes) == len(expected) == 16
    assert {(e.seed, e.variant) for e in episodes} == expected
    assert all(e.done and e.env.w.t == 600 for e in episodes)
    prereg = json.loads((root/'preregister.json').read_text())
    for name, digest in prereg['source_sha256'].items():
        assert hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() == digest, name
    answers = {a['ticket']: a for a in map(json.loads, (root/'responses.jsonl').read_text().splitlines())}
    pubs = {p['ticket']: p for p in map(json.loads, (root/'public_prompts.jsonl').read_text().splitlines())}
    assert answers.keys() == pubs.keys()
    for ticket, p in pubs.items():
        assert p['context_sha256'] == train.sha({k: p[k] for k in ('protocol_version', 'frame')})
        assert answers[ticket]['context_sha256'] == p['context_sha256']
    low, high = actors(); replay_records = []
    for original in episodes:
        e = factorial.Episode(original.seed, original.variant, original.index, low, high)
        with tempfile.TemporaryDirectory() as tmp, patch.object(train, 'ROOT', Path(tmp)):
            while e.env.w.t < 600:
                e.advance(d)
                if e.pending:
                    pub = e.pending['public']
                    # JSON storage normalizes runtime coordinate tuples to lists.
                    assert run.dumps(pub) == run.dumps(pubs[pub['ticket']]), pub['ticket']
                    e.respond(answers[pub['ticket']], d)
            e.close_validator(terminal=True)
        for field in ['rows', 'validator_rows', 'request_log', 'reward_steps', 'execution_log', 'interventions']:
            assert getattr(e, field) == getattr(original, field), (e.key, field)
        assert e.fb.eval_steps == original.fb.eval_steps
        assert e.env.e.personnel_controller.events == original.env.e.personnel_controller.events
        assert all(v['action'] == 1 for v in e.validator_rows)
        digest = audit.assert_equivalent(e, original)
        replay_records.append(dict(seed=e.seed, variant=e.variant, exact=True, steps=600, terminal_sha256=digest))
        e.env.close()
        print(run.dumps(dict(replay_passed=len(replay_records), total=16, seed=e.seed, variant=e.variant)), flush=True)
    for kind, want in d.hashes.items():
        assert parameter_hash(getattr(d, kind)) == want
    run.atomic(root/'replay_audit.json', dict(passed=True, trajectories=replay_records,
        weights_unchanged=True, all_legal_successful_returns_accepted=True,
        public_snapshot_hashes_verified=True, source_hashes_unchanged=True))

    rows=[]; curves=[]; requests=[]; gaps=[]; events=[]; pair_rows=[]
    for e in episodes:
        p = root/'private'/e.key
        m = json.loads((p/'metrics.json').read_text())
        qs = e.request_log; vs = e.validator_rows
        ss = e.fb.eval_steps
        counts = Counter(x['event'] for x in e.env.e.personnel_controller.events)
        delays = [q['private_sample']['delay'] for q in qs]
        adopts = [v['t'] for v in vs if v['action']]
        request_gaps = [b['snapshot_t']-a['snapshot_t'] for a,b in zip(qs,qs[1:])]
        # Include episode boundaries separately: these are time without a new
        # adoption, not the inter-request gap statistic.
        adoption_gaps = np.diff([0, *adopts, 600])
        rows.append(dict(seed=e.seed, cohort='regression' if e.seed == factorial.SEEDS[0] else 'development',
            variant=e.variant, burned_cells=m['burned_cells'], initial_burn=m['initial_burn'],
            new_burned_cells=m['burned_cells']-m['initial_burn'], burning_at_600=m['burning_cells'],
            mean_exploration=m['mean_exploration'], mean_coverage=m['cov_mean'], fusion=m['fusion'],
            requests=m['requests'], adopted=m['adopted'], rejected=m['rejected'], failed_or_horizon_limited=m['failed'],
            first_adoption=adopts[0] if adopts else '', max_request_gap=max(request_gaps, default=0),
            max_time_without_adoption=int(max(adoption_gaps)),
            mean_sampled_delay=float(np.mean(delays)), p90_sampled_delay=float(np.percentile(delays,90)),
            min_sampled_delay=min(delays), max_sampled_delay=max(delays),
            mean_executed_wait=float(np.mean([q['wait'] for q in qs])),
            depleted=m['depleted'], longest_disconnect=m['longest_disconnect'],
            coverage_fallback_events=counts['coverage_fallback'], completed_orders=counts['completed'],
            automatic_release_events=counts['automatic_release'], no_progress_events=counts['no_progress'],
            source=str(p.relative_to(train.REPO))))
        ce=cc=0.
        for i,s in enumerate(ss,1):
            ce+=s['exploration']; cc+=s['coverage']
            curves.append(dict(seed=e.seed,variant=e.variant,t=s['t'],burned=s['burned'],
                exploration=s['exploration'],coverage=s['coverage'],mean_exploration=ce/i,mean_coverage=cc/i))
        assert abs(ce/600-m['mean_exploration']) < 1e-10
        assert abs(cc/600-m['cov_mean']) < 1e-10
        for q in qs:
            f=pubs[q['ticket']]['frame']
            requests.append(dict(seed=e.seed,variant=e.variant,ticket=q['ticket'],snapshot_t=q['snapshot_t'],
                predicted_mean=q['prediction']['mean'],predicted_p90=q['prediction']['p90'],
                sampled_delay=q['private_sample']['delay'],executed_wait=q['wait'],status=q['status'],
                adopted=q['adopted'],formal_steps=q['formal_steps'],
                known_active_cells=sum(c[2] for c in f['F']),coverage=f['progress'][3],
                stale_people=sum(p[4]>20 for p in f['P'])))
        for a,b in zip(qs,qs[1:]):
            va=next((v for v in vs if v['request_t']==a['snapshot_t']),None)
            f=va['arrival_frame'] if va else pubs[a['ticket']]['frame']
            gaps.append(dict(seed=e.seed,variant=e.variant,request_t=a['snapshot_t'],
                next_request_t=b['snapshot_t'],gap=b['snapshot_t']-a['snapshot_t'],
                previous_cycle_end=a['end'],free_steps_before_next=b['snapshot_t']-a['end'],
                known_fire_at_previous_arrival=sum(c[2] for c in f['F']),
                coverage_at_previous_arrival=f['progress'][3],
                previous_adopted=a['adopted']))
        for x in e.env.e.personnel_controller.events:
            events.append(dict(seed=e.seed,variant=e.variant,t=x['t'],person_id=x.get('person_id'),
                event=x['event'],reason=x.get('reason',''),detail=json.dumps(x,ensure_ascii=False)))
    for seed in factorial.SEEDS:
        ms={r['variant']:r for r in rows if r['seed']==seed}
        a,b,c,dv=[ms[v]['burned_cells'] for v in factorial.VARIANTS]
        es={e.variant:e for e in episodes if e.seed==seed}
        pair_rows.append(dict(seed=seed,always_QR_minus_QH=b-a,gate_QR_minus_QH=dv-c,
            gate_minus_always_at_QH=c-a,gate_minus_always_at_QR=dv-b,
            waiting_by_request_interaction=(dv-c)-(b-a),
            gate_wait_variants_identical_fire_curve=all(x['burned']==y['burned'] for x,y in zip(es['gate_QH'].fb.eval_steps,es['gate_QR'].fb.eval_steps)),
            always_wait_variants_identical_fire_curve=all(x['burned']==y['burned'] for x,y in zip(es['always_QH'].fb.eval_steps,es['always_QR'].fb.eval_steps))))
    for name, records in [('comparison',rows),('curves',curves),('requests',requests),('request_gaps',gaps),('personnel_events',events),('paired_differences',pair_rows)]:
        write_csv(out/(name+'.csv'), records)

    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
    for seeds, filename, subtitle in [(factorial.SEEDS[1:],'development_lines','Three prespecified development scenes'),
                                     (factorial.SEEDS[:1],'regression_lines','Previously failed regression scene')]:
        fig, axs=plt.subplots(len(seeds),3,figsize=(14,3.35*len(seeds)+.6),squeeze=False)
        for ri,seed in enumerate(seeds):
            for vi,variant in enumerate(factorial.VARIANTS):
                cs=[c for c in curves if c['seed']==seed and c['variant']==variant]
                for ax, key in zip(axs[ri],['burned','mean_exploration','mean_coverage']):
                    ax.plot([c['t'] for c in cs],[c[key]*(1 if key=='burned' else 100) for c in cs],
                            color=COLORS[vi],ls='--' if variant.endswith('QR') else '-',
                            lw=1.8 if variant.endswith('QR') else 2.2,label=LABELS[variant])
            for ax,title in zip(axs[ri],['Cumulative fire-affected cells','Mean exploration (%)','Mean coverage (%)']):
                ax.set_title(f'Seed {seed} | {title}',fontsize=10);ax.set_xlim(0,600)
                ax.set_xlabel('Simulation step');ax.grid(alpha=.18)
            axs[ri,1].set_ylim(0,100);axs[ri,2].set_ylim(0,102)
        handles, labels=axs[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.965),ncol=4,fontsize=9,frameon=False)
        fig.suptitle(f'{subtitle} | Frozen weights, all legal successful returns accepted',fontsize=12,y=.995)
        fig.tight_layout(rect=(0,0,1,.92 if len(seeds)==1 else .94))
        fig.savefig(out/(filename+'.png'),dpi=180);fig.savefig(out/(filename+'.pdf'));plt.close(fig)
    dev=[r for r in rows if r['cohort']=='development']
    summary={v:dict(mean_burned=float(np.mean([r['burned_cells'] for r in dev if r['variant']==v])),
                    mean_coverage=float(np.mean([r['mean_coverage'] for r in dev if r['variant']==v])),
                    mean_exploration=float(np.mean([r['mean_exploration'] for r in dev if r['variant']==v]))) for v in factorial.VARIANTS}
    run.atomic(out/'summary.json',dict(development=summary,paired_differences=pair_rows,
        total_trajectories=16,simulation_steps=9600,new_training=False,
        caveats=['Development diagnostics, not final win-rate evidence',
                 'Dynamic environment RNG is action-dependent, not an exogenous common event tape',
                 'Same frozen weights do not imply same gate requests after state divergence',
                 'Manual assistant plans adapt separately; closed-loop comparisons include planner adaptation',
                 'Equal outcomes or shared curves are not independent repeated evidence']))
    files=[root/'preregister.json',root/'replay_audit.json',root/'responses.jsonl',root/'public_prompts.jsonl',root/'planner_protocol.txt']
    files+=list(Path(__file__).parent.glob('*factorial*.py'))
    files+=list(out.glob('*.csv'))
    files+=list(out.glob('*_lines.png'))+list(out.glob('*_lines.pdf'))
    if (root/'README.md').exists():files.append(root/'README.md')
    run.atomic(out/'artifact_hashes.json',{str(p.relative_to(train.REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    print(run.dumps(dict(audit_passed=True,summary=summary,paired_differences=pair_rows)),flush=True)


if __name__=='__main__':
    main()
