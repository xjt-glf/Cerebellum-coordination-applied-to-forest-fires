"""Exact replay and complete four-arm follow-up export; no model updates."""
import hashlib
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

from . import audit, four_arm as app, three_action as three, three_action_model as model, train
from .three_action_report import csv_file, digest, unique_jsonl
from ..mac_gate import run
from ..mac_gate.model import parameter_hash
from ..mac_gate.runtime import actors, RUNTIME

LABELS={'rl_eval':'RL','h3_eval':'H3','reference_eval':'Always LLM / hold plan','policy_eval':'Three-action PPO'}
COLORS={'rl_eval':'#6c7483','h3_eval':'#a48b3b','reference_eval':'#ca633a','policy_eval':'#137b93'}


def main():
    torch.set_num_threads(1);app.configure();root=app.ROOT
    out=root/'report';out.mkdir(exist_ok=True)
    d=cloudpickle.loads((root/'private/driver.pkl').read_bytes())
    assert d.phase=='complete' and len(d.finished)==20
    episodes=d.finished
    assert {(e.seed,e.mode) for e in episodes}=={(s,m) for s in app.SEEDS for m in app.MODES}
    assert all(e.done and e.env.w.t==600 for e in episodes)
    config=json.loads((root/'preregister.json').read_text())
    assert config['seeds']==app.SEEDS and config['modes']==app.MODES
    for name,h in config['source_sha256'].items():assert digest(Path(__file__).parent/name)==h,name
    assert digest(RUNTIME/'manifest.json')==config['runtime_manifest_sha256']
    checkpoint=train.REPO/config['source_checkpoint']
    assert digest(checkpoint)==config['checkpoint_sha256']
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    gate=model.Gate();gate.load_state_dict(ck['model'])
    assert parameter_hash(gate)==parameter_hash(d.gate)==config['model_hash']
    assert parameter_hash(gate.policy)==config['policy_hash']
    driver=SimpleNamespace(gate=gate,updates=4)
    answers,ad=unique_jsonl(root/'responses.jsonl','ticket')
    pubs,pd=unique_jsonl(root/'public_prompts.jsonl','ticket')
    assert not ad and not pd and answers.keys()==pubs.keys()
    for ticket,p in pubs.items():
        assert p['context_sha256']==train.sha({k:p[k] for k in ('protocol_version','frame')})
        assert answers[ticket]['context_sha256']==p['context_sha256']
    low,high=actors();replays=[]
    for original in episodes:
        e=app.Episode(original.seed,original.mode,original.index,low,high)
        with tempfile.TemporaryDirectory() as tmp,patch.object(three,'ROOT',Path(tmp)),patch.object(train,'ROOT',Path(tmp)):
            (Path(tmp)/'private').mkdir()
            while e.env.w.t<600:
                e.advance(driver)
                if e.pending:
                    p=e.pending['public']
                    assert run.dumps(p)==run.dumps(pubs[p['ticket']]),p['ticket']
                    e.respond(answers[p['ticket']],driver)
            m=e.finish()
        for field in ['rows','validator_rows','request_log','reward_steps','execution_log']:
            assert getattr(e,field)==getattr(original,field),(e.key,field)
        assert e.fb.eval_steps==original.fb.eval_steps
        assert e.env.e.personnel_controller.events==original.env.e.personnel_controller.events
        original_m=json.loads((root/'private'/e.key/'metrics.json').read_text())
        assert {k:v for k,v in m.items() if k not in ['seconds','timing']}=={k:v for k,v in original_m.items() if k not in ['seconds','timing']}
        h=audit.assert_equivalent(e,original)
        assert all(r['action']==1 for r in e.validator_rows)
        assert e.env.w._rng.getstate()==original.env.w._rng.getstate()
        assert audit.canonical(e.env.w._nprng.get_state())==audit.canonical(original.env.w._nprng.get_state())
        assert e.env.rt.goals.rng.getstate()==original.env.rt.goals.rng.getstate()
        replays.append(dict(seed=e.seed,mode=e.mode,key=e.key,steps=600,terminal_sha256=h,exact=True,rng_checks=e.rng_checks))
        print(run.dumps(dict(replay_passed=len(replays),total=20,key=e.key)),flush=True)
    for seed in app.SEEDS:
        assert len({e.environment_initial_sha256 for e in episodes if e.seed==seed})==1
    run.atomic(root/'replay_audit.json',dict(passed=True,trajectories=replays,total_steps=12000,
        shared_initial_states=True,source_hashes_verified=True,public_hashes_verified=True,
        checkpoint_sha256=digest(checkpoint),weights_unchanged=True,optimizer_steps=0,
        all_legal_successful_returns_accepted=True,answered_requests=len(answers),
        distinct_public_contexts=len({x['context_sha256'] for x in answers.values()})))

    rows=[];curves=[];requests=[];gaps=[];events=[];decisions=[]
    for e in episodes:
        m=json.loads((root/'private'/e.key/'metrics.json').read_text());qs=e.request_log
        delays=[q['private_sample']['delay'] for q in qs];sc=Counter(q['status'] for q in qs)
        pc=Counter(x['event'] for x in e.env.e.personnel_controller.events)
        rows.append(dict(seed=e.seed,mode=e.mode,label=LABELS[e.mode],burned_cells=m['burned_cells'],initial_burn=m['initial_burn'],
            new_burned_cells=m['burned_cells']-m['initial_burn'],mean_exploration=m['mean_exploration'],mean_coverage=m['cov_mean'],fusion=m['fusion'],
            requests=m['requests'],adopted=m['adopted'],network_failures=sc['failure'],timeouts=sc['timeout'],horizon_censored=sc['terminal'],
            mean_sampled_delay=float(np.mean(delays)) if delays else '',p90_sampled_delay=float(np.percentile(delays,90)) if delays else '',
            min_sampled_delay=min(delays) if delays else '',max_sampled_delay=max(delays) if delays else '',
            max_request_gap=max([b['snapshot_t']-a['snapshot_t'] for a,b in zip(qs,qs[1:])],default=0),
            action_L=m['action_counts'][0],action_QH=m['action_counts'][1],action_QR=m['action_counts'][2],
            depleted=m['depleted'],longest_disconnect=m['longest_disconnect'],coverage_fallback_events=pc['coverage_fallback'],
            completed_orders=pc['completed'],progress_stalled_events=pc['progress_stalled'],
            ppo_reward_formula_return=m['reward'],source=str((root/'private'/e.key).relative_to(train.REPO))))
        ce=cc=0.
        for i,s in enumerate(e.fb.eval_steps,1):
            ce+=s['exploration'];cc+=s['coverage']
            curves.append(dict(seed=e.seed,mode=e.mode,t=s['t'],burned=s['burned'],exploration=s['exploration'],coverage=s['coverage'],mean_exploration=ce/i,mean_coverage=cc/i))
        assert abs(ce/600-m['mean_exploration'])<1e-10 and abs(cc/600-m['cov_mean'])<1e-10
        for q in qs:
            requests.append(dict(seed=e.seed,mode=e.mode,ticket=q['ticket'],snapshot_t=q['snapshot_t'],choice=q['choice'],
                predicted_mean=q['prediction']['mean'],predicted_p90=q['prediction']['p90'],sampled_delay=q['private_sample']['delay'],
                sampled_failure=q['private_sample']['failure'],executed_wait=q['wait'],status=q['status'],adopted=q['adopted'],formal_steps=q['formal_steps']))
        for a,b in zip(qs,qs[1:]):
            gaps.append(dict(seed=e.seed,mode=e.mode,t=a['snapshot_t'],next_t=b['snapshot_t'],gap=b['snapshot_t']-a['snapshot_t'],free_steps=b['snapshot_t']-a['end']))
        for x in e.env.e.personnel_controller.events:
            events.append(dict(seed=e.seed,mode=e.mode,t=x['t'],person_id=x.get('person_id'),event=x['event'],reason=x.get('reason',''),detail=json.dumps(x,ensure_ascii=False)))
        for r in e.rows:
            decisions.append(dict(seed=e.seed,mode=e.mode,t=r['t'],action=model.ACTIONS[r['action']],
                probability_L=r['probabilities'][0],probability_QH=r['probabilities'][1],probability_QR=r['probabilities'][2],
                duration=r['duration'],reward=r['reward'],policy_hash=r['policy_hash']))
    paired=[]
    for seed in app.SEEDS:
        arms={r['mode']:r for r in rows if r['seed']==seed};p=arms['policy_eval'];b=arms['reference_eval']
        paired.append(dict(seed=seed,rl_burned=arms['rl_eval']['burned_cells'],h3_burned=arms['h3_eval']['burned_cells'],
            always_burned=b['burned_cells'],gate_burned=p['burned_cells'],gate_minus_always=p['burned_cells']-b['burned_cells'],
            gate_fire_change_pct=100*(p['burned_cells']/b['burned_cells']-1),coverage_difference_pp=100*(p['mean_coverage']-b['mean_coverage']),
            exploration_difference_pp=100*(p['mean_exploration']-b['mean_exploration']),fusion_difference_pp=100*(p['fusion']-b['fusion']),
            request_difference=p['requests']-b['requests'],strictly_beats_all_three=all(p['burned_cells']<arms[m]['burned_cells'] for m in app.MODES if m!='policy_eval')))
    for name,data in [('comparison',rows),('paired_differences',paired),('curves',curves),('requests',requests),('request_gaps',gaps),('personnel_events',events),('gate_decisions',decisions)]:
        csv_file(out/f'{name}.csv',data)
    means={mode:{k:float(np.mean([r[k] for r in rows if r['mode']==mode])) for k in ['burned_cells','mean_exploration','mean_coverage','fusion','requests','depleted']} for mode in app.MODES}
    summary=dict(seeds=app.SEEDS,trajectories=20,steps=12000,new_training=False,optimizer_steps=0,
        wins_vs_always=sum(p['gate_minus_always']<0 for p in paired),ties_vs_always=sum(p['gate_minus_always']==0 for p in paired),
        losses_vs_always=sum(p['gate_minus_always']>0 for p in paired),strict_wins_vs_all_three=sum(p['strictly_beats_all_three'] for p in paired),
        means=means,paired_results=paired,replay_passed=20,all_results_retained=True,
        sealed_final_test=False,over_80_percent_population_win_rate_established=False)
    run.atomic(out/'summary.json',summary)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(5,3,figsize=(14.5,15.2))
    for ri,seed in enumerate(app.SEEDS):
        for mode in app.MODES:
            cs=sorted([r for r in curves if r['seed']==seed and r['mode']==mode],key=lambda r:r['t'])
            for ax,key in zip(axs[ri],['burned','mean_exploration','mean_coverage']):
                ax.plot([r['t'] for r in cs],[r[key]*(1 if key=='burned' else 100) for r in cs],
                    color=COLORS[mode],lw=2 if mode=='policy_eval' else 1.6,ls='--' if mode=='reference_eval' else '-',label=LABELS[mode])
        for ax,title in zip(axs[ri],['Fire-affected cells','Mean exploration (%)','Mean coverage (%)']):
            ax.set_title(f'{seed} | {title}');ax.set_xlim(0,600);ax.set_xlabel('Simulation step');ax.grid(alpha=.18)
        axs[ri,1].set_ylim(0,100);axs[ri,2].set_ylim(0,102)
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.975),ncol=4,frameon=False)
    fig.suptitle('Five prespecified scenes | Frozen four-arm comparison',fontsize=15,y=.995)
    fig.tight_layout(rect=(0,0,1,.95));fig.savefig(out/'five_scene_lines.png',dpi=180);fig.savefig(out/'five_scene_lines.pdf');plt.close(fig)
    # Equal-weight scene means; bands show scene dispersion, not confidence intervals.
    fig,axs=plt.subplots(1,3,figsize=(14,4.2))
    for mode in app.MODES:
        for ax,key in zip(axs,['burned','mean_exploration','mean_coverage']):
            ys=np.asarray([[r[key] for r in curves if r['seed']==s and r['mode']==mode] for s in app.SEEDS])
            if key!='burned':ys*=100
            mean=ys.mean(0);sd=ys.std(0);t=np.arange(1,601)
            ax.plot(t,mean,color=COLORS[mode],label=LABELS[mode],lw=2,ls='--' if mode=='reference_eval' else '-')
            ax.fill_between(t,mean-sd,mean+sd,color=COLORS[mode],alpha=.07)
    for ax,title in zip(axs,['Fire-affected cells','Mean exploration (%)','Mean coverage (%)']):
        ax.set(title=title,xlabel='Simulation step',xlim=(0,600));ax.grid(alpha=.18)
    axs[1].set_ylim(0,100);axs[2].set_ylim(0,102)
    handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=4,frameon=False)
    fig.tight_layout(rect=(0,0,1,.91));fig.savefig(out/'mean_lines.png',dpi=180);fig.savefig(out/'mean_lines.pdf');plt.close(fig)
    table='\n'.join(f"| {p['seed']} | {p['rl_burned']} | {p['h3_burned']} | {p['always_burned']} | {p['gate_burned']} | {p['gate_minus_always']:+d} |" for p in paired)
    mean_table='\n'.join(f"| {LABELS[m]} | {means[m]['burned_cells']:.2f} | {means[m]['mean_coverage']:.2%} | {means[m]['mean_exploration']:.2%} | {means[m]['fusion']:.2%} | {means[m]['requests']:.2f} |" for m in app.MODES)
    (root/'README.md').write_text(f'''# Frozen three-action PPO: five-scene four-arm follow-up

All five seeds were fixed before rollout. All 20 trajectories ran for 600 physical steps (12,000 total); every result is retained. There was no new training, no optimizer, no checkpoint selection, and no environment change in this follow-up. The verifier accepts all legal successful returned plans, so this is a **three-action gate comparison**, not a learned gate-plus-verifier result.

## Results

| Seed | RL | H3 | Always LLM | Three-action PPO | PPO minus always |
|---|---:|---:|---:|---:|---:|
{table}

PPO versus always-LLM: {summary['wins_vs_always']} wins, {summary['ties_vs_always']} ties, {summary['losses_vs_always']} losses on final fire-affected cells. Strictly lower than all three comparators on {summary['strict_wins_vs_all_three']}/5 scenes. These are five development seeds with one seeded policy sample per scene, not a sealed final test or proof of a population win rate above 80%.

| Controller | Mean fire cells | Mean coverage | Mean exploration | Fusion | Mean requests |
|---|---:|---:|---:|---:|---:|
{mean_table}

Read coverage, exploration and fusion alongside fire area. Fusion is 0.5 × average coverage + 0.5 × average exploration. A smaller final fire area can coexist with slower extinction of an isolated residual pocket; the time when the public active-fire list becomes empty is not the same endpoint. “No public active fire” also does not imply a globally fire-free map.

## Protocol

- Seeds: {', '.join(map(str,app.SEEDS))}. Seed 19200005, which had only a canceled step-zero initialization in the previous pilot, was not reused.
- Frozen source: `{config['source_checkpoint']}`. Policy hash: `{config['policy_hash']}`.
- RL and H3 both assign UAV task labels through the same existing target resolver and frozen low-level actor; personnel move autonomously from their private maps. They do not receive handcrafted LLM personnel commands.
- Both LLM arms receive equal planning effort from the same assistant, using only their own immutable public snapshot, predicted variable delay and delivered telemetry. Plans include UAV tasks/targets and personnel missions. No scripted surrogate brain, true-fire planning input, future sampled delay, or outcome-based seed removal is used.
- The reference always requests and holds valid old commitments while waiting (cold start uses RL). The PPO gate samples L/QH/QR from its frozen distribution. L runs protected local RL for 5 steps; QH holds valid old commitments during a request; QR uses the common protected RL waiting executor. Successful returned plans execute for up to 20 steps, timeout 40.
- Pure RL/H3 recompute assignments every 5 steps, matching the local decision interval, with the shared charge-continuation protection. The gate is a cycle-boundary controller, not a per-physical-step preemptive gate.
- The environment, personnel private-map communication, energy rules and low-level actor are identical across arms. Initial state hashes match within every seed. The existing shared low-level observation design is unchanged; public-information claims here specifically concern high-level gate/planner inputs.
- Latency uses the unchanged synthetic distance/network/server model and a seed/time/gateway keyed private sample. Different schedules can encounter different delays. Public forecasts never contain the future private request sample.
- The gate and manual plans adapt separately after trajectories diverge. This evaluates complete closed-loop systems, rather than isolating a gate effect from all planner variation.

## Audit and artifacts

`replay_audit.json` verifies all 20 trajectories from the frozen checkpoint and recorded plans: public hashes, actions/probabilities, every metric/reward step, personnel events, final state/RNG, source hashes, and unchanged weights. Horizon-censored requests are separated from network failures and timeouts in `report/requests.csv` and `report/comparison.csv`. Baseline L counts denote fixed local decisions, not sampled gate decisions.

- `report/comparison.csv`: all 20 final results, delay statistics, task/coverage diagnostics.
- `report/paired_differences.csv`: all five seed comparisons.
- `report/five_scene_lines.png` / `.pdf`: five rows × three metrics, four lines per panel.
- `report/mean_lines.png` / `.pdf`: equal-weight scene means; shading is ±1 population standard deviation across these five scenes, **not a confidence interval**.
- `report/curves.csv`, `requests.csv`, `request_gaps.csv`, `gate_decisions.csv`, `personnel_events.csv`: inspectable evidence.
- `private/<episode>/`: original 600-step traces, metrics and execution records.
- `public_prompts.jsonl`, `responses.jsonl`: immutable public inputs and assistant plans; exact full-context repeats may reuse the same answer.

Reproduce the replay/export without training or obtaining new plans:

```bash
.venv/bin/python -m workspace_snapshot.experiments.joint_control.four_arm_report
```

The earlier three-pair trained pilot and its 22-trajectory audit remain separate in `output/three_action_gate_20261117`.
''')
    files=[root/'README.md',root/'preregister.json',root/'replay_audit.json',*out.glob('*.csv'),*out.glob('*.png'),*out.glob('*.pdf'),Path(__file__)]
    run.atomic(out/'artifact_hashes.json',{str(p.relative_to(train.REPO)):digest(p) for p in files})
    print(run.dumps(summary),flush=True)


if __name__=='__main__':main()
