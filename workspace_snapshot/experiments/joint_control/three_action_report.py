"""Replay frozen three-action trajectories and export the complete pilot."""
import csv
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

from . import audit, three_action as experiment, three_action_model as model, train
from ..mac_gate import run
from ..mac_gate.model import parameter_hash
from ..mac_gate.runtime import actors


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_file(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def unique_jsonl(path, key, ignore=()):
    records = {}; duplicate_keys = []
    for item in map(json.loads, path.read_text().splitlines()):
        k = item[key]
        if k in records:
            a = {x: y for x, y in item.items() if x not in ignore}
            b = {x: y for x, y in records[k].items() if x not in ignore}
            assert a == b, ('Conflicting duplicate', path, k)
            duplicate_keys.append(k)
        else:
            records[k] = item
    return records, duplicate_keys


def main():
    torch.set_num_threads(1)
    root = experiment.ROOT
    out = root/'report'; out.mkdir(exist_ok=True)
    d = cloudpickle.loads((root/'private/driver.pkl').read_bytes())
    assert d.phase == 'complete' and len(d.finished) == 22
    episodes = d.finished
    assert len({e.key for e in episodes}) == 22
    expected = {(s, m) for s in experiment.TRAIN for m in ['policy_train', 'reference_train']}
    expected |= {(s, m) for s in experiment.EVAL for m in ['policy_eval', 'reference_eval']}
    assert {(e.seed, e.mode) for e in episodes} == expected
    assert all(e.done and e.env.w.t == 600 for e in episodes)
    prereg = json.loads((root/'preregister.json').read_text())
    fix = json.loads((root/'recovery/dtype_fix.json').read_text())
    amendment = json.loads((root/'evaluation_amendment.json').read_text())
    cancel = json.loads((root/'recovery/canceled_unstarted_eval.json').read_text())
    sources = {}
    for name, before in prereg['source_sha256'].items():
        actual = digest(Path(__file__).parent/name)
        allowed = before
        if name == 'three_action_model.py':
            assert before == fix['before_source_sha256']; allowed = fix['after_source_sha256']
        if name == 'three_action.py':
            assert before == amendment['source_sha256_before']; allowed = amendment['source_sha256_after']
        assert actual == allowed, name
        sources[name] = dict(original=before, audited=actual, amended=before != actual)
    assert digest(root/'frozen.pt') == amendment['frozen_checkpoint_sha256'] == cancel['frozen_checkpoint_sha256']
    answers, answer_duplicates = unique_jsonl(root/'responses.jsonl', 'ticket')
    pubs, pub_duplicates = unique_jsonl(root/'public_prompts.jsonl', 'ticket')
    logged_metrics, metric_duplicates = unique_jsonl(root/'private/metrics.jsonl', 'key', ('seconds', 'timing'))
    assert set(logged_metrics) == {e.key for e in episodes}
    assert set(pubs)-set(answers) == set(cancel['canceled_public_tickets'])
    assert not set(answers)-set(pubs)
    assert cancel['physical_steps'] == cancel['planner_answers'] == 0
    for ticket, p in pubs.items():
        assert p['context_sha256'] == train.sha({k:p[k] for k in ('protocol_version', 'frame')})
        if ticket in answers:
            assert answers[ticket]['context_sha256'] == p['context_sha256']
    assert set(answer_duplicates) <= {fix['last_replayed_ticket']}
    assert set(metric_duplicates) <= {'19100001-policy_train-101'}
    assert not pub_duplicates
    checkpoints = {}
    for version in range(5):
        name = 'initial' if version == 0 else f'update_{version:03d}'
        ck = torch.load(root/f'{name}.pt', map_location='cpu', weights_only=False)
        gate = model.Gate(); gate.load_state_dict(ck['model'])
        assert parameter_hash(gate.policy) == ck['policy_hash']
        assert parameter_hash(gate) == ck['model_hash']
        checkpoints[version] = SimpleNamespace(gate=gate, updates=version)
    frozen = torch.load(root/'frozen.pt', map_location='cpu', weights_only=False)
    assert parameter_hash(d.gate.policy) == frozen['policy_hash']
    assert parameter_hash(d.gate) == frozen['model_hash']
    low, high = actors(); replay = []
    for original in episodes:
        version = original.rows[0]['policy_version']; driver = checkpoints[version]
        assert all(r['policy_version'] == version for r in original.rows)
        e = experiment.Episode(original.seed, original.mode, original.index, low, high)
        with tempfile.TemporaryDirectory() as tmp, patch.object(experiment, 'ROOT', Path(tmp)), patch.object(train, 'ROOT', Path(tmp)):
            (Path(tmp)/'private').mkdir()
            while e.env.w.t < 600:
                e.advance(driver)
                if e.pending:
                    pub = e.pending['public']
                    assert run.dumps(pub) == run.dumps(pubs[pub['ticket']]), pub['ticket']
                    e.respond(answers[pub['ticket']], driver)
            m = e.finish()
        for field in ['rows', 'validator_rows', 'request_log', 'reward_steps', 'execution_log']:
            assert getattr(e, field) == getattr(original, field), (e.key, field)
        assert e.fb.eval_steps == original.fb.eval_steps
        assert e.env.e.personnel_controller.events == original.env.e.personnel_controller.events
        assert all(v['action'] == 1 for v in e.validator_rows)
        original_m = json.loads((root/'private'/e.key/'metrics.json').read_text())
        assert {k:v for k,v in m.items() if k not in ['seconds','timing']} == {k:v for k,v in original_m.items() if k not in ['seconds','timing']}
        state_hash = audit.assert_equivalent(e, original)
        for field in ['_rng','_nprng']:
            rng_a = getattr(e.env.w, field); rng_b = getattr(original.env.w, field)
            method = 'getstate' if field == '_rng' else 'get_state'
            assert audit.canonical(getattr(rng_a,method)()) == audit.canonical(getattr(rng_b,method)())
        assert e.env.rt.goals.rng.getstate() == original.env.rt.goals.rng.getstate()
        replay.append(dict(key=e.key,seed=e.seed,mode=e.mode,version=version,steps=600,
            exact=True,terminal_sha256=state_hash,dynamic_rng_checks=e.rng_checks))
        print(run.dumps(dict(replay_passed=len(replay),total=len(episodes),key=e.key)),flush=True)
    audit_record = dict(passed=True,trajectories=replay,total_steps=13200,
        public_snapshots_verified=True,all_legal_successful_returns_accepted=True,
        frozen_policy_hash=frozen['policy_hash'],frozen_checkpoint_sha256=digest(root/'frozen.pt'),
        evaluation_weights_unchanged=True,source_hashes=sources,
        identical_response_duplicate_tickets=answer_duplicates,
        metric_duplicates_ignoring_wall_clock_only=metric_duplicates,
        canceled_unstarted_tickets=cancel['canceled_public_tickets'],
        distinct_answered_requests=len(answers),distinct_public_contexts=len({a['context_sha256'] for a in answers.values()}))
    run.atomic(root/'replay_audit.json',audit_record)

    summary_rows=[]; curves=[]; requests=[]; gaps=[]; events=[]; decision_rows=[]
    for e in episodes:
        m=json.loads((root/'private'/e.key/'metrics.json').read_text());qs=e.request_log
        delays=[q['private_sample']['delay'] for q in qs]
        counts=Counter(q['status'] for q in qs)
        pc=Counter(x['event'] for x in e.env.e.personnel_controller.events)
        adopts=[v['t'] for v in e.validator_rows]
        ds=[b['snapshot_t']-a['snapshot_t'] for a,b in zip(qs,qs[1:])]
        r=dict(seed=e.seed,mode=e.mode,cohort='training' if e.training or e.mode=='reference_train' else 'old_failure' if e.seed==19030000 else 'new_development',
            burned_cells=m['burned_cells'],initial_burn=m['initial_burn'],new_burned_cells=m['burned_cells']-m['initial_burn'],
            mean_exploration=m['mean_exploration'],mean_coverage=m['cov_mean'],fusion=m['fusion'],
            requests=m['requests'],adopted=m['adopted'],rejected=m['rejected'],
            network_failures=counts['failure'],timeouts=counts['timeout'],horizon_censored=counts['terminal'],
            mean_sampled_delay=float(np.mean(delays)),p90_sampled_delay=float(np.percentile(delays,90)),
            min_sampled_delay=min(delays),max_sampled_delay=max(delays),mean_executed_wait=float(np.mean([q['wait'] for q in qs])),
            max_request_gap=max(ds,default=0),max_time_without_adoption=int(max(np.diff([0,*adopts,600]))),
            action_L=m['action_counts'][0],action_QH=m['action_counts'][1],action_QR=m['action_counts'][2],
            depleted=m['depleted'],longest_disconnect=m['longest_disconnect'],
            coverage_fallback_events=pc['coverage_fallback'],completed_orders=pc['completed'],no_progress_events=pc['no_progress'],
            ppo_return=m['reward'],policy_version=e.rows[0]['policy_version'],policy_hash=m['policy_hash'],
            source=str((root/'private'/e.key).relative_to(train.REPO)))
        summary_rows.append(r)
        ce=cc=0.
        for i,s in enumerate(e.fb.eval_steps,1):
            ce+=s['exploration'];cc+=s['coverage']
            if e.mode.endswith('eval'):
                curves.append(dict(seed=e.seed,mode=e.mode,t=s['t'],burned=s['burned'],exploration=s['exploration'],coverage=s['coverage'],mean_exploration=ce/i,mean_coverage=cc/i))
        assert abs(ce/600-m['mean_exploration'])<1e-10 and abs(cc/600-m['cov_mean'])<1e-10
        if not e.mode.endswith('eval'):continue
        for q in qs:
            f=pubs[q['ticket']]['frame']
            requests.append(dict(seed=e.seed,mode=e.mode,ticket=q['ticket'],snapshot_t=q['snapshot_t'],choice=q['choice'],
                predicted_mean=q['prediction']['mean'],predicted_p90=q['prediction']['p90'],sampled_delay=q['private_sample']['delay'],
                sampled_failure=q['private_sample']['failure'],executed_wait=q['wait'],status=q['status'],adopted=q['adopted'],formal_steps=q['formal_steps'],
                known_active_cells=sum(c[2] for c in f['F']),coverage=f['progress'][3]))
        for a,b in zip(qs,qs[1:]):
            gaps.append(dict(seed=e.seed,mode=e.mode,t=a['snapshot_t'],next_t=b['snapshot_t'],gap=b['snapshot_t']-a['snapshot_t'],
                previous_end=a['end'],free_steps=b['snapshot_t']-a['end']))
        for x in e.env.e.personnel_controller.events:
            events.append(dict(seed=e.seed,mode=e.mode,t=x['t'],person_id=x.get('person_id'),event=x['event'],reason=x.get('reason',''),detail=json.dumps(x,ensure_ascii=False)))
        for row in e.rows:
            decision_rows.append(dict(seed=e.seed,mode=e.mode,t=row['t'],action=model.ACTIONS[row['action']],
                probability_L=row['probabilities'][0],probability_QH=row['probabilities'][1],probability_QR=row['probabilities'][2],
                value=row['value'],reward=row['reward'],duration=row['duration']))
    evaluation=[r for r in summary_rows if r['mode'].endswith('eval')]
    pairs=[]
    for seed in experiment.EVAL:
        p=next(r for r in evaluation if r['seed']==seed and r['mode']=='policy_eval')
        b=next(r for r in evaluation if r['seed']==seed and r['mode']=='reference_eval')
        es=[e for e in episodes if e.seed==seed]
        assert len({e.environment_initial_sha256 for e in es})==1
        pairs.append(dict(seed=seed,cohort=p['cohort'],policy_burned=p['burned_cells'],reference_burned=b['burned_cells'],
            burned_difference=p['burned_cells']-b['burned_cells'],burned_change_pct=100*(p['burned_cells']/b['burned_cells']-1),
            coverage_difference_pp=100*(p['mean_coverage']-b['mean_coverage']),exploration_difference_pp=100*(p['mean_exploration']-b['mean_exploration']),
            fusion_difference_pp=100*(p['fusion']-b['fusion']),request_difference=p['requests']-b['requests'],
            coverage_guardrail_pass=p['mean_coverage']-b['mean_coverage']>=-.05))
    for name,rows in [('comparison',evaluation),('all_training_and_eval',summary_rows),('curves',curves),('requests',requests),('request_gaps',gaps),('personnel_events',events),('gate_decisions',decision_rows),('paired_differences',pairs)]:
        csv_file(out/f'{name}.csv',rows)
    logs=list(map(json.loads,(root/'training_updates.jsonl').read_text().splitlines()))
    csv_file(out/'training_updates.csv',[dict(update=l['update'],decisions=l['decisions'],optimizer_steps=l['optimizer_steps'],logprob_error=l['logprob_error'],
        head_parameter_change=l['actor_parameter_l2_change'],mean_probability_L=l['mean_action_probabilities'][0],mean_probability_QH=l['mean_action_probabilities'][1],
        mean_probability_QR=l['mean_action_probabilities'][2],last_kl=l['epochs'][-1]['kl'],critic_loss=l['critic_loss']) for l in logs])
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    fig,axs=plt.subplots(3,3,figsize=(14.2,10.3))
    for ri,seed in enumerate(experiment.EVAL):
        for mode,label,color,style in [('policy_eval','Three-action PPO','#16758c','-'),('reference_eval','Always LLM / hold plan','#c3663d','--')]:
            cs=sorted([r for r in curves if r['seed']==seed and r['mode']==mode],key=lambda r:r['t'])
            for ax,key in zip(axs[ri],['burned','mean_exploration','mean_coverage']):
                ax.plot([r['t'] for r in cs],[r[key]*(1 if key=='burned' else 100) for r in cs],lw=2,color=color,ls=style,label=label)
        for ax,title in zip(axs[ri],['Fire-affected cells','Mean exploration (%)','Mean coverage (%)']):
            ax.set_title(f'{seed} | {title}',fontsize=10);ax.set_xlim(0,600);ax.set_xlabel('Simulation step');ax.grid(alpha=.2)
        axs[ri,1].set_ylim(0,100);axs[ri,2].set_ylim(0,102)
    fig.suptitle('Frozen three-action PPO: two new scenes and one prior failure',fontsize=15,y=.995)
    h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',bbox_to_anchor=(.5,.965),ncol=2,frameon=False)
    fig.tight_layout(rect=(0,0,1,.93));fig.savefig(out/'evaluation_lines.png',dpi=180);fig.savefig(out/'evaluation_lines.pdf');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11.5,3.8))
    for i,label in enumerate(model.ACTIONS):
        axs[0].plot([l['update'] for l in logs],[l['mean_action_probabilities'][i] for l in logs],marker='o',label=label)
    axs[0].set(title='Post-update action probabilities on each training batch',xlabel='PPO update',ylabel='Mean probability',ylim=(0,1));axs[0].legend(frameon=False)
    diag=[x for l in logs for x in l['paired_episodes']]
    axs[1].plot(range(1,9),[x['return_difference'] for x in diag],marker='o',color='#16758c');axs[1].axhline(0,color='#aaa',lw=1)
    axs[1].set(title='Training return minus paired reference',xlabel='Training seed index',ylabel='Undiscounted return difference')
    for ax in axs:ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'training_lines.png',dpi=180);fig.savefig(out/'training_lines.pdf');plt.close(fig)
    means={m:{k:float(np.mean([r[k] for r in evaluation if r['mode']==m])) for k in ['burned_cells','mean_coverage','mean_exploration','fusion','requests']} for m in ['policy_eval','reference_eval']}
    result=dict(evaluation_pairs=3,wins=sum(p['burned_difference']<0 for p in pairs),ties=sum(p['burned_difference']==0 for p in pairs),losses=sum(p['burned_difference']>0 for p in pairs),
        paired_results=pairs,means=means,training_policy_episodes=8,training_reference_episodes=8,training_steps=9600,evaluation_steps=3600,
        ppo_updates=len(logs),actor_optimizer_steps=sum(l['optimizer_steps'] for l in logs),actor_training_decisions=sum(l['decisions'] for l in logs),
        all_training_returns_below_reference=all(x['return_difference']<0 for x in diag),replay_audited_trajectories=len(replay),
        frozen_policy_hash=frozen['policy_hash'],final_80_percent_win_rate_established=False)
    run.atomic(out/'summary.json',result)
    print(run.dumps(result),flush=True)


if __name__=='__main__':
    main()
