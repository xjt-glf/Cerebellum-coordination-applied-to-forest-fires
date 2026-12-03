"""Unfiltered regression tables, diagnostics and scientific line figures."""
import collections
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from . import revision


ROOT = revision.ROOT
OUT = ROOT / 'report'


def read(path):
    return json.loads(path.read_text())


def csv_out(name, rows):
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    ms = [json.loads(s) for s in (ROOT / 'private/metrics.jsonl').read_text().splitlines()]
    tests = [m for m in ms if m['phase'] == 'test']
    assert len(tests) == 6 and all(m['t'] == 600 for m in tests)
    assert read(ROOT / 'replay_audit.json')['passed']
    rows, curves, requests, gate_rows, verifier_rows, gaps = [], [], [], [], [], []
    for m in tests:
        p = ROOT / 'private' / m['key']
        qs = read(p / 'requests.json'); gs = read(p / 'transitions.json')
        vs = read(p / 'validator_transitions.json'); es = read(p / 'eval_steps.json')
        counts = collections.Counter(e['event'] for e in read(p / 'personnel_events.json'))
        row = {k: m[k] for k in ['seed','mode','key','t','initial_burn','burned_cells',
                'mean_exploration','cov_mean','fusion','requests','adopted','rejected',
                'failed','depleted','longest_disconnect','reward']}
        row.update(split='known_failure_regression', new_fire_cells=m['burned_cells']-m['initial_burn'],
                   first_request=qs[0]['snapshot_t'],
                   first_adoption=next((v['t'] for v in vs if v['action']),None),
                   max_request_gap=int(max(np.diff([q['snapshot_t'] for q in qs]))),
                   wait_mean=float(np.mean([q['wait'] for q in qs])),
                   wait_p90=float(np.percentile([q['wait'] for q in qs],90)),
                   wait_max=max(q['wait'] for q in qs),
                   sampled_delay_mean=float(np.mean([q['private_sample']['delay'] for q in qs])),
                   sampled_failures=sum(bool(q['private_sample']['failure']) for q in qs),
                   horizon_truncated=sum(q['status'] != 'success' and not q['private_sample']['failure'] for q in qs),
                   early_rejections=sum(v['t']<150 and v['action']==0 for v in vs),
                   reject_despite_accept_prob_gt_half=sum(v['action']==0 and v['prob_accept']>.5 for v in vs),
                   personnel_coverage_fallback_events=counts['coverage_fallback'],
                   personnel_stall_events=counts['progress_stalled'],
                   personnel_expiry_events=counts['expired'])
        rows.append(row)
        for a,b in zip(qs,qs[1:]):
            free=[g for g in gs if a['end']<=g['t']<b['snapshot_t'] and not g['action']]
            gaps.append(dict(seed=m['seed'],mode=m['mode'],request_t=a['snapshot_t'],
                next_request_t=b['snapshot_t'],gap=b['snapshot_t']-a['snapshot_t'],wait=a['wait'],
                formal_steps=a['formal_steps'],free_local_steps=b['snapshot_t']-a['end'],
                free_local_decisions=len(free),
                mean_request_probability=float(np.mean([g['probability'] for g in free])) if free else None))
        for q in qs:
            requests.append(dict(seed=m['seed'],mode=m['mode'],request_t=q['snapshot_t'],
                actual_wait=q['wait'],sampled_delay=q['private_sample']['delay'],status=q['status'],
                arrival_t=q['snapshot_t']+q['wait'],formal_steps=q['formal_steps'],
                adopted=q['adopted'],verifier_action=q['validator_action'],accept_probability=q['prob_accept']))
        for g in gs:
            gate_rows.append(dict(seed=m['seed'],mode=m['mode'],t=g['t'],action=g['action'],
                                  request_probability=g['probability'],reward=g['reward']))
        for v in vs:
            verifier_rows.append(dict(seed=m['seed'],mode=m['mode'],t=v['t'],request_t=v['request_t'],
                                     elapsed=v['elapsed'],action=v['action'],accept_probability=v['prob_accept'],reward=v['reward']))
        ce=cc=0.
        for i,s in enumerate(es,1):
            ce+=s['exploration']; cc+=s['coverage']
            curves.append(dict(seed=m['seed'],mode=m['mode'],t=s['t'],burned=s['burned'],
                exploration=s['exploration'],coverage=s['coverage'],
                mean_exploration=ce/i,mean_coverage=cc/i))
        assert abs(ce/600-m['mean_exploration'])<1e-10
        assert abs(cc/600-m['cov_mean'])<1e-10
    for name,data in [('evaluation',rows),('curves',curves),('requests',requests),
                      ('gate_decisions',gate_rows),('verifier_decisions',verifier_rows),('request_gaps',gaps)]:
        csv_out(name+'.csv',data)
    comparison=[]
    for seed in revision.TEST:
        a=next(r for r in rows if r['seed']==seed and r['mode']=='learned')
        b=next(r for r in rows if r['seed']==seed and r['mode']=='always_llm')
        comparison.append(dict(seed=seed,learned_fire=a['burned_cells'],always_llm_fire=b['burned_cells'],
            difference=a['burned_cells']-b['burned_cells'],
            relative_difference=(a['burned_cells']/b['burned_cells']-1),
            learned_exploration=a['mean_exploration'],baseline_exploration=b['mean_exploration'],
            learned_coverage=a['cov_mean'],baseline_coverage=b['cov_mean'],
            learned_requests=a['requests'],baseline_requests=b['requests'],
            learned_rejections=a['rejected'],max_learned_gap=a['max_request_gap'],
            learned_first_adoption=a['first_adoption'],baseline_first_adoption=b['first_adoption']))
    csv_out('comparison.csv',comparison)
    csv_out('training_episodes.csv', [{k:m[k] for k in ['seed','burned_cells','initial_burn','requests',
        'adopted','rejected','failed','reward','mean_exploration','cov_mean']} for m in ms if m['phase']=='train'])
    logs=[json.loads(s) for s in (ROOT/'training_updates.jsonl').read_text().splitlines()]
    updates=[]
    for log in logs:
        for kind in ['gate','validator']:
            z=log[kind]; errs=[x['rmse'] for x in z['cross_fitted_value']]
            updates.append(dict(update=log['update'],model=kind,decisions=z['decisions'],
                optimizer_steps=z['optimizer_steps'],logprob_error=z['actual_policy_logprob_error'],
                final_kl=z['epochs'][-1]['kl'],final_entropy=z['epochs'][-1]['entropy'],
                crossfit_rmse_mean=float(np.mean(errs)),crossfit_rmse_min=min(errs),crossfit_rmse_max=max(errs),
                fitted_value_loss=z['value_loss'],actor_changed=z['policy_before']!=z['policy_after'],
                critic_update_preserved_actor=z['critic_update_preserved_actor']))
    csv_out('training_updates.csv',updates)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'savefig.facecolor':'white'})
    colors={'learned':'#167d9a','always_llm':'#d77737'}
    labels={'learned':'Revised PPO gate + verifier','always_llm':'Always request LLM'}
    fig,axs=plt.subplots(3,3,figsize=(13.5,10),layout='constrained')
    for ri,seed in enumerate(revision.TEST):
        for mode in ['learned','always_llm']:
            cs=[c for c in curves if c['seed']==seed and c['mode']==mode]
            for ci,key in enumerate(['burned','mean_exploration','mean_coverage']):
                axs[ri,ci].plot([c['t'] for c in cs],[c[key]*(100 if ci else 1) for c in cs],
                    color=colors[mode],lw=2,label=labels[mode])
        for ci,title in enumerate(['Cumulative fire-affected cells','Mean exploration (%)','Mean coverage (%)']):
            ax=axs[ri,ci]; ax.set_title(f'Seed {seed} | {title}',fontsize=10)
            ax.set_xlim(0,600);ax.set_xlabel('Simulation step');ax.grid(alpha=.2)
            if ci:ax.set_ylim(0,102)
        axs[ri,0].legend(fontsize=8,loc='lower right')
    fig.suptitle('Three fixed known-failure seeds | 600 steps each\nFrozen stochastic policies; variable latency; all outcomes retained',fontsize=14)
    fig.savefig(OUT/'evaluation_lines.png',dpi=200);fig.savefig(OUT/'evaluation_lines.pdf');plt.close(fig)
    diag=read(ROOT/'diagnostics/root_cause.json'); probe=read(ROOT/'diagnostics/frozen_same_state_probe.json')
    history=diag['checkpoint_probability_history']
    fig,axs=plt.subplots(1,3,figsize=(15,4),layout='constrained')
    for ax,kind,title in [(axs[0],'gate','Request probability on the OLD 115-step idle segment'),
                           (axs[1],'validator','Accept probability on the SAME old arrivals')]:
        pp=probe[kind];times=pp['times']
        init=[next(h['p'] for h in history if h['model']==kind and h['update']==0 and h['t']==t) for t in times]
        ax.plot(times,init,label='Before old joint training',color='#888888',ls='--')
        ax.plot(times,pp['old_probabilities'],label='Old frozen',color='#b94452',lw=2)
        ax.plot(times,pp['new_probabilities'],label='Revised frozen',color='#167d9a',lw=2)
        ax.set_title(title,fontsize=9);ax.set_xlabel('Old trajectory simulation step');ax.set_ylim(0,1);ax.grid(alpha=.2);ax.legend(fontsize=7)
    vr=[v for v in verifier_rows if v['seed']==19030000 and v['mode']=='learned']
    axs[2].plot([v['t'] for v in vr],[v['accept_probability'] for v in vr],color='#999999',lw=1)
    for action,color,marker,name in [(1,'#167d9a','o','Sampled accept'),(0,'#b94452','x','Sampled reject')]:
        z=[v for v in vr if v['action']==action]
        axs[2].scatter([v['t'] for v in z],[v['accept_probability'] for v in z],c=color,marker=marker,label=name,s=40)
    axs[2].axhline(.5,color='#999999',ls=':',label='0.5 reference, not deployed threshold')
    axs[2].set(title='Seed 19030000: stochastic rejection despite p > 0.5',xlabel='Arrival step',ylim=(0,1))
    axs[2].title.set_fontsize(9);axs[2].grid(alpha=.2);axs[2].legend(fontsize=7)
    fig.savefig(OUT/'diagnostic_lines.png',dpi=200);fig.savefig(OUT/'diagnostic_lines.pdf');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    for kind,color in [('gate','#167d9a'),('validator','#9760ad')]:
        us=[u for u in updates if u['model']==kind]; xx=[u['update'] for u in us]
        axs[0].plot(xx,[u['final_kl'] for u in us],'-o',color=color,label=kind)
        axs[1].plot(xx,[u['crossfit_rmse_mean'] for u in us],'-o',color=color,label=kind)
        axs[1].fill_between(xx,[u['crossfit_rmse_min'] for u in us],[u['crossfit_rmse_max'] for u in us],color=color,alpha=.12)
    for ax,title in zip(axs,['Actual actor update KL','Cross-fitted return error (mean and seed range)']):
        ax.set_title(title,fontsize=10);ax.set_xlabel('PPO update');ax.set_xticks(range(1,5));ax.grid(alpha=.2);ax.legend()
    fig.suptitle('12 full training episodes / 7,200 environment steps; training diagnostics only',fontsize=12)
    fig.savefig(OUT/'training_lines.png',dpi=200);fig.savefig(OUT/'training_lines.pdf');plt.close(fig)
    aggregate=dict(seeds=revision.TEST,win_count=sum(c['difference']<0 for c in comparison),
        mean_fire_learned=float(np.mean([c['learned_fire'] for c in comparison])),
        mean_fire_baseline=float(np.mean([c['always_llm_fire'] for c in comparison])),
        mean_fire_difference=float(np.mean([c['difference'] for c in comparison])),
        train_episodes=12,train_steps=7200,test_steps=3600,
        gate_training_decisions=sum(u['decisions'] for u in updates if u['model']=='gate'),
        verifier_training_decisions=sum(u['decisions'] for u in updates if u['model']=='validator'),
        all_learned_rejects=sum(r['rejected'] for r in rows if r['mode']=='learned'),
        rejects_with_p_accept_gt_half=sum(r['reject_despite_accept_prob_gt_half'] for r in rows if r['mode']=='learned'))
    (OUT/'aggregate.json').write_text(json.dumps(aggregate,indent=2))
    files=[ROOT/'config.json',ROOT/'preregister.json',ROOT/'frozen.pt',ROOT/'training_updates.jsonl',
           ROOT/'public_prompts.jsonl',ROOT/'responses.jsonl',ROOT/'private/metrics.jsonl',ROOT/'replay_audit.json',
           ROOT/'README.md',ROOT/'unit_tests.log',ROOT/'value_warmup.json',
           revision.OLD/'initial.pt',revision.OLD/'frozen.pt',revision.train.RUNTIME/'manifest.json']
    files+=list((ROOT/'diagnostics').glob('*.json'))
    files+=list(Path(__file__).parent.glob('*.py'))
    files+=[p for p in OUT.iterdir() if p.suffix in {'.csv','.png','.pdf'}]
    hashes={str(p.relative_to(revision.train.REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (OUT/'artifact_hashes.json').write_text(json.dumps(hashes,indent=2))
    print(json.dumps(dict(aggregate=aggregate,comparison=comparison),ensure_ascii=False))


if __name__=='__main__':
    main()
