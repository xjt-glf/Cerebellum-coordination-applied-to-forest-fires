"""Export completed, unfiltered experiment metrics and scientific line plots."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .train import ROOT


def write_csv(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    out=ROOT/'report';out.mkdir(exist_ok=True)
    metrics=[json.loads(x) for x in (ROOT/'private/metrics.jsonl').read_text().splitlines()]
    tests=[m for m in metrics if m['phase']=='test'];rows=[];curves=[];requests=[]
    for m in tests:
        p=ROOT/'private'/m['key'];qs=json.loads((p/'requests.json').read_text())
        row={k:m[k] for k in ['seed','mode','key','t','initial_burn','burned_cells','mean_exploration','cov_mean','fusion','requests','adopted','rejected','failed','depleted','longest_disconnect','reward']}
        row.update(split='unseen_test' if m['seed']==19042000 else 'known_failure_regression',
            newly_burned=m['burned_cells']-m['initial_burn'],
            first_request=qs[0]['snapshot_t'],
            first_adoption=next(q['snapshot_t']+q['wait'] for q in qs if q['adopted']),
            delay_mean=float(np.mean([q['wait'] for q in qs])),
            delay_p90=float(np.percentile([q['wait'] for q in qs],90)),
            delay_max=max(q['wait'] for q in qs))
        rows.append(row)
        for q in qs:
            requests.append(dict(seed=m['seed'],mode=m['mode'],request_t=q['snapshot_t'],
                wait=q['wait'],arrival_t=q['snapshot_t']+q['wait'],adopted=q['adopted'],
                verifier_action=q['validator_action'],accept_probability=q['prob_accept']))
        steps=json.loads((p/'eval_steps.json').read_text());ce=cc=0.
        for i,s in enumerate(steps,1):
            ce+=s['exploration'];cc+=s['coverage']
            curves.append(dict(seed=m['seed'],mode=m['mode'],t=s['t'],burned=s['burned'],
                exploration=s['exploration'],coverage=s['coverage'],
                cumulative_mean_exploration=ce/i,cumulative_mean_coverage=cc/i))
    write_csv(out/'evaluation.csv',rows);write_csv(out/'curves.csv',curves);write_csv(out/'requests.csv',requests)
    trainrows=[{k:m[k] for k in ['seed','burned_cells','mean_exploration','cov_mean','requests','adopted','rejected','failed','reward']} for m in metrics if m['phase']=='train']
    write_csv(out/'training_episodes.csv',trainrows)
    logs=[json.loads(x) for x in (ROOT/'training_updates.jsonl').read_text().splitlines()]
    updates=[]
    for l in logs:
        for model in ['gate','validator']:
            q=l[model];updates.append(dict(update=l['update'],model=model,decisions=q['decisions'],
                optimizer_steps=q['optimizer_steps'],logprob_error=q['actual_policy_logprob_error'],
                actor_l2=q['actor_parameter_l2_change'],extra_encoder_l2=q['extra_encoder_l2_change'],
                explained_variance=q['explained_variance'],action1_probability=q['mean_action1_probability']))
    write_csv(out/'training_updates.csv',updates)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
        'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white'})
    colors={'learned':'#187d9b','always_llm':'#dc7641'}
    labels={'learned':'Retrained PPO gate + verifier','always_llm':'Always request LLM'}
    fig,axes=plt.subplots(2,3,figsize=(13.2,7.2),layout='constrained')
    for ri,seed in enumerate([19042000,19030001]):
        for mode in ['learned','always_llm']:
            cs=[s for s in curves if s['seed']==seed and s['mode']==mode]
            for ci,key in enumerate(['burned','cumulative_mean_exploration','cumulative_mean_coverage']):
                axes[ri,ci].plot([s['t'] for s in cs],[s[key]*(100 if ci else 1) for s in cs],
                    label=labels[mode],color=colors[mode],lw=2)
        category='New seed' if ri==0 else 'Known-failure regression'
        for ci,title in enumerate(['Cumulative fire-affected cells','Mean exploration (%)','Mean coverage (%)']):
            a=axes[ri,ci];a.set_title(f'{category} {seed}\n{title}',fontsize=10)
            a.set_xlabel('Simulation step');a.grid(alpha=.18);a.set_xlim(0,600)
            if ci:a.set_ylim(0,102)
        axes[ri,0].legend(fontsize=8,loc='lower right')
    fig.suptitle('Frozen policies: 600-step paired comparisons\nSame execution fixes; variable latency; no seed filtering',fontsize=14)
    fig.savefig(out/'evaluation_lines.png',dpi=200);fig.savefig(out/'evaluation_lines.pdf');plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(12.6,3.5),layout='constrained')
    for model,color in [('gate','#187d9b'),('validator','#9256a6')]:
        us=[r for r in updates if r['model']==model]
        for a,key in zip(ax,['actor_l2','explained_variance','action1_probability']):
            a.plot([r['update'] for r in us],[r[key] for r in us],'-o',ms=4,label=model,color=color)
    for a,title in zip(ax,['Actor parameter change (L2)','Value fit on each training batch','Action-1 probability on each batch']):
        a.set_title(title,fontsize=10);a.set_xlabel('PPO update');a.grid(alpha=.18);a.legend(fontsize=8)
    fig.suptitle('16 complete training episodes; 8 joint PPO updates (training diagnostics only)',fontsize=12)
    fig.savefig(out/'training_lines.png',dpi=200);fig.savefig(out/'training_lines.pdf');plt.close(fig)
    manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [ROOT/'frozen.pt',ROOT/'training_updates.jsonl',ROOT/'public_prompts.jsonl',ROOT/'responses.jsonl']}
    (out/'artifact_hashes.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(rows,ensure_ascii=False))


if __name__=='__main__':main()
