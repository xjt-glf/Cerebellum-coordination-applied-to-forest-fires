"""Source-backed tables and scientific figures for the November 16 diagnosis."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from . import baseline_suite as suite, diagnose_baselines as d, closed_loop_v2 as v2


def write_csv(name, rows):
    d.csv_out(name,rows)


def main():
    root=d.ROOT
    metrics=suite.jsonl(suite.ROOT/'private/metrics.jsonl')
    lookup={(m['seed'],m['mode']):m for m in metrics}
    records=list(csv.DictReader((root/'per_seed_diagnostics.csv').open()))
    per={(int(r['seed']),r['mode']):r for r in records}
    losses=[s for s in suite.SEEDS if lookup[s,'gate_validator']['burned_cells']>lookup[s,'llm_old']['burned_cells']]
    rowset=[]
    for seed in suite.SEEDS:
        g,b=per[seed,'gate_validator'],per[seed,'llm_old']
        rowset.append(dict(seed=seed,lost_to_llm=seed in losses,
            gate_burned=int(g['burned']),llm_burned=int(b['burned']),
            difference=int(g['burned'])-int(b['burned']),gate_requests=int(g['requests']),llm_requests=int(b['requests']),
            first_request=int(g['first_request']),first_adoption=int(g['first_adoption']),
            max_request_gap=int(g['max_request_gap']),gate_delay_mean=float(g['delay_mean']),
            gate_delay_range=f"{g['delay_min']}-{g['delay_max']}",llm_delay_mean=float(b['delay_mean']),
            llm_delay_range=f"{b['delay_min']}-{b['delay_max']}",gate_rejections=int(g['rejected']),
            gate_activated=int(g['activated']),gate_coverage_fallback=int(g['coverage_fallback'])))
    write_csv('all_seed_comparison.csv',rowset)
    pairs=defaultdict(dict);sens=[];held=[];raw_branches=[]
    for path in sorted((root/'replay').glob('*.json')):
        a=json.loads(path.read_text());assert a['replay_exact']
        counts=Counter(r['state'] for r in a['personnel_ticks'])
        held.append(dict(seed=a['seed'],completed_person_ticks=counts['completed'],expired_person_ticks=counts['expired']))
        sens.extend(dict(seed=a['seed'],**r) for r in a['queue_sensitivity'])
        for r in a['interventions']:
            pairs[r['experiment'],r['seed'],r['ticket']][r['variant']]=r;raw_branches.append(r)
    write_csv('intervention_branches.csv',raw_branches)
    write_csv('held_person_ticks.csv',held)
    write_csv('delay_input_sensitivity.csv',sens)
    contrasts=[];summary=[]
    for name,base,test in [('verifier_veto','reject','accept'),('waiting_strategy','wait_rl','wait_old'),('post_formal_handover','reject','keep_old')]:
        rows=[]
        for key,p in pairs.items():
            if key[0]!=name:continue
            a,b=p[base],p[test]
            r=dict(experiment=name,seed=key[1],ticket=key[2],start=a['start'],end=a['end'],
                baseline=base,intervention=test,baseline_burned=a['burned'],intervention_burned=b['burned'],
                delta_burned=b['burned']-a['burned'],delta_coverage=b['mean_coverage']-a['mean_coverage'],
                delta_fallback=b['coverage_fallback']-a['coverage_fallback'])
            contrasts.append(r);rows.append(r)
        ds=[r['delta_burned'] for r in rows]
        summary.append(dict(experiment=name,pairs=len(ds),mean_delta=float(np.mean(ds)),
            better=sum(x<0 for x in ds),tie=sum(x==0 for x in ds),worse=sum(x>0 for x in ds)))
    write_csv('paired_interventions.csv',contrasts)
    write_csv('intervention_summary.csv',summary)
    execution=[]
    for mode in ['gate_validator','llm_old']:
        counts=Counter();phases=Counter();lifetimes=[];before_completed=0
        for m in metrics:
            if m['mode']!=mode:continue
            path=suite.ROOT/'private'/m['key']
            ev=json.loads((path/'personnel_events.json').read_text());rs=json.loads((path/'requests.json').read_text())
            activated={};completed=set()
            for e in ev:
                counts[e['event']]+=1;oid=e.get('order_id')
                if e['event']=='activated':activated[oid]=e['t']
                if e['event']=='completed':completed.add(oid)
                if e['event']=='coverage_fallback':
                    before_completed+=oid not in completed
                    if oid in activated:lifetimes.append(e['t']-activated[oid])
                    phase='local'
                    for q in rs:
                        if q['snapshot_t']<=e['t']<q['snapshot_t']+q['wait']:phase='waiting';break
                        if q['snapshot_t']+q['wait']<=e['t']<q['end']:phase='formal';break
                    phases[phase]+=1
        execution.append(dict(mode=mode,activated=counts['activated'],coverage_fallback=counts['coverage_fallback'],
            fallback_fraction=counts['coverage_fallback']/counts['activated'],
            fallback_before_logged_move_completion=before_completed,median_lifetime_before_fallback=float(np.median(lifetimes)),
            local_fallback=phases['local'],waiting_fallback=phases['waiting'],formal_fallback=phases['formal']))
    write_csv('execution_summary.csv',execution)
    dev=[]
    for m in suite.jsonl(v2.ROOT/'private/metrics.jsonl'):
        old=lookup[m['seed'],'gate_validator'];llm=lookup[m['seed'],'llm_old']
        dev.append(dict(seed=m['seed'],original_gate=old['burned_cells'],candidate=m['burned_cells'],
            always_llm=llm['burned_cells'],candidate_minus_original=m['burned_cells']-old['burned_cells'],
            old_requests=old['requests'],new_requests=m['requests'],adopted=m['adopted'],rejected=m['rejected'],
            mean_exploration=m['mean_exploration'],mean_coverage=m['cov_mean'],fusion=m['fusion']))
    write_csv('development_results.csv',dev)

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(4,2,figsize=(14,10),sharex=True)
    for ax,seed in zip(axes.flat,losses):
        for mode,color,label,y in [('llm_old','#4259a8','Always LLM',.8),('gate_validator','#d16a30','PPO + verifier',.2)]:
            m=lookup[seed,mode];rs=json.loads((suite.ROOT/'private'/m['key']/'requests.json').read_text())
            for q in rs:
                ax.plot([q['snapshot_t'],q['snapshot_t']+q['wait']],[y,y],color=color,lw=5,alpha=.35)
                rejected=q.get('validator_action')==0
                ax.scatter(q['snapshot_t'],y,color=color,marker='x' if rejected else '|',s=55,lw=1.7)
            ax.text(601,y,f'n={len(rs)}',va='center',fontsize=8,color=color)
        ax.set_title(f'Seed {seed}  |  burn gap +{lookup[seed,"gate_validator"]["burned_cells"]-lookup[seed,"llm_old"]["burned_cells"]}',loc='left',fontsize=10)
        ax.set_yticks([.2,.8],['PPO + verifier','Always LLM']);ax.set_ylim(-.1,1.1);ax.set_xlim(0,655);ax.grid(axis='x',alpha=.15)
    for ax in axes[-1]:ax.set_xlabel('Physical simulation step')
    fig.suptitle('Eight losing seeds: request timing and actual waiting intervals\nTicks = requests; shaded segments = actual waits; crosses = verifier rejection',fontsize=13)
    fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(root/'request_timelines.png',dpi=180);fig.savefig(root/'request_timelines.pdf');plt.close(fig)

    lat=list(csv.DictReader((root/'request_latencies.csv').open()))
    fig,ax=plt.subplots(figsize=(8,4.4));bins=np.arange(4.5,36.5,2)
    for mode,color,label in [('llm_old','#4259a8','Always LLM (188 requests)'),('gate_validator','#d16a30','PPO + verifier (55 requests)')]:
        vals=[int(r['delay']) for r in lat if r['mode']==mode]
        ax.hist(vals,bins=bins,weights=np.ones(len(vals))*100/len(vals),histtype='step',lw=2.3,label=label,color=color)
    ax.axvline(20,color='#777777',ls='--',lw=1,label='Formal execution window (20 steps)')
    ax.set(xlabel='Sampled service delay (simulation steps)',ylabel='Requests (%)',title='Observed delay distribution: both medians = 10; both P90 = 22')
    ax.legend(frameon=False);ax.grid(axis='y',alpha=.15);fig.tight_layout();fig.savefig(root/'delay_distribution.png',dpi=180);fig.savefig(root/'delay_distribution.pdf');plt.close(fig)

    fig,axes=plt.subplots(2,3,figsize=(13,7.5))
    new=suite.jsonl(v2.ROOT/'private/metrics.jsonl')
    for row,m in enumerate(new):
        seed=m['seed']
        for source,metric,label,color in [(suite.ROOT,lookup[seed,'gate_validator'],'Original PPO + verifier','#d16a30'),(suite.ROOT,lookup[seed,'llm_old'],'Always LLM','#4259a8'),(v2.ROOT,m,'Candidate: PPO + feedback guards','#268070')]:
            steps=json.loads((source/'private'/metric['key']/'eval_steps.json').read_text());tt=np.arange(1,601)
            for col,key in enumerate(['burned','exploration','coverage']):
                ys=np.asarray([r[key] for r in steps]);ys=ys if key=='burned' else np.cumsum(ys)/tt*100
                axes[row,col].plot(tt,ys,label=label,color=color,lw=1.6)
        for col,title in enumerate(['Burned cells','Cumulative mean exploration (%)','Cumulative mean coverage (%)']):
            axes[row,col].set_title(f'{seed} | {title}',fontsize=10);axes[row,col].grid(alpha=.15)
            axes[row,col].set_xlabel('Physical simulation step')
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False)
    fig.suptitle('Development checks on known failures — not held-out evaluation',y=.96,fontsize=12)
    fig.tight_layout(rect=[0,0,1,.92]);fig.savefig(root/'development_curves.png',dpi=180);fig.savefig(root/'development_curves.pdf');plt.close(fig)

    # Reproduce a representation limitation without changing either frozen model.
    from .model import encode_plan
    import copy
    prompts={p['ticket']:p for p in suite.jsonl(suite.ROOT/'public_prompts.jsonl')}
    chosen=next(a for a in suite.jsonl(suite.ROOT/'responses.jsonl') if any(len(c.get('waypoints',[]))>=2 for c in a['plan'].get('people',[])))
    original=chosen['plan'];altered=copy.deepcopy(original)
    c=next(c for c in altered['people'] if len(c.get('waypoints',[]))>=2);c['waypoints'][0]=[5,95]
    frame=prompts[chosen['ticket']]['frame']
    alias=bool(np.array_equal(encode_plan(original,frame),encode_plan(altered,frame)))
    assert alias
    (root/'representation_gaps.json').write_text(json.dumps(dict(ticket=chosen['ticket'],different_waypoint_coordinates_identical_encoding=alias,
        original_people=original['people'],modified_people=altered['people'],
        explanation='Frozen verifier encodes waypoint count, target and sector, but not waypoint coordinates. This is an input limitation, not a changed runtime.'),indent=2))
    (root/'diagnostic_summary.json').write_text(json.dumps(dict(losing_seeds=losses,original_replays=10,
        original_replay_steps=6000,intervention_rollouts=len(raw_branches),intervention_summary=summary,
        execution_summary=execution,queue_probe_states=len(sens),
        queue_probability_mean_delta=float(np.mean([s['delta'] for s in sens])),
        queue_decision_flips=sum(s['prob_low_queue']>=.5>s['prob_high_queue'] for s in sens),
        development_results=dev,waypoint_coordinates_missing=True),indent=2))


if __name__=='__main__':main()
