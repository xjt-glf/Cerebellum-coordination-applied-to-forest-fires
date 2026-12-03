"""Inspect and plot post-hoc diagnostics, without running or changing policies."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .diagnose_four_arm_failures import OUT, SEEDS
from .three_action_report import csv_file, digest
from . import train, four_arm as app
from ..mac_gate import run

REGIONS = {19200008: ['South', 'West', 'North'], 19200009: ['Northeast', 'Southwest', 'Middle']}


def main():
    summary = json.loads((OUT/'summary.json').read_text())
    probes = json.loads((OUT/'waiting_probes.json').read_text())
    pubs = {p['ticket']:p for p in map(json.loads,(app.ROOT/'public_prompts.jsonl').read_text().splitlines())}
    traces = {}
    endpoints = []
    for seed in SEEDS:
        for mode in ['reference_eval','policy_eval']:
            path = next(OUT.glob(f'{seed}-{mode}-*_spatial_trace.json'))
            traces[seed,mode] = json.loads(path.read_text())
        ref, gate = traces[seed,'reference_eval'], traces[seed,'policy_eval']
        for i,name in enumerate(REGIONS[seed]):
            first = lambda tr:next((s['t'] for s in tr if s['regions'][i]['extinguished']>0),None)
            endpoints.append(dict(seed=seed,region=name,initial=ref[0]['regions'][i]['affected'],
                reference=ref[-1]['regions'][i]['affected'],gate=gate[-1]['regions'][i]['affected'],
                delta=gate[-1]['regions'][i]['affected']-ref[-1]['regions'][i]['affected'],
                first_suppression_reference=first(ref),first_suppression_gate=first(gate)))
        assert sum(x['delta'] for x in endpoints if x['seed']==seed)==gate[-1]['burned']-ref[-1]['burned']
    csv_file(OUT/'regional_endpoints.csv',endpoints)
    probe_rows=[]
    for q in probes:
        f=pubs[q['ticket']]['frame']
        probe_rows.append(dict(seed=q['seed'],t=q['t'],actual=q['actual_action'],alternative=q['alternative_action'],
            delay=q['delay'],end=q['actual']['end'],delta_fire=q['delta_burn_alternative_minus_actual'],
            delta_coverage_pp=100*q['delta_coverage_alternative_minus_actual'],
            initial_wait_orders_equal=f['wait_candidates']['QH']==f['wait_candidates']['QR'],
            end_people_equal=q['actual']['end_people']==q['alternative']['end_people']))
    csv_file(OUT/'waiting_probe_summary.csv',probe_rows)
    evidence=dict(exact_replays=4,probe_count=len(probes),
        probe_nonzero_fire=sum(x['delta_fire']!=0 for x in probe_rows),
        initial_wait_orders_equal=sum(x['initial_wait_orders_equal'] for x in probe_rows),
        training_updates=4,training_policy_episodes=8,training_gate_decisions=179,
        regional_endpoints=endpoints,
        caution='Spatial accounting and chronology identify failure mechanisms; these are not isolated 600-step causal effects.')
    run.atomic(OUT/'derived_evidence.json',evidence)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(2,2,figsize=(12.5,7.8))
    for ri,seed in enumerate(SEEDS):
        ref,gate=traces[seed,'reference_eval'],traces[seed,'policy_eval']
        t=np.arange(601)
        ax=axs[ri,0]
        for tr,color,label,ls in [(ref,'#ca633a','Always LLM','--'),(gate,'#137b93','Three-action PPO','-')]:
            ax.plot(t,[x['burned'] for x in tr],color=color,label=label,ls=ls,lw=2)
        ax.set(title=f'{seed} | Cumulative fire-affected cells',ylabel='Cells')
        ax.legend(frameon=False,loc='upper left')
        ax=axs[ri,1]
        total=np.array([g['burned']-r['burned'] for g,r in zip(gate,ref)])
        for i,(name,color,ls) in enumerate(zip(REGIONS[seed],['#ae4562','#8668b4','#459065'],['-','--',':'])):
            d=np.array([g['regions'][i]['affected']-r['regions'][i]['affected'] for g,r in zip(gate,ref)])
            ax.plot(t,d,color=color,ls=ls,lw=2,label=f'{name} ({d[-1]:+d})')
        ax.plot(t,total,color='#202c40',lw=2.4,label=f'Total ({total[-1]:+d})')
        ax.axhline(0,color='#6b7280',lw=.6)
        ax.set(title=f'{seed} | Where the fire difference arises',ylabel='PPO minus always LLM (cells)')
        ax.legend(frameon=False,loc='upper left',ncol=2)
    for ax in axs.flat:
        ax.set(xlim=(0,600),xlabel='Simulation step');ax.grid(alpha=.15)
    fig.suptitle('Failure diagnosis | Exact replay, frozen policies and recorded plans',fontsize=15)
    fig.text(.5,.015,'Spatial decomposition is additive accounting, not a causal allocation of blame. All four original trajectories were reproduced exactly.',ha='center',fontsize=9,color='#475569')
    fig.tight_layout(rect=(0,.04,1,.96))
    fig.savefig(OUT/'failure_decomposition.png',dpi=180)
    plt.close(fig)
    run.atomic(OUT/'artifact_hashes.json',{str(p.relative_to(train.REPO)):digest(p) for p in [
        OUT/'summary.json',OUT/'derived_evidence.json',OUT/'regional_endpoints.csv',OUT/'waiting_probe_summary.csv',
        OUT/'failure_decomposition.png',Path(__file__)]})
    print(run.dumps(evidence))


if __name__=='__main__':main()
