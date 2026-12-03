"""Archive existing results and redraw paper figures; never imports a simulator.

First build: python3 scripts/build_archive.py --repo /path/to/brain
Portable rebuild: python3 scripts/build_archive.py
Only --repo mode reads original evidence. Rebuild reads copied sources and checks
their SHA-256 hashes. No simulation, policy inference, replay or training occurs.
"""
import argparse
import gzip
import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'sources'
E1 = '01_llm_planning_and_delay'
E2 = '02_human_gate_fixed_delay'
E3 = '03_ppo_gate_variable_delay'
E4 = '04_revised_human_case'
E5 = '05_ppo_training_and_negative_result'
OLD = 'output/closed_loop_v2_20261104'
SEVEN = 'output/async_gate_pilot_20261105'
PPO = 'output/mac_gate_ppo_anchored_20261107'
FIRST = 'output/mac_gate_ppo_from_imitation_20261107'
NEW = 'output/mac_gate_human_recheck_20261107'
SOURCES, RUNS, CURVES, CHECKS, FIGURES = {}, [], {}, [], []
REPO = None

LABEL = {
    'RL':'RL', 'H3':'H3', 'instant':'LLM instant', 'delay10':'LLM delay 10',
    'A':'Always LLM / old-plan wait', 'B':'Always LLM / RL wait',
    'C':'Alternating', 'D':'Random mixing', 'human':'Human gate',
    'BC':'Imitation gate', 'PPO':'PPO gate', 'human_new':'Revised human gate',
    'instant_v1':'LLM instant v1', 'instant_v2':'LLM instant v2',
    'delay10_v1':'LLM delay 10 v1', 'delay10_v2':'LLM delay 10 v2',
}
CN = {'RL':'纯 RL','H3':'H3','instant':'大模型瞬时','delay10':'大模型延迟 10 步',
      'A':'持续请求／旧计划等待','B':'持续请求／RL 等待','C':'交替调度','D':'随机调度',
      'human':'原人工门控','BC':'模仿门控','PPO':'PPO 门控','human_new':'改进人工门控'}
COLOR = {'RL':'#2878B5','H3':'#677584','instant':'#D98220','delay10':'#8C62AA',
         'A':'#996FB0','B':'#6245A1','C':'#1A9C9B','D':'#9E775A',
         'human':'#CF4848','BC':'#BA9324','PPO':'#168568','human_new':'#B83245',
         'instant_v1':'#D98220','instant_v2':'#D98220',
         'delay10_v1':'#8C62AA','delay10_v2':'#8C62AA'}
LINE = {'RL':(0,(6,2)), 'H3':(0,(2,2)), 'instant':'-', 'delay10':(0,(6,2,1,2)),
        'A':(0,(8,2)), 'B':(0,(4,2,1,2)), 'C':(0,(3,1)), 'D':(0,(1,2)),
        'human':'-', 'BC':(0,(6,2,2,2)), 'PPO':'-', 'human_new':'-',
        'instant_v1':(0,(5,2)), 'instant_v2':'-',
        'delay10_v1':(0,(2,2)), 'delay10_v2':'-'}
MARK = {'RL':'o','H3':'s','instant':'^','delay10':'D','A':'D','B':'v','C':'s','D':'x',
        'human':'o','BC':'^','PPO':'s','human_new':'*',
        'instant_v1':'o','instant_v2':'^','delay10_v1':'s','delay10_v2':'D'}

def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2))

def source(rel):
    """Copy exact source bytes once, or validate the portable evidence copy."""
    rel = str(rel)
    target = SRC / rel
    if rel not in SOURCES:
        if REPO is not None:
            original = REPO / rel
            assert original.is_file(), rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, target)
            original_path = str(original)
        else:
            prior = json.loads((ROOT/'source_manifest.json').read_text())
            entry = next(r for r in prior['files'] if r['repository_relative_path']==rel)
            assert hashlib.sha256(target.read_bytes()).hexdigest()==entry['sha256'], rel
            original_path = entry['original_path']
        SOURCES[rel] = dict(repository_relative_path=rel, original_path=original_path,
            archive_path=str(target.relative_to(ROOT)), bytes=target.stat().st_size,
            sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    return target

def jread(rel): return json.loads(source(rel).read_text())

def jlines(rel):
    p=source(rel)
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:
        return [json.loads(line) for line in f if line.strip()]

def make_curve(rows):
    d=pd.DataFrame(rows)[['t','burned','exploration','coverage']].copy()
    assert d.t.tolist()==list(range(1,601)), 'missing or duplicate physical steps'
    assert np.isfinite(d.to_numpy()).all()
    assert (d.burned.diff().dropna()>=0).all()
    assert (d.exploration.diff().dropna()>=-1e-12).all()
    assert ((d[['exploration','coverage']]>=0)&(d[['exploration','coverage']]<=1)).all().all()
    d['mean_exploration_pct']=d.exploration.expanding().mean()*100
    d['mean_coverage_pct']=d.coverage.expanding().mean()*100
    d['fusion_pct']=(d.mean_exploration_pct+d.mean_coverage_pct)/2
    return d

def add(exp, seed, policy, version, metric, curve, origin, initial=None, times=None, accepted=None):
    rid=f'{exp[:2]}_{seed}_{policy}_{version}'
    assert rid not in CURVES, rid
    assert len(curve)==600 and metric['t']==600
    ex=metric.get('mean_exploration',metric.get('explored_time_mean'))
    assert ex is not None
    assert np.isclose(curve.burned.iloc[-1],metric['burned_cells'],atol=1e-10)
    assert np.isclose(curve.exploration.mean(),ex,rtol=0,atol=1e-12)
    assert np.isclose(curve.coverage.mean(),metric['cov_mean'],rtol=0,atol=1e-12)
    assert np.isclose(curve.exploration.iloc[-1],metric['explored'],rtol=0,atol=1e-12)
    if 'fusion' in metric:
        assert np.isclose(curve.fusion_pct.iloc[-1]/100,metric['fusion'],rtol=0,atol=1e-12)
    times=[] if times is None else times
    curve['requests_so_far']=np.searchsorted(sorted(times),curve.t,side='left')
    row=dict(experiment=exp,run_id=rid,seed=seed,policy=policy,policy_label=LABEL[policy],
        planner_version=version,environment_version=metric.get('environment_version','individual_maps_legacy_20261104'),
        burned_cells=int(metric['burned_cells']),mean_exploration_pct=float(curve.mean_exploration_pct.iloc[-1]),
        mean_coverage_pct=float(curve.mean_coverage_pct.iloc[-1]),fusion_pct=float(curve.fusion_pct.iloc[-1]),
        final_exploration_pct=metric['explored']*100,llm_requests=len(times),accepted_requests=accepted,
        initial_burned_cells=initial if initial is not None else metric.get('initial_burn'),
        depleted_uavs=metric.get('depleted'),remaining_burning_cells=metric.get('burning_cells'),
        source=origin,physical_steps=600)
    RUNS.append(row);CURVES[rid]=curve
    CHECKS.append(dict(run_id=rid,checked_physical_steps=600,metric_endpoint_match=True,continuous_time=True))
    return row

def collect_planning():
    for f in ['README.md','manifest.json','replay_audit/audit_summary.json','validation.txt',
              'code/plot_closed_loop.py','figures/comparison_metrics.csv',
              'figures/three_scenarios_3x3_lines.png','figures/before_after_2x3_lines.png']:
        source(f'{OLD}/{f}')
    audit=jread(f'{OLD}/replay_audit/audit_summary.json')
    for kind,policy in [('mappo','RL'),('h3','H3')]:
        origin=f'{OLD}/inputs/individual_maps/baselines/{kind}.jsonl'
        for m in jlines(origin):
            if m['seed'] not in [19001000,19001001,19001002]:continue
            trace=f'{OLD}/inputs/individual_maps/baselines/traces/{kind}_{m["seed"]}.jsonl.gz'
            d,initial=legacy_curve(trace,m)
            add(E1,m['seed'],policy,'baseline',m,d,origin,initial,times=[],accepted=0)
    for folder,version in [('inputs/individual_maps/codex','v1'),('inputs/individual_maps/codex_additional','v1'),('runs','v2')]:
        origin=f'{OLD}/{folder}/metrics.jsonl'
        source(f'{OLD}/{folder}/decisions.jsonl')
        for m in jlines(origin):
            d,initial=legacy_curve(f'{OLD}/{folder}/trace_{m["seed"]}_{m["delay"]}.jsonl.gz',m)
            if version=='v2':
                direct=make_curve(jlines(f'{OLD}/{folder}/eval_{m["seed"]}_{m["delay"]}.jsonl'))
                assert np.allclose(d[['t','burned','exploration','coverage']],direct[['t','burned','exploration','coverage']],rtol=0,atol=1e-12)
            policy='instant' if m['delay']==0 else 'delay10'
            times=list(range(0,600,20+m['delay']))
            if 'calls' in m:assert m['calls']==len(times)
            add(E1,m['seed'],policy,version,m,d,origin,initial,times=times)
    # Keep sensitivity analysis separate from actual runs; no changed-rule replay.
    sens=[]
    for a in audit:
        r=next(r for r in RUNS if r['experiment']==E1 and r['seed']==a['seed'] and r['planner_version']=='v2' and r['policy']==('instant' if a['delay']==0 else 'delay10'))
        d=CURVES[r['run_id']].copy()
        for x in a['dead_only_steps']:d.loc[d.t==x['t'],'coverage']-=len(x['person_ids'])/10
        assert np.isclose(d.coverage.mean(),a['coverage_excluding_depleted'],atol=1e-12)
        sens.append(dict(seed=a['seed'],policy=r['policy'],raw_coverage_pct=r['mean_coverage_pct'],
            audited_coverage_pct=d.coverage.mean()*100,raw_fusion_pct=r['fusion_pct'],
            audited_fusion_pct=(d.coverage.mean()+d.exploration.mean())*50,
            extra_person_steps=a['dead_only_person_steps'],scope='same-trajectory statistic only; not a corrected-environment run'))
    pd.DataFrame(sens).to_csv(ROOT/E1/'tables/coverage_sensitivity.csv',index=False)

def legacy_curve(trace, m):
    ss=[s for r in jlines(trace) for s in r['physical_steps']]
    inc=np.asarray([-s['reward']['burn']/.020 for s in ss])
    assert np.allclose(inc,np.rint(inc)) and (inc>=0).all()
    initial=int(m['burned_cells']-np.rint(inc).sum())
    assert initial>=0
    burned=initial+np.cumsum(np.rint(inc))
    explore=np.cumsum([s['X'] for s in ss])/10000
    return make_curve([dict(t=s['t'],burned=int(b),exploration=x,coverage=s['C']) for s,b,x in zip(ss,burned,explore)]),initial

def collect_seven():
    for f in ['README.md','preregistered_config.json','artifact_manifest.json',
              'analysis/audit.json','analysis/execution_diagnostics.json','analysis/means.csv',
              'analysis/seven_arm_3x3.png','analysis/fusion_and_requests.png','replay/audit.json',
              'runs/planner_protocol.txt','runs/public_prompts.jsonl','runs/decisions.jsonl']:
        source(f'{SEVEN}/{f}')
    init=jread(f'{SEVEN}/runs/private/run_manifest.json')
    for seed in [19001000,19001001,19001002]:
        assert len({r['initial_hash'] for r in init if r['seed']==seed})==1
    ms=jlines(f'{SEVEN}/runs/metrics.jsonl')
    assert len(ms)==21 and len({(r['seed'],r['arm']) for r in ms})==21
    for m in ms:
        key=m['key'];policy={'R':'RL','H':'H3','E':'human'}.get(m['arm'],m['arm'])
        d=make_curve(jlines(f'{SEVEN}/runs/eval_{key}.jsonl'))
        cycles=jread(f'{SEVEN}/runs/cycles_{key}.json')
        source(f'{SEVEN}/runs/personnel_{key}.json')
        times=[r['requested_t'] for r in cycles if r.get('choice')!='L']
        assert len(times)==m['requests']
        assert sum(r.get('accepted',False) for r in cycles)==m['accepted']
        assert all(r.get('waiting_steps')==10 for r in cycles if r.get('choice')!='L')
        add(E2,m['seed'],policy,'fixed10',m,d,f'{SEVEN}/runs/metrics.jsonl',times=times,accepted=m['accepted'])

def collect_mac(folder, exp, force_policy=None):
    for f in ['report.md','config.json','responses.jsonl']:
        source(f'{folder}/{f}')
    metrics=jlines(f'{folder}/private/metrics.jsonl')
    for m in metrics:
        if m.get('phase')=='train':continue
        policy=force_policy or {'R':'RL','H':'H3','B':'B','student_relational':'BC','ppo_eval':'PPO'}[m['kind']]
        key=m['key'];requests=jread(f'{folder}/private/{key}/requests.json')
        source(f'{folder}/private/{key}/personnel_events.json')
        d=make_curve(jread(f'{folder}/private/{key}/eval_steps.json'))
        assert len(requests)==m['requests'] and sum(r['accepted'] for r in requests)==m['accepted']
        version='revised' if policy=='human_new' else 'anchored' if exp==E3 else 'first_ppo'
        add(exp,m['seed'],policy,version,m,d,f'{folder}/private/metrics.jsonl',times=[r['snapshot_t'] for r in requests],accepted=m['accepted'])

def tables(rows, directory, stem='metrics'):
    directory.mkdir(parents=True,exist_ok=True)
    d=pd.DataFrame(rows)
    d.to_csv(directory/f'{stem}.csv',index=False,float_format='%.9f')
    cols=['seed','policy','planner_version','burned_cells','mean_exploration_pct','mean_coverage_pct','fusion_pct','llm_requests']
    if 'seed' not in d:cols.remove('seed')
    labels={'seed':'场景种子','policy':'策略','planner_version':'版本','burned_cells':'过火格子 ↓',
            'mean_exploration_pct':'平均探索率 ↑','mean_coverage_pct':'平均覆盖率 ↑','fusion_pct':'融合指标 ↑','llm_requests':'请求数'}
    use=[c for c in cols if c in d]
    def value(c,v):
        if pd.isna(v):return '—'
        if c=='policy':return CN.get(v,v)
        if c=='seed':return str(int(v))
        if c.endswith('_pct'):return f'{v:.2f}%'
        if isinstance(v,(int,float)):return f'{v:.2f}'.rstrip('0').rstrip('.')
        return str(v)
    lines=['| '+' | '.join(labels[c] for c in use)+' |','|'+'|'.join('---' for _ in use)+'|']
    lines+=['| '+' | '.join(value(c,r[c]) for c in use)+' |' for _,r in d.iterrows()]
    (directory/f'{stem}.md').write_text('\n'.join(lines)+'\n')
    # Compact numeric LaTeX table ready for a paper's existing table environment.
    tex=['% Generated from copied source evidence; rates are percentages.',r'\begin{tabular}{lrrrrr}',r'\hline',
         r'Policy & Burned & Exploration (\%) & Coverage (\%) & Fusion (\%) & Requests \\',r'\hline']
    for _,r in d.iterrows():
        name=LABEL.get(r['policy'],r['policy'])
        if 'seed' in d:name+=f" ({int(r['seed'])})"
        if 'planner_version' in d:name+=f" [{r['planner_version']}]"
        name=name.replace('_',r'\_').replace('&',r'\&').replace('%',r'\%')
        tex.append(name+' & '+' & '.join(f'{r[c]:.2f}' for c in ['burned_cells','mean_exploration_pct','mean_coverage_pct','fusion_pct','llm_requests'])+r' \\')
    tex += [r'\hline',r'\end{tabular}']
    (directory/f'{stem}.tex').write_text('\n'.join(tex)+'\n')
    return d

def means(rows):
    d=pd.DataFrame(rows)
    assert not d.duplicated(['seed','policy']).any(), 'do not pool planner revisions'
    z=d.groupby('policy',sort=False)[['burned_cells','mean_exploration_pct','mean_coverage_pct','fusion_pct','llm_requests']].mean().reset_index()
    z['n_scenarios']=d.groupby('policy',sort=False).seed.nunique().values
    return z.to_dict('records')

def savefig(fig, exp, name, caption):
    directory=ROOT/exp/'figures';directory.mkdir(parents=True,exist_ok=True)
    for ext in ['png','pdf','svg']:
        fig.savefig(directory/f'{name}.{ext}',dpi=240,facecolor='white')
    FIGURES.append(dict(experiment=exp,name=name,caption=caption,png=f'{exp}/figures/{name}.png'))
    plt.close(fig)

def line(ax,d,key,policy,i=0):
    ax.plot(d.t,d[key],label=LABEL[policy],color=COLOR[policy],ls=LINE[policy],
            lw=2.2 if policy in ['human','PPO','human_new','instant'] else 1.65,
            marker=MARK[policy],markevery=(30+i*13,120),ms=4,mew=.8,mfc='white')

def trajectories(rows, exp, name, title, note, row_labels=None):
    seeds=sorted({r['seed'] for r in rows});policies=list(dict.fromkeys(r['policy'] for r in rows))
    nr=len(seeds);fig,axes=plt.subplots(nr,3,figsize=(16.6,6.3 if nr==1 else 3.2*nr+2.1),squeeze=False,sharex=True)
    ymax=max(100,np.ceil(max(r['burned_cells'] for r in rows)/100)*100)
    metrics=[('burned','Cumulative burned cells','Cells (lower is better)'),
        ('mean_exploration_pct','Mean exploration','Running time average (%)'),
        ('mean_coverage_pct','Mean communication coverage','Running time average (%)')]
    for row,seed in enumerate(seeds):
        rr=[r for r in rows if r['seed']==seed]
        for col,(key,ttl,ylabel) in enumerate(metrics):
            ax=axes[row,col]
            for i,r in enumerate(rr):line(ax,CURVES[r['run_id']],key,r['policy'],i)
            ax.set_xlim(0,600);ax.set_ylim(0,ymax if col==0 else 102);ax.set_xticks([0,200,400,600])
            if col:ax.set_yticks([0,20,40,60,80,100])
            ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True)
            ax.set_ylabel(ylabel)
            if row==0:ax.set_title(ttl,fontweight='bold',pad=12)
            if row==nr-1:ax.set_xlabel('Physical simulation step')
        axes[row,0].text(-.24,.5,(row_labels or {}).get(seed,f'Seed {seed}'),transform=axes[row,0].transAxes,
                        va='center',ha='right',fontweight='bold',fontsize=11)
    fig.suptitle(title,x=.54,y=.98,fontweight='bold',fontsize=18)
    h,l=axes[0,0].get_legend_handles_labels()
    fig.legend(h,l,loc='upper center',bbox_to_anchor=(.55,.943),ncol=3 if len(l)>4 else len(l),
               frameon=False,fontsize=10,handlelength=3.6,columnspacing=2.2)
    top=.72 if nr==1 else .855 if len(policies)>4 else .87
    fig.subplots_adjust(left=.15,right=.98,top=top,bottom=.25 if nr==1 else .13,hspace=.29,wspace=.25)
    footer='One 600-step rollout per curve; rates average steps 1–t, including waits. No smoothing or confidence bands.\n'+note
    fig.text(.15,.085 if nr>1 else .13,footer,ha='left',va='top',fontsize=9,color='#4C5966',linespacing=1.45)
    savefig(fig,exp,name,footer)

def aggregate_lines(rows,exp,name,title,note):
    policies=list(dict.fromkeys(r['policy'] for r in rows))
    fig,axes=plt.subplots(1,3,figsize=(16.6,5.5))
    for i,p in enumerate(policies):
        ds=[CURVES[r['run_id']] for r in rows if r['policy']==p]
        assert len(ds)==len({r['seed'] for r in rows})
        d=pd.concat(ds).groupby('t',as_index=False).mean(numeric_only=True)
        for ax,key in zip(axes,['burned','fusion_pct','requests_so_far']):line(ax,d,key,p,i)
    titles=['Mean cumulative burned cells','Mean fusion score','Mean cumulative LLM requests']
    units=['Cells (lower is better)','Running time average (%)','Requests']
    for ax,ttl,unit in zip(axes,titles,units):
        ax.set_title(ttl,fontweight='bold',pad=10);ax.set_xlabel('Physical simulation step');ax.set_ylabel(unit)
        ax.set_xlim(0,600);ax.set_xticks([0,200,400,600]);ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.22)
    axes[1].set_ylim(0,100)
    fig.suptitle(title,fontweight='bold',fontsize=18,y=.98)
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',bbox_to_anchor=(.53,.925),ncol=3 if len(l)>4 else len(l),frameon=False,handlelength=3.5)
    fig.subplots_adjust(top=.71,bottom=.25,left=.07,right=.98,wspace=.25)
    footer=f'Equal-weight means over {len({r["seed"] for r in rows})} scenarios; each method has one rollout per scenario. No inferential intervals.\n'+note
    fig.text(.07,.12,footer,fontsize=9,color='#4C5966',linespacing=1.5,va='top')
    savefig(fig,exp,name,footer)

def training_figures():
    allrows=[]
    fig,axes=plt.subplots(2,3,figsize=(15.8,9.3))
    for folder,label,color in [(FIRST,'First PPO (negative result)','#9E775A'),(PPO,'Anchored PPO (frozen V1)','#168568')]:
        logs=jlines(f'{folder}/training_updates.jsonl')
        for x in logs:
            assert x['initial_logprob_max_error']<1e-5
            z=dict(run=label,update=x['update'],physical_steps=x['update']*1200,
                mean_training_return=float(np.mean(x['rewards'])),request_probability_pct=x['mean_qr_probability']*100,
                entropy=x['epochs'][-1]['entropy'],explained_variance=x['explained_variance'],
                value_loss=x['epochs'][-1]['value_loss'],post_update_kl=x['post_update_kl'],
                decisions=x['decisions'],requests=x['requests'],seeds=';'.join(map(str,x['seeds'])))
            allrows.append(z)
        d=pd.DataFrame([x for x in allrows if x['run']==label])
        for ax,key in zip(axes.flat,['mean_training_return','request_probability_pct','entropy','explained_variance','value_loss','post_update_kl']):
            ax.plot(d.physical_steps,d[key],color=color,marker='o',ms=4,lw=2,label=label)
    for ax,ttl in zip(axes.flat,['Mean sampled episode return','Mean request probability (%)','Policy entropy',
                               'Value explained variance','Value loss','Post-update policy KL']):
        ax.set_title(ttl,fontweight='bold');ax.set_xlabel('Training environment steps');ax.grid(alpha=.2)
    h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',bbox_to_anchor=(.52,.935),ncol=2,frameon=False)
    fig.suptitle('PPO training diagnostics: stability and request collapse',fontsize=18,fontweight='bold',y=.985)
    fig.subplots_adjust(left=.075,right=.98,top=.86,bottom=.16,wspace=.28,hspace=.4)
    note='Different training seeds and configurations; these are training diagnostics, not matched validation learning curves.\nFirst PPO recalibrated its value head after update 4; anchored PPO calibrated before training. Historical clip_fraction is omitted (threshold mismatch).'
    fig.text(.075,.075,note,fontsize=9,color='#4C5966',linespacing=1.5)
    savefig(fig,E5,'fig05_training_diagnostics',note)
    pd.DataFrame(allrows).to_csv(ROOT/E5/'tables/training_updates.csv',index=False,float_format='%.9f')

def indexes():
    titles={E1:'1. 完整规划与延迟',E2:'2. 固定延迟人工门控',E3:'3. 可变延迟 PPO 门控',
            E4:'4. 改进人工门控单场景',E5:'5. 训练诊断与第一轮负结果'}
    out=['# 全部图表索引','',
         '13 张图均来自已有记录。每张提供 PNG、矢量 PDF 和可编辑 SVG。图中的 Human gate 指由 Codex 助理执行的人工指定门控，不是另招募的人类被试。','']
    for exp in [E1,E2,E3,E4,E5]:
        out += [f'## {titles[exp]}','',f'[实验说明与表格]({exp}/README.md)','']
        for f in [x for x in FIGURES if x['experiment']==exp]:
            stem=f['png'][:-4]
            out += [f'### {f["name"]}','',
                    f'[PNG]({stem}.png) · [PDF]({stem}.pdf) · [SVG]({stem}.svg)','',
                    f['caption'].replace('\n','  \n'),'',f'![{f["name"]}]({f["png"]})','']
    (ROOT/'FIGURE_INDEX.md').write_text('\n'.join(out))
    out=['# 核心结果汇总表','',
         '每一节分别统计，不能跨环境、跨协议合并排名。平均探索率、平均覆盖率与融合指标的单位均为百分比；请求数为 LLM 请求数。所有结果来自已有 600 步轨迹。人工门控由 Codex 助理执行。','']
    sections=[(E1,'v2_two_scene_means','两个同版 v2 场景均值；旧环境覆盖含耗尽无人机，见本组审计。'),
              (E2,'means','三个场景均值；固定 10 步延迟，人工门控无请求配额。'),
              (E3,'means','三个场景均值；可变延迟，使用冻结 anchored PPO；人工为旧版规划。'),
              (E4,'single_scene_comparison','仅种子 19013001；六条对照复用实验 3，新增改进人工一条。'),
              (E5,'means','第一轮 PPO 的三个场景均值；种子与实验 3 不同，不能用均值差充当受控消融。')]
    for exp,stem,note in sections:
        out += [f'## {titles[exp]}','',note,'',f'[实验说明]({exp}/README.md) · [CSV]({exp}/tables/{stem}.csv) · [LaTeX]({exp}/tables/{stem}.tex)','',
                (ROOT/exp/'tables'/f'{stem}.md').read_text(),'']
    (ROOT/'TABLES.md').write_text('\n'.join(out))
    dump(ROOT/'build_environment.json',dict(archive_date='2026-11-08',python=sys.version,
        platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__,
        simulation_or_training_invoked=False))

def main():
    global REPO
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path);args=ap.parse_args()
    REPO=args.repo.resolve() if args.repo else None
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.labelsize':10,
        'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9DA8B3',
        'xtick.color':'#43505D','ytick.color':'#43505D','pdf.fonttype':42,'svg.fonttype':'none'})
    for e in [E1,E2,E3,E4,E5]:(ROOT/e/'tables').mkdir(parents=True,exist_ok=True)
    collect_planning();collect_seven()
    collect_mac(PPO,E3)
    # Historical human evaluation has no report.md of its own.
    for f in ['config.json','responses.jsonl','expert_labels.jsonl']:source(f'{PPO}/human_gate_eval/{f}')
    for m in jlines(f'{PPO}/human_gate_eval/private/metrics.jsonl'):
        folder=f'{PPO}/human_gate_eval';key=m['key'];req=jread(f'{folder}/private/{key}/requests.json')
        source(f'{folder}/private/{key}/personnel_events.json')
        add(E3,m['seed'],'human','original',m,make_curve(jread(f'{folder}/private/{key}/eval_steps.json')),
            f'{folder}/private/metrics.jsonl',times=[r['snapshot_t'] for r in req],accepted=m['accepted'])
    collect_mac(NEW,E4,'human_new');collect_mac(FIRST,E5)
    for f in ['gate_frozen_evaluation.pt','training_updates.jsonl','initial_critic_calibration.json',
              'freeze_decision.json','freeze_decision.md','planner_protocol.txt']:
        source(f'{PPO}/{f}')
    for f in ['expert_labels.jsonl','audit.json','comparison.json']:source(f'{NEW}/{f}')
    for f in ['model.py','latency.py','run.py','online_anchored.py','online_relational.py','runtime.py','human_gate_recheck.py']:
        source(f'workspace_snapshot/experiments/mac_gate/{f}')
    for f in ['异步大小脑协同_自适应调用实验方案_20261104.md','固定延迟10步_七组预实验结果_20261105.md',
              '可变延迟下的门控与异步指令管理_分阶段实验计划_20261105.md','可变延迟大小脑协同_最终方案_20261105.md']:
        source(f'workspace_snapshot/docs/{f}')

    e1=[r for r in RUNS if r['experiment']==E1]
    tables(e1,ROOT/E1/'tables','all_versions')
    selected=[r for r in e1 if r['planner_version']=='baseline' or (r['seed']==19001000 and r['planner_version']=='v1') or r['planner_version']=='v2']
    main2=[r for r in selected if r['seed']!=19001000]
    tables(selected,ROOT/E1/'tables','three_scene_display')
    tables(main2,ROOT/E1/'tables','v2_two_scene_metrics');tables(means(main2),ROOT/E1/'tables','v2_two_scene_means')
    e1order=['RL','H3','instant','delay10'];selected.sort(key=lambda r:(r['seed'],e1order.index(r['policy'])))
    trajectories(selected,E1,'fig01_four_arm_3x3','Full planning and delayed execution: archived scenarios',
        'Row 1: archived planner v1; rows 2–3: revised planner v2. Do not pool planner versions.\nLegacy coverage includes depleted UAVs: seed 19001002 instant = 98.68%; same-trajectory audit = 96.27%.',
        {19001000:'19001000\nArchived v1 case',19001001:'19001001\nRevised v2',19001002:'19001002\nRevised v2'})
    main2.sort(key=lambda r:(r['seed'],e1order.index(r['policy'])))
    trajectories(main2,E1,'fig01b_v2_two_scenes','Full planning vs. latency: two matched planner-v2 scenarios',
        'Development scenarios; 30 instant calls vs. 20 delayed calls. Legacy coverage caveat: 98.68% raw vs. 96.27% audited for seed 19001002 instant.')
    before=[]
    for r in e1:
        if r['seed']!=19001000 and r['policy'] in ['instant','delay10']:
            q=dict(r);q['policy']=r['policy']+'_'+r['planner_version'];before.append(q)
    trajectories(before,E1,'fig01c_feedback_revision','Planning feedback revision: keep both successes and failures',
        'Same two development seeds; v1 and v2 are separate planning-system revisions, not independent model-training replications.\nRaw legacy coverage shown; the depleted-link audit is provided separately.')
    v1=[r for r in e1 if r['planner_version'] in ['baseline','v1']]
    trajectories(v1,E1,'fig01d_original_v1_all_scenes','Original planner v1: all three scenarios',
        'Historical developmental evidence; retains two adverse instant-planner cases. Do not present only the successful first row as a general result.')
    # Coverage audit figure, based solely on the already archived audit events.
    r=next(r for r in e1 if r['seed']==19001002 and r['policy']=='instant' and r['planner_version']=='v2')
    d=CURVES[r['run_id']].copy();a=next(a for a in jread(f'{OLD}/replay_audit/audit_summary.json') if a['seed']==19001002 and a['delay']==0)
    for x in a['dead_only_steps']:d.loc[d.t==x['t'],'coverage']-=len(x['person_ids'])/10
    d['adjusted']=d.coverage.expanding().mean()*100
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    axes[0].plot(d.t,d.mean_coverage_pct,label='Original coverage',color='#D98220',lw=2)
    axes[0].plot(d.t,d.adjusted,label='Exclude depleted UAV links',color='#2878B5',ls='--',lw=2)
    axes[1].plot(d.t,d.fusion_pct,label='Original fusion',color='#D98220',lw=2)
    axes[1].plot(d.t,(d.adjusted+d.mean_exploration_pct)/2,label='Audited fusion',color='#2878B5',ls='--',lw=2)
    for ax,ttl in zip(axes,['Coverage sensitivity','Fusion sensitivity']):
        ax.set_title(ttl,fontweight='bold');ax.set_ylim(0,102);ax.set_yticks([0,20,40,60,80,100]);ax.set_xlim(0,600);ax.grid(alpha=.2)
        ax.set_xlabel('Physical simulation step');ax.set_ylabel('Running time average (%)');ax.legend(frameon=False)
    fig.suptitle('Seed 19001002 / instant v2: same-trajectory coverage audit',fontweight='bold',fontsize=15)
    fig.subplots_adjust(top=.82,bottom=.25,wspace=.25)
    note='Read-only correction of 145 extra person-steps; no changed communication or map-sharing dynamics were simulated.\nCoverage: 98.68% → 96.27%; fusion: 81.78% → 80.58%. Burned cells and exploration are unchanged.'
    fig.text(.125,.08,note,fontsize=9,color='#4C5966');savefig(fig,E1,'fig01e_coverage_sensitivity',note)

    for exp,order,title,note in [
        (E2,['RL','H3','A','B','C','D','human'],'Seven scheduling strategies under a fixed 10-step delay',
         'Same fixed-delay protocol within this figure; human gate has no request quota. RL intervals cancel personnel commands.\nHuman gate has the lowest mean burned area, but H3 burns fewer cells in seed 19001001; budgets differ.'),
        (E3,['RL','H3','B','BC','PPO','human'],'Frozen PPO gate under simulated variable delay',
         'Three evaluation seeds; one rollout per method and seed. Personnel missions persist across RL intervals.\nHuman gate uses the original planner. Revised human planning is a separate one-scene case study.'),
        (E5,['RL','H3','B','BC','PPO'],'First PPO attempt: retain the negative evaluation',
         'Different evaluation seeds from frozen anchored PPO. The first PPO requests too rarely and does not improve mean fusion over imitation.')]:
        rr=[r for r in RUNS if r['experiment']==exp];rr.sort(key=lambda r:(r['seed'],order.index(r['policy'])))
        tables(rr,ROOT/exp/'tables','per_scene');tables(means(rr),ROOT/exp/'tables','means')
        stem={E2:'fig02',E3:'fig03',E5:'fig05b'}[exp]
        trajectories(rr,exp,stem+'_trajectories_3x3',title,note)
        aggregate_lines(rr,exp,stem+'_mean_outcomes_and_requests',title,note.split('\n')[0])
    case=[r for r in RUNS if r['experiment']==E3 and r['seed']==19013001]+[r for r in RUNS if r['experiment']==E4]
    caseorder=['RL','H3','B','BC','PPO','human','human_new'];case.sort(key=lambda r:caseorder.index(r['policy']))
    tables(case,ROOT/E4/'tables','single_scene_comparison')
    trajectories(case,E4,'fig04_revised_human_single_scene','One failure-case revisit: revised manual gate and full planning',
        'Seed 19013001 only; six comparator runs are reused from experiment 03. Both gate decisions and LLM plans changed.\nThis is a development-case study, not independent evidence of generalization or a new PPO checkpoint.')
    training_figures()
    for exp in [E1,E2,E3,E4,E5]:
        rr=case if exp==E4 else [r for r in RUNS if r['experiment']==exp]
        data=[]
        for r in rr:
            d=CURVES[r['run_id']].copy();d.insert(0,'run_id',r['run_id']);d.insert(1,'seed',r['seed']);d.insert(2,'policy',r['policy']);d.insert(3,'planner_version',r['planner_version']);data.append(d)
        pd.concat(data).to_csv(ROOT/exp/'tables/time_series.csv.gz',index=False,compression={'method':'gzip','mtime':0},float_format='%.10f')
    pd.DataFrame(RUNS).to_csv(ROOT/'run_inventory.csv',index=False,float_format='%.9f')
    dump(ROOT/'source_manifest.json',dict(archive_date='2026-11-08',mode='existing evidence only; no experiments rerun',files=list(SOURCES.values())))
    dump(ROOT/'validation.json',dict(status='Share with caveats',unique_evaluation_trajectories=len(RUNS),
        physical_steps_checked=len(RUNS)*600,checks=CHECKS,
        corrections=['E1 old plot table assigned default calls=30 to RL/H3; normalized LLM request counts are 0',
                     'E1 mixed planner revisions are displayed with explicit labels, never pooled in mean tables',
                     'E1 depleted-link coverage audit is separate, not substituted as a new simulation',
                     'historical PPO clip_fraction omitted because diagnostic threshold differed from actual PPO clipping'],
        no_simulation_or_training=True,source_sha256_verified=True))
    dump(ROOT/'figure_index.json',FIGURES)
    indexes()
    print(json.dumps(dict(unique_runs=len(RUNS),physical_steps=len(RUNS)*600,source_files=len(SOURCES),figures=len(FIGURES),output=str(ROOT)),ensure_ascii=False))

if __name__=='__main__':main()
