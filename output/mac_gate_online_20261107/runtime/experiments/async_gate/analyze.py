"""Post-seal audit and figures; does not alter or select experiment runs."""
import argparse, collections, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

LABELS={'R':'1  RL','H':'2  H3','A':'3  Always LLM / old wait','B':'4  Always LLM / RL wait','C':'5  Alternating','D':'6  Random mix','E':'7  State gate (Codex)'}
COLORS={'R':'#597187','H':'#a78957','A':'#7c54a4','B':'#3985c7','C':'#d99924','D':'#55a69c','E':'#c92c39'}
STYLES={'R':'--','H':':','A':'-','B':'--','C':'-.','D':(0,(3,1,1,1)),'E':'-'}

def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(s) for s in p.read_text().splitlines()]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path('..'));a=ap.parse_args();root=a.root.resolve();runs=root/'runs';out=root/'analysis';out.mkdir(exist_ok=True)
    assert read(runs/'status.json')['completed']==21
    config=read(root/'preregistered_config.json');metrics=lines(runs/'metrics.jsonl');manifest=read(runs/'private/run_manifest.json');prompts=lines(runs/'public_prompts.jsonl');frames={p['ticket']:p for p in prompts}
    assert len(metrics)==21 and len({(m['seed'],m['arm']) for m in metrics})==21
    changed=[p for p,h in config['source_hashes'].items() if hashlib.sha256((root/'project'/p).read_bytes()).hexdigest()!=h]
    assert not changed,changed
    assert hashlib.sha256((runs/'planner_protocol.txt').read_bytes()).hexdigest()==config['protocol_sha256']
    assert len(frames)==len(prompts)
    for p in prompts:
        v={k:x for k,x in p.items() if k!='sha256'}
        assert hashlib.sha256(json.dumps(v,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()==p['sha256']
    for seed in config['seeds']:assert len({m['initial_hash'] for m in manifest if m['seed']==seed})==1
    curves={};cycles={};audit=[];gate=[]
    for m in metrics:
        k=m['key'];steps=lines(runs/f'eval_{k}.jsonl');cs=read(runs/f'cycles_{k}.json');ev=read(runs/f'personnel_{k}.json');curves[(m['seed'],m['arm'])]=pd.DataFrame(steps);cycles[k]=cs
        assert [s['t'] for s in steps]==list(range(1,601))
        assert steps[-1]['burned']==m['burned_cells']
        assert all(steps[i]['burned']>=steps[i-1]['burned'] for i in range(1,600))
        for field,metric in [('coverage','cov_mean'),('exploration','explored_time_mean')]:
            values=np.array([s[field] for s in steps]);assert ((values>=0)&(values<=1)).all();assert np.isclose(values.mean(),m[metric],atol=1e-12)
        assert np.isclose(m['fusion'],.5*(m['cov_mean']+m['explored_time_mean']),atol=1e-12)
        last=0
        for c in cs:
            assert c['t']==last;last=c['end'];assert c['formal_steps']==min(20,600-c['formal_start'])
            if c['choice']=='QR':
                assert c['waiting_steps']==10 and c['returned_t']==c['t']+10 and c['plan_age']==10
                assert c['accepted'] and c['failure'] is None
                assert frames[c['ticket']]['frame']['t']==c['t']
                assert read(runs/'processed'/f"{c['ticket']}.json")==c['response']
            else:assert c['waiting_steps']==0
            if m['arm']=='E':gate.append(dict(seed=m['seed'],t=c['t'],choice=c['choice'],reason=c['response']['reason']))
        assert last==600
        assert sum(c['choice']=='QR' for c in cs)==m['requests']
        assert sum(c['waiting_steps'] for c in cs)==m['waiting_steps']
        if m['arm'] in ['R','H']:assert m['requests']==0 and len(cs)==30
        if m['arm'] in ['A','B']:assert m['requests']==20 and cs[0]['waiting_source']=='RL'
        if m['arm'] in ['C','D']:assert m['requests']==12 and m['local_cycles']==12
        if m['arm']=='C':assert [c['choice'] for c in cs]==['QR','L']*12
        if m['arm']=='D':assert [c['choice'].replace('QR','Q') for c in cs]==config['random_schedule'][str(m['seed'])]
        count=collections.Counter(x['event'] for x in ev)
        releases_active=0;active=set()
        for x in ev:
            rid=x['person_id']
            if x['event']=='activated':active.add(rid)
            elif x['event']=='released':releases_active+=rid in active;active.discard(rid)
            elif x['event']=='coverage_fallback':active.discard(rid)
        intervals=[]
        for c in cs:
            if c['waiting_steps']:
                sl=steps[c['t']:c['formal_start']];intervals += [s['coverage'] for s in sl]
        row=dict(seed=m['seed'],arm=m['arm'],**{f'events_{name}':count[name] for name in ['issued','activated','released','coverage_fallback','no_progress','delivery_expired']},releases_of_active_commands=releases_active,waiting_mean_coverage=np.mean(intervals) if intervals else np.nan)
        audit.append(row)
    df=pd.DataFrame(metrics).sort_values(['seed','arm']);scalar=[c for c in df if not isinstance(df.iloc[0][c],(dict,list))];df[scalar].to_csv(out/'metrics.csv',index=False)
    adf=pd.DataFrame(audit);adf.to_csv(out/'process_metrics.csv',index=False);pd.DataFrame(gate).to_csv(out/'gate_decisions.csv',index=False)
    mean=df.groupby('arm')[['burned_cells','cov_mean','explored_time_mean','fusion','requests','waiting_steps','longest_disconnect','depleted']].mean().reindex(LABELS);mean.to_csv(out/'means.csv')
    pairs=[]
    for seed in config['seeds']:
        s=df[df.seed==seed].set_index('arm')
        for arm in ['B','C','D','E']:
            for ref in ['R','A']:
                pairs.append(dict(seed=seed,arm=arm,reference=ref,burned_difference=int(s.loc[arm,'burned_cells']-s.loc[ref,'burned_cells']),burned_relative_pct=100*(s.loc[arm,'burned_cells']/s.loc[ref,'burned_cells']-1),coverage_pp=100*(s.loc[arm,'cov_mean']-s.loc[ref,'cov_mean']),exploration_pp=100*(s.loc[arm,'explored_time_mean']-s.loc[ref,'explored_time_mean']),fusion_pp=100*(s.loc[arm,'fusion']-s.loc[ref,'fusion']),request_difference=int(s.loc[arm,'requests']-s.loc[ref,'requests'])))
    pd.DataFrame(pairs).to_csv(out/'paired_comparisons.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'semibold','axes.labelcolor':'#24364b','text.color':'#24364b','axes.edgecolor':'#b6c1ce','grid.color':'#dde4ec','grid.alpha':.7,'savefig.facecolor':'white'})
    fig,axs=plt.subplots(3,3,figsize=(16.8,11.2),sharex=True)
    for i,seed in enumerate(config['seeds']):
        for arm in LABELS:
            d=curves[(seed,arm)];x=d.t.to_numpy();ys=[d.burned.to_numpy(),d.exploration.expanding().mean().to_numpy(),d.coverage.expanding().mean().to_numpy()]
            for j,y in enumerate(ys):axs[i,j].plot(x,y,label=LABELS[arm],color=COLORS[arm],ls=STYLES[arm],lw=2.4 if arm=='E' else 1.5,alpha=1 if arm=='E' else .9,zorder=5 if arm=='E' else 2)
        for j,ax in enumerate(axs[i]):
            ax.grid(True,lw=.55);ax.set_xlim(0,600);ax.set_xticks([0,150,300,450,600]);ax.set_title(f"Scene {i+1} · seed {seed}",fontsize=10,loc='left',pad=10)
            if j:ax.set_ylim(0,1.02);ax.yaxis.set_major_formatter(PercentFormatter(1))
            else:ax.set_ylim(bottom=0)
            if i==2:ax.set_xlabel('Physical simulation step')
            ax.set_ylabel(['Cumulative burned cells ↓','Running mean exploration ↑','Running mean coverage ↑'][j])
    handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.947),ncol=4,frameon=False,fontsize=10)
    fig.suptitle('Fixed 10-step delay: seven decision strategies',fontsize=20,x=.06,ha='left',y=.99)
    fig.text(.06,.953,'Matched environment · 600 steps per run · all 21 runs retained · state gate has no request quota',fontsize=11,color='#5b6b80')
    fig.text(.06,.014,'Mean curves use every physical step, including waiting. Red = in-session Codex gate; this is a development pilot, not a trained gate evaluation.',fontsize=10,color='#5b6b80')
    fig.subplots_adjust(left=.065,right=.985,top=.865,bottom=.075,hspace=.30,wspace=.25)
    for ext in ['png','pdf']:fig.savefig(out/f'seven_arm_3x3.{ext}',dpi=200)
    plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(16.8,7.8),sharex=True)
    for j,seed in enumerate(config['seeds']):
        for arm in LABELS:
            d=curves[(seed,arm)];m=df[(df.seed==seed)&(df.arm==arm)].iloc[0];cs=cycles[m.key];times=[c['t'] for c in cs if c['choice']=='QR'];x=np.arange(0,601);req=np.array([sum(t<=v for t in times) for v in x])
            axs[0,j].plot(d.t,.5*(d.coverage+d.exploration).expanding().mean(),label=LABELS[arm],color=COLORS[arm],ls=STYLES[arm],lw=2.4 if arm=='E' else 1.5)
            axs[1,j].step(x,req,where='post',color=COLORS[arm],ls=STYLES[arm],lw=2.4 if arm=='E' else 1.5)
        axs[0,j].set_title(f'Scene {j+1} · seed {seed}');axs[0,j].set_ylim(0,1);axs[0,j].yaxis.set_major_formatter(PercentFormatter(1));axs[1,j].set_ylim(0,21);axs[1,j].set_yticks([0,5,10,15,20]);axs[1,j].set_xlabel('Physical simulation step')
        for i in range(2):axs[i,j].grid(True,lw=.55);axs[i,j].set_xlim(0,600)
        axs[0,j].set_ylabel('Running fusion score ↑');axs[1,j].set_ylabel('Cumulative LLM requests')
    fig.suptitle('Task utility and request cost',fontsize=19,y=.99);fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.95),ncol=4,frameon=False);fig.subplots_adjust(top=.79,bottom=.08,hspace=.25,wspace=.25)
    for ext in ['png','pdf']:fig.savefig(out/f'fusion_and_requests.{ext}',dpi=180)
    plt.close(fig)
    result=dict(runs=21,physical_rows=12600,public_frames=len(prompts),requests=int(df.requests.sum()),accepted=int(df.accepted.sum()),failures=int(df.failures.sum()),source_hashes_checked=len(config['source_hashes']),source_hash_mismatches=changed,initial_state_matched=True,continuous_clock=True,all_delays_10=True,all_returns_accepted=True,metric_recomputed=True,all_trajectories_retained=True)
    (out/'audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result));print(mean.to_string());print(adf.groupby('arm').mean(numeric_only=True).to_string())
if __name__=='__main__':main()
