"""Export the common-seed delay sensitivity and the frozen natural-latency cohort."""
import argparse
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from .screen import STORE,DEV
from .sealed import REGISTRY,FOLDER,verify
from ..fire_gate.protocol import read

LABELS=['Local RL','H3','Always request','Learned gate']
COLORS=['#5a6878','#bd7628','#8b5e9e','#007c78']
METRICS=['burn','exploration','coverage','requests']


def save_csv(path,records):
    with path.open('w') as out:
        w=csv.DictWriter(out,fieldnames=records[0].keys());w.writeheader();w.writerows(records)


def bands(model):
    methods=['rl','h3','always',model];records=[]
    for s in DEV:
        for b in range(5):
            block=[read(STORE/'runs'/f'{s}_{b}_0_{a}'/'result.json') for a in methods]
            assert len({m['initial'] for m in block})==1
            records.extend(block)
    dest=STORE/'development'
    save_csv(dest/f'{model}_all_five_bands.csv',records)
    fig,axs=plt.subplots(1,3,figsize=(11.4,3.7),layout='constrained')
    for a,label,color in zip(methods,LABELS,COLORS):
        for ax,key in zip(axs,METRICS[:3]):
            means=[np.mean([m[key] for m in records if m['arm']==a and m['band']==b]) for b in range(5)]
            ax.plot(range(5),np.array(means)*(1 if key=='burn' else 100),marker='o',markersize=4,
                    color=color,lw=2.3 if a==model else 1.6,label=label)
    for ax,title in zip(axs,['Fire-affected cells at step 600','Mean exploration (%)','Mean coverage (%)']):
        ax.set(title=title,xlabel='Service delay (steps)',xticks=range(5),
               xticklabels=['0–9','10–19','20–29','30–39','40–50'])
        ax.grid(axis='y',alpha=.24);ax.spines[['top','right']].set_visible(False)
    axs[0].legend(frameon=False,fontsize=8)
    fig.suptitle(f'{len(DEV)} paired development scenes in every delay band')
    fig.savefig(dest/f'{model}_all_five_bands.png',dpi=175);plt.close(fig)


def formal():
    spec=read(REGISTRY);ck=verify();primary=read(FOLDER/'primary.json')
    model=ck['candidate'];methods=['rl','h3','always',model];records=[]
    for s in spec['sealed_test_seeds']:
        for a in methods:
            ms=[read(STORE/'runs'/f'{s}_-1_{r}_{a}'/'result.json') for r in range(spec['test_runs_per_seed'])]
            means={k:float(np.mean([m[k] for m in ms])) for k in METRICS}
            records.append(dict(seed=s,arm=a,**means,fusion=(means['exploration']+means['coverage'])/2))
    save_csv(FOLDER/'seed_metrics.csv',records)
    refs=[m for m in records if m['arm']=='always'];candidates=[m for m in records if m['arm']==model]
    gaps=np.array([c['burn']-r['burn'] for c,r in zip(candidates,refs,strict=True)])
    assert int(np.sum(gaps<0))==primary['wins']
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10.0,4.1),layout='constrained')
    x=[m['burn'] for m in refs];y=[m['burn'] for m in candidates]
    low=min(x+y)-8;high=max(x+y)+8
    ax.plot([low,high],[low,high],ls='--',color='#738091',lw=1)
    ax.scatter(x,y,c=np.where(gaps<0,'#007c78','#b26039'),s=28,alpha=.82)
    ax.set(xlim=(low,high),ylim=(low,high),xlabel='Always request (cells)',ylabel='Learned gate (cells)',
           title='Matched terminal outcomes');ax.set_aspect('equal',adjustable='box')
    bx.axhline(0,color='#738091',ls='--',lw=1);bx.plot(range(1,len(gaps)+1),np.sort(gaps),color='#007c78',lw=2,marker='.',ms=4)
    bx.set(xlabel='Scenes sorted by paired difference',ylabel='Gate minus always (cells)',title='Distribution across scenes')
    for item in [ax,bx]:item.grid(alpha=.2);item.spines[['top','right']].set_visible(False)
    fig.suptitle(f"Sealed evaluation · {len(refs)} scenes × {spec['test_runs_per_seed']} paired streams")
    fig.savefig(FOLDER/'paired_fire.png',dpi=180);plt.close(fig)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['bands','formal']);ap.add_argument('model',nargs='?')
    o=ap.parse_args();formal() if o.mode=='formal' else bands(o.model)
