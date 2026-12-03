"""Draw paired, complete-cohort learning-system outcome curves."""
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from .screen import STORE
from ..fire_gate.protocol import read


def draw(model,seeds,band):
    methods=['rl','h3','always',model]
    names=['Local RL','H3 heuristic','Always request','Learned gate']
    colors=['#526679','#d3852e','#8d60a6','#007d79']
    destination=STORE/'development';destination.mkdir(exist_ok=True)
    t=np.arange(1,601)
    fig,axs=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    for arm,label,color in zip(methods,names,colors):
        episodes=[]
        for s in seeds:
            src=STORE/'runs'/f'{s}_{band}_0_{arm}'
            rows=read(src/'steps.json')
            assert [v['t'] for v in rows]==list(t)
            endpoints=read(src/'result.json')
            values=np.array([[v['burned'],v['exploration'],v['coverage']] for v in rows],float)
            values[:,1:]=values[:,1:].cumsum(0)/t[:,None]
            assert np.allclose(values[-1],[endpoints['burn'],endpoints['exploration'],endpoints['coverage']])
            episodes.append(values)
        mu=np.mean(episodes,axis=0)
        for j,axis in enumerate(axs):
            axis.plot(t,mu[:,j] if j==0 else 100*mu[:,j],color=color,label=label,
                      lw=2.4 if arm==model else 1.65)
    for axis,title in zip(axs,['Fire-affected cells','Mean exploration (%)','Mean coverage (%)']):
        axis.set(xlabel='Simulation step',title=title,xlim=(0,600))
        axis.grid(axis='y',lw=.55,alpha=.3);axis.spines[['top','right']].set_visible(False)
    axs[0].legend(loc='best',frameon=False,fontsize=8)
    service='Natural variable latency' if band==-1 else f'Delay band {band}'
    fig.suptitle(f'{service} · {len(seeds)} paired development scenes · {model}',fontsize=12)
    name=f'{model}_curves_{band}_{seeds[0]}_{seeds[-1]}.png'
    fig.savefig(destination/name,dpi=175);plt.close(fig)
    return destination/name


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('model');ap.add_argument('--seeds',nargs='+',type=int,required=True)
    ap.add_argument('--band',type=int,default=-1);args=ap.parse_args()
    print(draw(args.model,args.seeds,args.band))
