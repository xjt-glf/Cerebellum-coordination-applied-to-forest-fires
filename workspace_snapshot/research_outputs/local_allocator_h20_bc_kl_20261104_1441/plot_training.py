import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
colors=['#2864A0','#B57920','#A54C7B']; markers=['o','s','^']
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.grid':True,'grid.alpha':.18})
fig,axs=plt.subplots(2,2,figsize=(12,8))
fields=[('mean_burned','Training batch mean cumulative burned cells'),('entropy','Policy entropy (nats)'),('value_loss','Critic loss'),('clip_fraction','PPO clip fraction')]
for j,s in enumerate([5401,5402,5403]):
 rows=[json.loads(l) for l in (P/f'conservative_s{s}/updates.jsonl').read_text().splitlines()]
 rows=[r for r in rows if r['episodes']<=64]
 assert len(rows)==8
 for ax,(field,title) in zip(axs.flat,fields):
  ax.plot([r['episodes'] for r in rows],[r[field] for r in rows],color=colors[j],marker=markers[j],label=f'Seed {s}',lw=1.8,ms=4)
  ax.set(title=title,xlabel='Completed training episodes',xticks=list(range(8,65,8)))
axs[0,0].set_ylabel('Cells (lower is better)');axs[0,1].set_ylabel('Nats');axs[1,0].set_ylabel('Loss');axs[1,1].set_ylabel('Fraction');axs[0,0].legend(frameon=False)
fig.suptitle('BC + KL-MAPPO training | 64 new episodes / 8 updates per seed',fontsize=15)
fig.text(.5,.015,'Source: conservative_s*/updates.jsonl. Raw batch means; batches use different scenarios.\nShared BC initialization; 68-episode recovery check excluded. These are training metrics, not evaluation gains.',ha='center',fontsize=10,color='#555555')
fig.tight_layout(rect=[0,.075,1,.95]);fig.savefig(P/'training_curves.png',dpi=170);plt.close(fig)
R=json.loads((P/'test_paired_results.json').read_text())
fig,ax=plt.subplots(figsize=(10,6))
for j,s in enumerate([5401,5402,5403]):
 rows=R[f'test_s{s}.jsonl']; x=[n+(j-1)*.16 for n in [3,4,5,6]]
 means=[rows[str(n)]['metrics']['burned_cells']['paired_mean'] for n in [3,4,5,6]]
 ci=[rows[str(n)]['metrics']['burned_cells']['paired_95ci'] for n in [3,4,5,6]]
 ax.errorbar(x,means,yerr=[[v-a for v,(a,b) in zip(means,ci)],[b-v for v,(a,b) in zip(means,ci)]],color=colors[j],marker=markers[j],linestyle='none',capsize=4,label=f'Seed {s}',ms=7)
ax.axhline(0,color='#333333',lw=1.2)
ax.set(xticks=[3,4,5,6],xlabel='UAV count',ylabel='Burned cells: model minus H3',title='New test scenarios | 30 paired scenes per UAV count')
ax.legend(frameon=False);fig.text(.5,.02,'Points: paired mean differences. Bars: 95% scene-bootstrap intervals.\nBelow zero favors the model; above zero favors H3. Source: test_paired_results.json.',ha='center',fontsize=10,color='#555555')
fig.tight_layout(rect=[0,.09,1,1]);fig.savefig(P/'heldout_paired_burn.png',dpi=170);plt.close(fig)
print(P/'training_curves.png');print(P/'heldout_paired_burn.png')
