"""Render the paired scenario comparison from the audited summary."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path('research_outputs/complementarity_pilot_20261104');d=json.loads((p/'paired_summary.json').read_text());rows=d['pairwise']['codex_minus_rl']['by_seed']
fig,ax=plt.subplots(figsize=(11,5.6)); colors=['#2b6f9b' if r['burned_delta']<0 else '#d28039' for r in rows]
x=list(range(12));ax.bar(x,[r['burned_delta'] for r in rows],color=colors,width=.72)
ax.set_ylim(-60,125);ax.axhline(0,color='#29384a',linewidth=1);ax.set_xticks(x,[str(r['seed'])[-2:] for r in rows]);ax.set_xlabel('Scenario seed suffix (19000000–19000011)');ax.set_ylabel('Codex minus RL: cumulative burned cells');ax.set_title('Exploratory paired comparison: Codex vs RL',fontsize=15,weight='bold',loc='left');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
for i,r in enumerate(rows):
 v=r['burned_delta'];ax.annotate(f'{v:+d}',(i,v),xytext=(0,5 if v>=0 else -13),textcoords='offset points',ha='center',fontsize=9)
fig.text(.08,.03,'Lower than 0 favors Codex; higher than 0 favors RL. 12 paired development scenarios.\nZero simulated LLM delay; Codex was not blinded; same shared target rules and low-level actor.',fontsize=9,color='#52606d')
fig.tight_layout(rect=(0,.12,1,1));fig.savefig(p/'codex_vs_rl_paired.png',dpi=180);plt.close(fig)
