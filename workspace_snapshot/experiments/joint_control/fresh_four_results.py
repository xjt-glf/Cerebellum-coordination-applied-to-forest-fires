"""Export paired endpoints and time series from the three fresh development scenes."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .fresh_four import ROOT, SEEDS, MODES
from .three_action_report import csv_file
from .train import sha
from .three_action import ACTIONS

def read(path):
    return json.loads(path.read_text())

def main():
    labels=['RL','H3','Always LLM','Frozen PPO gate']
    colors=['#666575','#a78622','#dc7136','#007f88']
    endpoints, series=[],[]
    prompts={p['ticket']:p for p in map(json.loads,(ROOT/'public_prompts.jsonl').read_text().splitlines())}
    answers={a['ticket']:a for a in map(json.loads,(ROOT/'responses.jsonl').read_text().splitlines())}
    assert answers.keys()==prompts.keys()
    for k,p in prompts.items():
        assert sha({n:p[n] for n in ('protocol_version','frame')})==p['context_sha256']==answers[k]['context_sha256']
    fig,axes=plt.subplots(3,3,figsize=(12,8.6),sharex=True)
    for i,seed in enumerate(SEEDS):
        initials=set()
        for j,mode in enumerate(MODES):
            folder=ROOT/'private'/f'{seed}-{mode}-{1005+i}'
            m=read(folder/'metrics.json'); ss=read(folder/'eval_steps.json'); q=read(folder/'requests.json')
            initials.add(m['initial_state_sha256']); assert [s['t'] for s in ss]==list(range(1,601))
            assert len(q)==m['requests'] and ss[-1]['burned']==m['burned_cells']
            for request in q: assert sha(answers[request['ticket']])==request['response_sha256']
            if j<2: assert not q and m['policy_hash']==('fixed_h3' if j==1 else 'frozen_allocator_rl')
            else: assert all(v['action']==1 for v in read(folder/'validator_transitions.json'))
            y=np.array([[s['burned'],s['exploration'],s['coverage']] for s in ss]); y[:,1:]=np.cumsum(y[:,1:],axis=0)/np.arange(1,601)[:,None]
            assert np.allclose(y[-1,1:],[m['mean_exploration'],m['cov_mean']])
            endpoints.append(dict(seed=seed,method=labels[j],burned=m['burned_cells'],initial=m['initial_burn'],exploration=m['mean_exploration'],coverage=m['cov_mean'],fusion=m['fusion'],requests=len(q),adopted=m['adopted'],mean_sampled_delay=np.mean([r['private_sample']['delay'] for r in q]) if q else ''))
            for t,row in enumerate(y,1): series.append(dict(seed=seed,method=labels[j],step=t,burned=int(row[0]),mean_exploration=row[1],mean_coverage=row[2]))
            for col,ax in enumerate(axes[i]):
                ax.plot(range(1,601),y[:,col]*(100 if col else 1),label=labels[j],color=colors[j],ls=[':','-.','--','-'][j],lw=1.8)
                ax.grid(alpha=.12);ax.spines[['right','top']].set_visible(False)
                if i==0: ax.set_title(['Fire-affected cells','Mean exploration (%)','Mean coverage (%)'][col])
                if col==0: ax.set_ylabel(str(seed))
                if i==2: ax.set_xlabel('Simulation step')
        assert len(initials)==1
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False); fig.tight_layout(rect=(0,0,1,.95))
    fig.savefig(ROOT/'three_scene_lines.png',dpi=180);fig.savefig(ROOT/'three_scene_lines.pdf');plt.close(fig)
    csv_file(ROOT/'comparison.csv',endpoints); csv_file(ROOT/'curves.csv',series)
    print(json.dumps(endpoints))
if __name__=='__main__':main()
