"""Verify all run, response and timing records before exporting paired outcomes."""
import csv
import json
from collections import Counter, defaultdict
from statistics import mean
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
from rollout import PROFILES, OUT, trial, digest
from planner_io import decode
from workspace_snapshot.experiments.joint_control import gate20_four_report as previous

def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]

def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def main():
    trial.OUT=OUT
    config=json.loads((OUT/'protocol.json').read_text())
    assert digest(OUT/'policy_2.pt')==config['checkpoint_sha256']==digest(trial.SOURCE/'policy_2.pt')
    frozen=trial.torch.load(OUT/'policy_2.pt',map_location='cpu',weights_only=False)['policy_hash']
    figs,axes=plt.subplots(4,3,figsize=(12,10),sharex=True,layout='constrained')
    rows=[];logs=[];paired=[];used=set();by_profile=defaultdict(list)
    for i,(seed,profile) in enumerate(PROFILES.items()):
        trial.PROFILE=profile;regime='low' if profile==0 else 'high'
        by_arm={}
        for arm in trial.ARMS:
            row,steps=previous.audit(seed,arm)
            row.update(delay_regime=regime,profile=profile)
            dest=OUT/'runs'/f'{seed}_{arm}'
            private=next((dest/'private').iterdir())
            requests=json.loads((private/'requests.json').read_text())
            if requests:
                assert row['policy_hash']==frozen
                for p,a,q in zip(lines(dest/'public_prompts.jsonl'),lines(dest/'responses.jsonl'),requests,strict=True):
                    h=p['context_sha256'];v=json.loads((OUT/'answers'/h).read_text())
                    assert v['hash']==h and v['source']=='direct explicit command' and trial.train.sha(a)==q['response_sha256']
                    assert decode(v['command'],v['plan']['review'])==v['plan']==a['plan']
                    used.add(h)
                    by_profile[regime].append(q['private_sample']['delay'])
                    logs.append(dict(seed=seed,arm=arm,ticket=q['ticket'],snapshot_t=q['snapshot_t'],
                        public_context_sha256=h,explicit_command=v['command'],reason=v['plan']['review'],
                        sampled_delay=q['private_sample']['delay'],wait=q['wait'],status=q['status'],adopted=q['adopted']))
            x=np.arange(1,len(steps)+1)
            for j,metric in enumerate(['burned','exploration','coverage']):
                y=[s[metric] for s in steps]
                if j:y=np.cumsum(y)/x*100
                ax=axes[i,j]
                ax.plot(x,y,color=previous.COLORS[arm],ls={'rl':':','h3':'-.','reference':'--','policy':'-'}[arm],lw=1.65,label=previous.LABELS[arm])
                ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.16)
                if i==0:ax.set_title(['Fire-affected cells','Mean exploration (%)','Mean coverage (%)'][j])
                if j==0:ax.set_ylabel(f'{seed}\n{regime.capitalize()} delay')
                if i==3:ax.set_xlabel('Simulation step')
            rows.append(row);by_arm[arm]=row
        assert len({v['initial_state_sha256'] for v in by_arm.values()})==1
        pr=by_arm['policy'];ref=by_arm['reference']
        paired.append(dict(seed=seed,delay_regime=regime,**{a:v['burned'] for a,v in by_arm.items()},
            gate_minus_always=pr['burned']-ref['burned'],gate_minus_rl=pr['burned']-by_arm['rl']['burned'],
            always_delay=ref['mean_sampled_delay'],gate_delay=pr['mean_sampled_delay']))
    assert used=={p.name for p in (OUT/'answers').iterdir()}
    write('four_arm_metrics.csv',rows);write('paired.csv',paired);write('planner_audit.csv',logs)
    handles,labels=axes[0,0].get_legend_handles_labels()
    figs.legend(handles,labels,loc='outside upper center',ncols=4,frameon=False)
    figs.savefig(OUT/'four_arm_curves.png',dpi=165);plt.close(figs)
    summary=dict(means={a:{k:mean(r[k] for r in rows if r['arm']==a) for k in ['burned','mean_exploration','mean_coverage','fusion','requests','adopted']} for a in trial.ARMS},
        paired=paired,unique_explicit_plans=len(used),requests=len(logs),status=Counter(l['status'] for l in logs),
        pooled_sampled_delay={k:mean(v) for k,v in by_profile.items()},same_initial_state_per_seed=True)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=1))
if __name__=='__main__':main()
