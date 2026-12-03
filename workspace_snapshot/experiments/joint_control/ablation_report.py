"""Replay the two verifier interventions, then export the unfiltered pilot."""
import csv
import hashlib
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import cloudpickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

from . import ablation, audit, train
from ..mac_gate import run
from ..mac_gate.model import parameter_hash
from ..mac_gate.runtime import actors


def main():
    torch.set_num_threads(1)
    root=ablation.ROOT;out=root/'report';out.mkdir(exist_ok=True)
    d=cloudpickle.loads((root/'private/driver.pkl').read_bytes())
    assert all(e.done and e.env.w.t==600 for e in d.episodes)
    answers={a['ticket']:a for a in map(json.loads,(root/'responses.jsonl').read_text().splitlines())}
    low,high=actors();records=[]
    for original in d.episodes:
        e=ablation.Episode(original.seed,original.variant,original.index,low,high)
        with tempfile.TemporaryDirectory() as tmp,patch.object(train,'ROOT',Path(tmp)):
            while e.env.w.t<600:
                e.advance(d)
                if e.pending:e.respond(answers[e.pending['public']['ticket']],d)
            e.close_validator(terminal=True)
        for field in ['rows','validator_rows','request_log','reward_steps','execution_log','interventions']:
            assert getattr(e,field)==getattr(original,field),(e.variant,field)
        assert e.fb.eval_steps==original.fb.eval_steps
        digest=audit.assert_equivalent(e,original)
        records.append(dict(variant=e.variant,exact=True,steps=600,terminal_sha256=digest))
        e.env.close()
    # The two interventions may coincide. Treat this as one shared trajectory,
    # not as two independent replications of an effect.
    identical=d.episodes[0].fb.eval_steps==d.episodes[1].fb.eval_steps
    for kind,want in d.hashes.items():assert parameter_hash(getattr(d,kind))==want
    run.atomic(root/'replay_audit.json',dict(passed=True,trajectories=records,
        variants_identical_metric_trajectory=identical,weights_unchanged=True))
    sources=[(ablation.SOURCE,'4c25fe5094','Original stochastic verifier'),
             (root,d.episodes[0].key,'Verifier argmax'),
             (root,d.episodes[1].key,'Accept all legal returns'),
             (ablation.SOURCE,'874b69ea79','Always request LLM')]
    rows=[];curves=[]
    for path,key,label in sources:
        p=path/'private'/key
        m=json.loads((p/'metrics.json').read_text());qs=json.loads((p/'requests.json').read_text())
        vs=json.loads((p/'validator_transitions.json').read_text());ss=json.loads((p/'eval_steps.json').read_text())
        rows.append(dict(seed=m['seed'],method=label,burned_cells=m['burned_cells'],
            mean_exploration=m['mean_exploration'],mean_coverage=m['cov_mean'],requests=m['requests'],
            adopted=m['adopted'],rejected=m['rejected'],first_adoption=next(v['t'] for v in vs if v['action']),
            max_request_gap=max(b['snapshot_t']-a['snapshot_t'] for a,b in zip(qs,qs[1:])),source=str(p)))
        ce=cc=0.
        for i,s in enumerate(ss,1):
            ce+=s['exploration'];cc+=s['coverage']
            curves.append(dict(method=label,t=s['t'],burned=s['burned'],mean_exploration=ce/i,mean_coverage=cc/i))
    for name,rs in [('comparison',rows),('curves',curves)]:
        with (out/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,3,figsize=(13.4,4.1),layout='constrained')
    styles=[('#b84353','-',2),('#147f98','-',2.4),('#555555','--',1.3),('#d57831','-',2)]
    for (_,_,label),(color,ls,lw) in zip(sources,styles):
        cs=[c for c in curves if c['method']==label]
        for ax,k in zip(axs,['burned','mean_exploration','mean_coverage']):
            ax.plot([c['t'] for c in cs],[c[k]*(1 if k=='burned' else 100) for c in cs],
                color=color,ls=ls,lw=lw,label=label)
    for ax,title in zip(axs,['Cumulative fire-affected cells','Mean exploration (%)','Mean coverage (%)']):
        ax.set_title(title,fontsize=10);ax.set_xlabel('Simulation step');ax.set_xlim(0,600);ax.grid(alpha=.2)
    axs[0].legend(fontsize=7,loc='lower right');axs[1].set_ylim(0,100);axs[2].set_ylim(0,102)
    fig.suptitle('Seed 19030000 | Frozen gate and weights; verifier deployment ablation\nArgmax and accept-all trajectories coincide; one diagnostic seed, not a win-rate estimate',fontsize=11)
    fig.savefig(out/'ablation_lines.png',dpi=190);fig.savefig(out/'ablation_lines.pdf');plt.close(fig)
    digestfiles=[root/'preregister.json',root/'replay_audit.json',root/'responses.jsonl',root/'public_prompts.jsonl']
    digestfiles+=list(Path(__file__).parent.glob('*ablation*.py'))
    run.atomic(out/'artifact_hashes.json',{str(p.relative_to(train.REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in digestfiles})
    print(run.dumps(dict(passed=True,weights_unchanged=True,identical=identical,results=rows)))


if __name__=='__main__':main()
