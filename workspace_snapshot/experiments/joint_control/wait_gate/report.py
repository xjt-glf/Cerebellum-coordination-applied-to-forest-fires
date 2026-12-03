"""Validate held-out action coupling, exact timing, independent orders and paired metrics."""
import sys
from statistics import mean
import numpy as np
import torch
from .common import ARMS,HELDOUT,OUT
from .selector import WaitSelector
from ..fire_gate import report as previous
from ..fire_gate.protocol import digest,read,atomic
from ..three_action_model import Gate

def audit_decisions(seed, selector, net, canonical):
    root=OUT/'test'/'runs'/f'{seed}_policy'
    private=root/'private'/read(root/'result.json')['key']
    rows=read(private/'transitions.json')
    prompts={p['frame']['t']:p['frame'] for p in previous.lines(root/'public_prompts.jsonl')}
    rng=torch.Generator().manual_seed(seed+888)
    edits=[]
    for cycle,r in enumerate(rows):
        x=torch.tensor([r['features']]);mask=torch.tensor([r['mask']])
        with torch.no_grad():
            logits,_=net(x,mask)
            base=torch.distributions.Categorical(logits=logits).probs[0]
        proposal=int(torch.multinomial(base,1,generator=rng))
        assert (proposal==0)==(r['action']==0)
        assert abs(float(base[0])-r['probabilities'][0])<1e-6
        if proposal:
            frame=prompts[r['t']]
            if not canonical and r['t'] > 0:
                # UavOrder.to_dict() preserves tuple targets. JSON used by the
                # audit serializes them as lists. Recreate the recorded runtime.
                for order in frame['wait_candidates']['QH']:
                    if order.get('target') is not None:
                        order['target']=tuple(order['target'])
            chosen,p=selector.select(frame,base,proposal,seed,cycle)
            assert chosen==r['action'] and np.allclose(p.numpy(),r['probabilities'],atol=1e-6)
        mass=float(base[1]+base[2])
        edits.append(dict(seed=seed,t=r['t'],base_draw=proposal,selected=r['action'],p_local=float(base[0]),
            p_local_candidate=r['probabilities'][0],wait_choice_available=bool(r['mask'][1] and r['mask'][2]),
            conditional_rl_base=float(base[2])/mass if mass else '',
            conditional_rl_candidate=r['probabilities'][2]/mass if mass else ''))
    return edits

def main(canonical=False):
    global OUT
    selector_type=WaitSelector
    if canonical:
        from .repair import CORRECTED, CanonicalWaitSelector
        OUT=CORRECTED
        selector_type=CanonicalWaitSelector
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    torch.set_num_threads(1)
    previous.OUT=OUT
    ck=torch.load(OUT/'policy_2.pt',map_location='cpu',weights_only=False)
    frozen=read(OUT/'fit.json');assert frozen['checkpoint']==digest(OUT/'policy_2.pt')
    net=Gate();net.load_state_dict(ck['model']);net.eval();selector=selector_type(ck['wait_head'],ck['base_hash'])
    assert selector.policy_hash==frozen['policy_hash']
    rows=[];paired=[];logs=[];edits=[]
    fig,axes=plt.subplots(len(HELDOUT),3,figsize=(12,12),layout='constrained',sharex=True)
    labels=['RL','H3','Always request','Original PPO','PPO + learned wait']
    for i,(seed,band) in enumerate(HELDOUT.items()):
        by={}
        traces={}
        for arm,color,style,label in zip(ARMS,['#3d6590','#458563','#b77519','#8e719e','#af2843'],[':','-.','--',':','-'],labels):
            row,steps,detail=previous.audit('test',seed,arm,band)
            row['band']=f'{band*10}-{band*10+(10 if band==4 else 9)}'
            rows.append(row);by[arm]=row;logs.extend(detail)
            if arm in ('old','policy'):
                traces[arm]=steps
            if arm in ('old','policy'):
                assert row['actor_hash']==(selector.base_hash if arm=='old' else selector.policy_hash)
            t=np.arange(1,601)
            for j,k in enumerate(['burned','exploration','coverage']):
                ax=axes[i,j];v=np.array([s[k] for s in steps])
                ax.plot(t,v if j==0 else 100*np.cumsum(v)/t,label=label,color=color,ls=style,lw=1.6)
                ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.18)
                if j==0:ax.set_ylabel(f'{seed}\n{row["band"]} steps')
                if i==0:ax.set_title(['Fire-affected cells','Mean exploration (%)','Mean coverage (%)'][j])
                if i==len(HELDOUT)-1:ax.set_xlabel('Simulation step')
        assert len({x['initial'] for x in by.values()})==1
        decisions=audit_decisions(seed,selector,net,canonical);edits+=decisions
        paired.append(dict(seed=seed,delay=by['policy']['band'],**{k:r['burn'] for k,r in by.items()},
            diff_old=by['policy']['burn']-by['old']['burn'],diff_always=by['policy']['burn']-by['reference']['burn'],
            identical_metric_steps=sum(old==new for old,new in zip(traces['old'],traces['policy'],strict=True)),
            changed_waits=sum(r['base_draw']!=r['selected'] for r in decisions)))
    for file,items in [('paired.csv',paired),('all_metrics.csv',rows),('planner_audit.csv',logs),('decision_audit.csv',edits)]:
        previous.write(file,items)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside upper center',ncols=5,frameon=False)
    fig.savefig(OUT/'curves.png',dpi=150);plt.close(fig)
    means={a:{k:mean(r[k] for r in rows if r['arm']==a) for k in ['burn','requests','adopted','exploration','coverage','fusion']} for a in ARMS}
    atomic(OUT/'summary.json',dict(means=means,paired=paired,requested=len(logs),unique_public_observations=len({r['hash'] for r in logs}),checked_candidate_decisions=len(edits)))
    print(paired,means)
if __name__=='__main__':main(canonical='--canonical' in sys.argv[1:])
