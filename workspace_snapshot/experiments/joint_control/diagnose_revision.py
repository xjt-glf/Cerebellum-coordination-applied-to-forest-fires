"""Post-hoc diagnostics of completed runs; never used as a planner observation."""
import copy
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import cloudpickle
import numpy as np
import torch
from . import train,models
from ..mac_gate import run
from ..mac_gate.model import advantages
from ..mac_gate.runtime import actors,execute,restore_rng,rng_state
from ..mac_gate.latency import timing

OUT=train.REPO/'output/joint_control_revision_20261117'

def main():
    torch.set_num_threads(1)
    old=train.ROOT
    metrics=[json.loads(s) for s in (old/'private/metrics.jsonl').read_text().splitlines()]
    trainms=[m for m in metrics if m['phase']=='train']
    result={'seed_selection':[19030001,19030008,19030000],
        'seed_selection_reason':'Known failures fixed before revised training; regression tests, not unseen generalization.'}
    (OUT/'diagnostics').mkdir(parents=True,exist_ok=True)
    run.atomic(OUT/'preregister.json',result)
    probes={}
    for name,key,filename in [('gate','6d705fb4af','transitions'),('validator','6d705fb4af','validator_transitions')]:
        rows=json.loads((old/'private'/key/f'{filename}.json').read_text())
        probes[name]=[r for r in rows if (368<=r['t']<=478) or r['t']<130]
    history=[];advstats=[];gradstats=[]
    for j in range(9):
        ck=torch.load(old/('initial.pt' if j==0 else f'update_{j:03d}.pt'),map_location='cpu',weights_only=False)
        for name,cls in [('gate',models.Gate),('validator',models.Validator)]:
            net=cls();net.load_state_dict(ck[name]);net.eval()
            with torch.no_grad():
                x=torch.tensor([r['features'] for r in probes[name]])
                p=net(x)[0].softmax(-1)[:,1].tolist()
            history.extend(dict(update=j,model=name,t=r['t'],p=p0) for r,p0 in zip(probes[name],p))
            if j==8:continue
            ms=trainms[j*2:j*2+2];seqs=[json.loads((old/'private'/m['key']/('transitions.json' if name=='gate' else 'validator_transitions.json')).read_text()) for m in ms]
            rows=sum(seqs,[]);av=np.concatenate([advantages(s)[0] for s in seqs]);ret=np.concatenate([advantages(s)[1] for s in seqs]);norm=(av-av.mean())/(av.std()+1e-8)
            for early,label in [(lambda t:t<150,'early'),(lambda t:150<=t<350,'middle'),(lambda t:t>=350,'late')]:
                for a in [0,1]:
                    idx=[i for i,r in enumerate(rows) if early(r['t']) and r['action']==a]
                    advstats.append(dict(update=j+1,model=name,phase=label,action=a,n=len(idx),mean_adv=float(norm[idx].mean()) if idx else None,mean_return=float(ret[idx].mean()) if idx else None))
            x=torch.tensor([r['features'] for r in rows]);actions=torch.tensor([r['action'] for r in rows]);rr=torch.tensor(ret)
            # Actual first-step policy/value gradient contributions on shared encoders.
            logits,v=net(x);lp=torch.distributions.Categorical(logits=logits).log_prob(actions)
            enc=[p for n,p in net.named_parameters() if p.requires_grad and not n.startswith(('actor.','critic.'))]
            pg=-(lp*torch.tensor(norm)).mean();vl=.5*(v-rr).square().mean()
            gp=torch.autograd.grad(pg,enc,retain_graph=True,allow_unused=True)
            gv=torch.autograd.grad(vl,enc,allow_unused=True)
            gp=torch.cat([g.flatten() for g in gp if g is not None]);gv=torch.cat([g.flatten() for g in gv if g is not None])
            gradstats.append(dict(update=j+1,model=name,policy_gradient_norm=float(gp.norm()),value_gradient_norm=float(gv.norm()),cosine=float(torch.dot(gp,gv)/(gp.norm()*gv.norm()+1e-12))))
    result.update(checkpoint_probability_history=history,normalized_advantage=advstats,shared_encoder_gradients=gradstats)
    # Exact prefix replay then paired one-cycle accept/reject interventions.
    ck=torch.load(old/'frozen.pt',map_location='cpu',weights_only=False)
    gate=models.Gate();gate.load_state_dict(ck['gate']);validator=models.Validator();validator.load_state_dict(ck['validator'])
    driver=SimpleNamespace(gate=gate,validator=validator,updates=8)
    answers={a['ticket']:a for a in map(json.loads,(old/'responses.jsonl').read_text().splitlines())}
    low,high=actors();e=train.Episode(19030001,'learned',2010,low,high);branches=[]
    with tempfile.TemporaryDirectory() as tmp,patch.object(train,'ROOT',Path(tmp)):
        while e.env.w.t<368:
            e.advance(driver)
            if not e.pending:break
            pub=e.pending['public'];answer=answers[pub['ticket']]
            assert pub['context_sha256']==answer['context_sha256']
            if pub['frame']['t'] in [0,36,76,243]:
                restore_rng(e.rng);snap=cloudpickle.dumps(e)
                tm=timing(pub['frame']['t'],e.pending['sample']['delay'],e.pending['sample']['failure'])
                for a in [0,1]:
                    b=cloudpickle.loads(snap);restore_rng(b.rng)
                    b.background(tm['wait'],pub['frame'],phase='waiting');start=b.env.w.t
                    startburn=b.fb.eval_steps[-1]['burned'];startcov=len(b.fb.eval_steps)
                    if a:
                        b.last_adopted=start;b.adopted+=1;b.has_llm=True;b.last_result=1
                        execute(b.env,answer['plan']['uavs'],20,people=answer['plan'].get('people',[]),phase='diagnostic_accept')
                    else:b.background(20,phase='diagnostic_reject')
                    steps=b.fb.eval_steps[startcov:]
                    branches.append(dict(request_t=pub['frame']['t'],arrival_t=start,action=a,horizon=20,
                        new_burn=steps[-1]['burned']-startburn,coverage=float(np.mean([s['coverage'] for s in steps])),
                        exploration=float(np.mean([s['exploration'] for s in steps])),
                        reward=sum(s['reward'] for s in b.reward_steps[start:])))
                    b.env.close()
            e.respond(answer,driver)
        assert e.env.w.t==368
        (OUT/'diagnostics/gap368.pkl').write_bytes(cloudpickle.dumps(e))
        run.atomic(OUT/'diagnostics/gap368_public.json',e.peek())
        e.env.close()
    result['paired_20_step_validator_interventions']=branches
    run.atomic(OUT/'diagnostics/root_cause.json',result)
    print(run.dumps({'paired_interventions':branches,'gradients':gradstats,'advantages':advstats[:12]}))

if __name__=='__main__':main()
