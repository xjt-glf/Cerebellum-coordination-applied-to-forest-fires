"""Interactive Codex-controlled 12-scene pilot. Input is one JSON array of actions per round.

No fire ground truth or outcome metrics are printed until all decisions finish.
"""
import collections, hashlib, json, random, sys
from pathlib import Path
import numpy as np
import torch
from experiments.local_allocator.environment import DistributedAllocatorEnv, frozen_actor

OUT=Path('research_outputs/complementarity_pilot_20261104');SEEDS=list(range(19000000,19000012));N=4

def state(): return random.getstate(),np.random.get_state(),torch.get_rng_state()
def set_state(s): random.setstate(s[0]);np.random.set_state(s[1]);torch.set_rng_state(s[2])
def serial(o): return {k:np.asarray(v).tolist() for k,v in o.items()}

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 (OUT/'evaluation'/'pilot_codex').mkdir(parents=True,exist_ok=True)
 if (OUT/'codex_decisions.jsonl').exists():raise SystemExit('existing decisions; choose a fresh output')
 torch.set_num_threads(1);low=frozen_actor();runs=[]
 for seed in SEEDS:
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
  env=DistributedAllocatorEnv(seed,N,low,trajectory=str(OUT/'evaluation'/'pilot_codex'/f'n4_s{seed}.jsonl.gz'))
  runs.append([env,state()])
 print('READY 12 scenarios, 30 windows. Reply with a JSON array of 12 arrays, each 4 actions 0 explore / 1 relay / 2 charge, in seed order.',flush=True)
 for k in range(30):
  summaries=[]; allobs=[]
  for env,rng in runs:
   set_state(rng);snapshot=env.snapshot(); local,_=env.observations()
   allobs.append({'seed':env.seed,'t':env.w.t,'snapshot':snapshot,'local_obs':[serial(o) for o in local]})
   u=[]
   for i, (v,ob) in enumerate(zip(snapshot['uavs'],local)):
    z=ob['self'];u.append({'id':i,'pos':v['pos'],'energy':round(v['energy']), 'return_margin':round(float(z[3])*600), 'task':v['task'],'order':v['order'],'valid':v['valid'],'stalled':bool(z[14]),'target_progress':round(float(z[17])*100,1),'unique_cov':round(float(z[22]),2)})
   persons=[{'id':p['id'],'pos':p['pos'],'covered':p['covered'],'aoi':p['aoi'],'uavs':p['coverage_uavs']} for p in snapshot['persons'] if not p['covered'] or p['aoi']>0]
   c=local[0]['context']; regions=sorted(snapshot['regions'],key=lambda r:-r['unknown'])[:3]
   compact=[(z['id'],z['pos'],z['energy'],z['return_margin'],z['task'],z['valid'],z['stalled'],z['unique_cov'],z['order']['rescuer_id'],z['target_progress']) for z in u]
   summaries.append({'s':env.seed,'t':env.w.t,'u_id_pos_energy_margin_task_valid_stalled_unique_person_progress':compact,'uncovered_count':len(persons),'uncovered_sample':persons[:2],'coverage':round(float(c[4]),2),'explored':round(float(c[2]),2),'known_fire':round(float(c[9]),3),'clusters':round(float(c[8])*25),'regions':[(r['id'],r['unknown'],r['fire']) for r in regions]})
   runs[SEEDS.index(env.seed)][1]=state()
  with (OUT/'codex_observations.jsonl').open('a') as f:
   for x in allobs:f.write(json.dumps(x,separators=(',',':'))+'\n')
  print('ROUND '+str(k)+' '+json.dumps(summaries,separators=(',',':')),flush=True)
  raw=sys.stdin.readline()
  if not raw: raise RuntimeError('controller disconnected; episode incomplete')
  batch=json.loads(raw)
  if len(batch)!=len(runs) or any(len(a)!=N or any(not isinstance(x,int) or x not in (0,1,2) for x in a) for a in batch):raise ValueError('invalid batch')
  for j,((env,rng),actions) in enumerate(zip(runs,batch)):
   set_state(rng)
   digest=hashlib.sha256(json.dumps(allobs[j],sort_keys=True,separators=(',',':')).encode()).hexdigest()
   with (OUT/'codex_decisions.jsonl').open('a') as f:f.write(json.dumps({'seed':env.seed,'t':env.w.t,'actions':actions,'observation_hash':digest,'controller':'codex','pure':True})+'\n')
   _,done=env.step(actions,{'task_source':'codex','observation_hash':digest,'run_id':'pilot_codex'})
   runs[j][1]=state()
   if done!=(k==29):raise RuntimeError('unexpected termination')
 out=OUT/'pilot_codex.jsonl'
 with out.open('w') as f:
  for env,rng in runs:
   set_state(rng);m=dict(env.metrics(),kind='codex',zero_simulated_delay=True,no_fallback=True)
   f.write(json.dumps(m,ensure_ascii=False)+'\n');env.close()
 print('COMPLETE: 12 full episodes. Results saved.',flush=True)
if __name__=='__main__':main()
