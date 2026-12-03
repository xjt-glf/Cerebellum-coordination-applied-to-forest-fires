"""Summarize paired pilot metrics and audit trajectories."""
import gzip,json,hashlib
from pathlib import Path
import numpy as np
p=Path('research_outputs/complementarity_pilot_20261104')
def read(q):return [json.loads(s) for s in q.read_text().splitlines() if s.strip()]
sets={'codex':read(p/'pilot_codex.jsonl'),'rl':sum((read(x) for x in sorted(p.glob('mappo_*.jsonl'))),[]),'h3':read(p/'pilot_h3.jsonl')}
D={k:{r['seed']:r for r in v} for k,v in sets.items()}; seeds=list(range(19000000,19000012))
for k,items in D.items():
 assert len(items)==12 and set(items)==set(seeds)
 assert all(x['n']==4 and x['t']==600 and x['terminated'] and not x['truncated'] for x in items.values())
for seed in seeds:
 hashes=[]
 for name in ('pilot_codex','pilot_mappo','pilot_h3'):
  q=p/'evaluation'/name/f'n4_s{seed}.jsonl.gz'
  with gzip.open(q,'rt') as f: rec=[json.loads(s) for s in f]
  assert len(rec)==30 and [x['t'] for x in rec]==list(range(0,600,20))
  assert all(x['lowlevel_actor_hash']=='dfa5cdd0f4b673567c04220af9d82ee55f16920d55398a02471a0d535d59982e' for x in rec)
  hashes.append(rec[0]['public_snapshot_hash'])
 assert len(set(hashes))==1
metrics=['burned_cells','cov_mean','uav_cov_mean','aoi_p95','depleted','explored','switches']
out={'seeds':seeds,'count':12,'mean':{k:{m:float(np.mean([x[m] for x in v.values()])) for m in metrics} for k,v in D.items()},'actions':{k:[sum(x['action_counts'][i] for x in v.values()) for i in range(3)] for k,v in D.items()},'pairwise':{}}
for a,b in [('codex','rl'),('codex','h3'),('rl','h3')]:
 v={}
 for m in metrics:
  d=np.array([D[a][s][m]-D[b][s][m] for s in seeds],float);rng=np.random.default_rng(72081);bs=d[rng.integers(0,len(d),size=(20000,len(d)))].mean(1)
  v[m]={'mean_diff':float(d.mean()),'bootstrap_95':np.percentile(bs,[2.5,97.5]).tolist(),'less':int((d<0).sum()),'equal':int((d==0).sum()),'greater':int((d>0).sum())}
 v['by_seed']=[{'seed':s,'a_burned':D[a][s]['burned_cells'],'b_burned':D[b][s]['burned_cells'],'burned_delta':D[a][s]['burned_cells']-D[b][s]['burned_cells']} for s in seeds]
 out['pairwise'][a+'_minus_'+b]=v
(p/'paired_summary.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
print('AUDIT PASSED: 36 episodes × 30 windows; equal initial public snapshots; frozen low-level actor matches; paired summary saved.')
