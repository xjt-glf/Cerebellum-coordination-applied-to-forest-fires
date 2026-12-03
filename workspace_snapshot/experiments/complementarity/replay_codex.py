"""Replay recorded Codex task decisions from a clean environment."""
import json,random
from pathlib import Path
import numpy as np
import torch
from experiments.local_allocator.environment import DistributedAllocatorEnv,frozen_actor

p=Path('research_outputs/complementarity_pilot_20261104')
rows=[json.loads(s) for s in (p/'codex_decisions.jsonl').read_text().splitlines()]
orig={x['seed']:x for x in map(json.loads,(p/'pilot_codex.jsonl').read_text().splitlines())}
torch.set_num_threads(1);low=frozen_actor()
for seed in [19000000,19000006,19000011]:
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);e=DistributedAllocatorEnv(seed,4,low)
 for x in [r for r in rows if r['seed']==seed]:
  assert e.w.t==x['t'];e.observations();e.step(x['actions'])
 got=e.metrics();keys=['t','burned_cells','burning_cells','burned_out_cells','extinguished_cells','explored','cov_mean','uav_cov_mean','aoi_p95','longest_disconnect','depleted','action_counts','sync_events']
 bad={k:[got[k],orig[seed][k]] for k in keys if got[k]!=orig[seed][k]}
 e.close()
 print(json.dumps({'seed':seed,'replay_matches':not bad,'differences':bad},ensure_ascii=False),flush=True)
 if bad:raise SystemExit(1)
