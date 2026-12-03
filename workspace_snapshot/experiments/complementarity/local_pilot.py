"""Run disjoint local-policy shards without passing tensor weights across processes."""
import argparse,json
from pathlib import Path
import torch
from experiments.local_allocator.runner import episode, init_worker

def main():
 p=argparse.ArgumentParser();p.add_argument('--seeds',required=True);p.add_argument('--kind',choices=('h3','mappo'),required=True);p.add_argument('--checkpoint');p.add_argument('--out',type=Path,required=True);p.add_argument('--shard',required=True);a=p.parse_args()
 a.out.mkdir(parents=True,exist_ok=True);target=a.out/f'{a.kind}_{a.shard}.jsonl'
 if target.exists(): raise SystemExit('shard output already exists')
 state=torch.load(a.checkpoint,map_location='cpu',weights_only=False) if a.checkpoint else {}
 init_worker()
 for seed in map(int,a.seeds.split(',')):
  job=dict(seed=seed,n=4,kind=a.kind,deterministic=True,actor=state.get('actor'),critic=state.get('critic'),threshold=300,relay_mode='one',train_seed=state.get('config',{}).get('seed',0),run_id='pilot_'+a.kind,trajectory=str(a.out/'evaluation'/('pilot_'+a.kind)/f'n4_s{seed}.jsonl.gz'))
  _,m=episode(job)
  with target.open('a') as f:f.write(json.dumps(m,ensure_ascii=False)+'\n')
  print(json.dumps({'kind':a.kind,'seed':seed,'burned':m['burned_cells']}),flush=True)
if __name__=='__main__':main()
