"""Resume training stages without using evaluation-panel outcomes for model selection."""
import argparse
import time
from .common import ROOT,read
from .train import warm,ppo,PPO_SEEDS
from .evaluate import dev,freeze,MANIFEST
import torch


def ready(file):
    return (ROOT/file).is_file()


def main(workers):
    torch.set_num_threads(1)
    while not ready('train/initial_ppo.json'):
        time.sleep(10)
    if not ready('dev/initial_ppo.json'):dev('initial_ppo',workers)
    while (len(list((ROOT/'train').glob('fork_*_local/forks.json')))<48 or
           len(list((ROOT/'train').glob('fork_*_policy/forks.json')))<16):
        time.sleep(10)
    if not ready('train/matched_warm.json'):warm('matched_warm',True)
    if not ready('train/matched_ppo1.json'):
        ppo('matched_warm','matched_ppo1',PPO_SEEDS[8:16],workers)
    if not ready('train/matched_ppo2.json'):
        ppo('matched_ppo1','matched_ppo2',PPO_SEEDS[16:24],workers)
    for name in ('matched_ppo1','matched_ppo2'):
        if not ready(f'dev/{name}.json'):dev(name,workers)
    print('development comparison ready',flush=True)
    for name in ('initial_ppo','matched_ppo1','matched_ppo2'):
        d=read(ROOT/'dev'/f'{name}.json');print(name,d['strict_scene_wins'],d['mean_delta'],flush=True)
    # Coordinator reviews independent development before freezing; formal data cannot tune the model.

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);a=p.parse_args();main(a.workers)
