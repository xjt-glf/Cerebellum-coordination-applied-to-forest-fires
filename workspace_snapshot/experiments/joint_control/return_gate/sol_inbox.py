"""Isolated planner station. No seeds, methods, truth, rewards or drafts are served."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from .inbox import describe
from ..fire_gate import planner

DIRECTORY=Path(__file__).resolve().parents[4]/'output/return_gate_20261118/sol'
for name in ['answers','inbox','runs']:(DIRECTORY/name).mkdir(exist_ok=True,parents=True)


def items(shard):
    result={}
    for p in (DIRECTORY/'inbox').iterdir():
        if p.suffix=='.partial':continue
        try:data=json.loads(p.read_text())
        except FileNotFoundError:continue
        h=data['hash']
        if int(h[:8],16)%3==shard and not (DIRECTORY/'answers'/h).exists():result[h[:12]]=data
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('shard',type=int,choices=range(3));ap.add_argument('mode',choices=['read','send','detail'])
    ap.add_argument('hash',nargs='?');ap.add_argument('--wait',type=int,default=0)
    args=ap.parse_args()
    pending=items(args.shard)
    if args.mode=='read':
        end=time.monotonic()+min(45,args.wait)
        while not pending and time.monotonic()<end and not (DIRECTORY/'PLANNING_COMPLETE').exists():
            time.sleep(.4);pending=items(args.shard)
        if (DIRECTORY/'PLANNING_COMPLETE').exists():print('PLANNING_COMPLETE')
        for h,q in sorted(pending.items(),key=lambda kv:(kv[1]['observation']['t'],kv[0])):describe(h,q['observation'])
    elif args.mode=='detail':
        print(json.dumps(pending[args.hash]['observation'],ensure_ascii=False))
    else:
        for line in sys.stdin:
            if not line.strip():continue
            h,orders=line.strip().split(';',1)
            q=pending[h];obs=q['observation'];plan=planner.decode(obs,orders,'Direct GPT-6.1 Sol planner order')
            path=DIRECTORY/'answers'/q['hash']
            tmp=path.with_suffix(f'.{os.getpid()}.partial')
            tmp.write_text(json.dumps(dict(**q,raw=orders,plan=plan,author_model='gpt-6.1-sol',shard=args.shard)))
            tmp.replace(path)


if __name__=='__main__':main()
