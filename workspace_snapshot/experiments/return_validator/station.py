"""Blind planning station. Identical public requests share one immutable, directly authored order."""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from ..joint_control.return_gate.inbox import describe
from ..joint_control.fire_gate import planner

ROOT=Path(__file__).resolve().parents[3]/'output/return_validator_20261118'
DIRECTORY=ROOT/'sol'
LEASES=DIRECTORY/'claims'


def pending():
    out={}
    for f in (DIRECTORY/'inbox').iterdir():
        if f.suffix=='.partial':continue
        try:packet=json.loads(f.read_text())
        except FileNotFoundError:continue
        h=packet['hash']
        if not (DIRECTORY/'answers'/h).exists():out[h[:12]]=packet
    return out


def acquire(h,slot):
    p=LEASES/h
    try:
        age=time.time()-p.stat().st_mtime
        if age<=55:return p.read_text()==str(slot)
        p.unlink(missing_ok=True)
    except FileNotFoundError:pass
    try:
        with p.open('x') as f:f.write(str(slot))
        return True
    except FileExistsError:return False


def take(slot):
    items=list(pending().values())
    items.sort(key=lambda p:(int(p['hash'][:8],16)%3!=slot,p['observation']['t'],p['hash']))
    chosen=[]
    for it in items:
        if acquire(it['hash'],slot):chosen.append(it)
        if len(chosen)==8:break
    return chosen


def submit(slot):
    items=pending()
    answers=DIRECTORY/'answers'
    for line in sys.stdin:
        if not line.strip():continue
        prefix,raw=line.strip().split(';',1)
        if prefix not in items:
            if len(prefix)==12 and all(c in '0123456789abcdef' for c in prefix) and any(answers.glob(prefix+'*')):
                continue
            raise KeyError(prefix)
        packet=items[prefix]
        plan=planner.decode(packet['observation'],raw,'Direct GPT-6.1 Sol planner order')
        h=packet['hash']
        assert h==planner.key(packet['observation'])
        path=answers/h
        tmp=answers/f'.{h}.{os.getpid()}.partial'
        tmp.write_text(json.dumps(dict(**packet,raw=raw,plan=plan,author_model='gpt-6.1-sol',
                                       shard=int(h[:8],16)%3,author_slot=slot)))
        try:os.link(tmp,path)
        except FileExistsError:pass
        finally:
            tmp.unlink()
            (LEASES/h).unlink(missing_ok=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('slot',type=int,choices=range(3))
    p.add_argument('mode',choices=['read','send','detail']);p.add_argument('hash',nargs='?')
    p.add_argument('--wait',type=int,default=0);a=p.parse_args()
    LEASES.mkdir(exist_ok=True)
    if (DIRECTORY/'PLANNING_PAUSED').exists():print('PLANNING_PAUSED');return
    if a.mode=='send':submit(a.slot);return
    if a.mode=='detail':
        print(json.dumps(pending()[a.hash]['observation'],ensure_ascii=False));return
    end=time.monotonic()+min(45,a.wait)
    while True:
        if (DIRECTORY/'PLANNING_PAUSED').exists():print('PLANNING_PAUSED');return
        if (DIRECTORY/'PLANNING_COMPLETE').exists():print('PLANNING_COMPLETE');return
        chosen=take(a.slot)
        if chosen or time.monotonic()>=end:break
        time.sleep(.4)
    for packet in chosen:describe(packet['hash'][:12],packet['observation'])


if __name__=='__main__':main()
