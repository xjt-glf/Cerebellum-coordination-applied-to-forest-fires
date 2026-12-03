"""New training scenes with long service times, keeping the three-option executor frozen."""
import argparse
from .targeted import stochastic,update
from .screen import batch
from .core import ROOT


def run(parent,name):
    behavior=f'{name}_sample'
    scenes=[(19148001+i,4 if i%3!=1 else 3,0) for i in range(8)]
    stochastic(parent,behavior,epsilon=.08)
    batch([(*spec,a) for spec in scenes for a in [behavior,'rl','h3','always']],3)
    if not (ROOT/'models'/f'{name}.pt').exists():update(behavior,name,scenes,time_credit=True)
    batch([(s,b,0,name) for b in [4,0,-1] for s in range(19241001,19241009)],3)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('parent');ap.add_argument('name')
    args=ap.parse_args();run(args.parent,args.name)
