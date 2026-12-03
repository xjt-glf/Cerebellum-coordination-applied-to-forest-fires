import os
from pathlib import Path
from ..joint_control.return_gate import screen
from ..joint_control.return_gate.core import ROOT as GATE_ROOT
from ..joint_control.return_gate.deploy import FrozenGate
from ..joint_control.return_gate.sealed import REGISTRY
from ..joint_control.fire_gate import planner
from ..joint_control.fire_gate.protocol import read,atomic,digest
from .station import ROOT

GATE_SHA='324222b2da89beaf005153ccd5eddd339c4b50395356a3e048e417427d18cf29'
PREVIOUS=GATE_ROOT/'sol'
STATION=ROOT/'sol'
SEEDS=tuple(read(REGISTRY)['sealed_test_seeds'])
REPEATS=range(3)
LIVE_OBTAIN=screen.obtain


def obtain(frame,ticket):
    public=planner.visible(frame);h=planner.key(public)
    source=PREVIOUS/'answers'/h
    if source.is_file():
        ans=read(source)
        assert ans['hash']==h==planner.key(ans['observation']) and ans['author_model']=='gpt-6.1-sol'
        return h,ans['plan']
    screen.STORE=STATION
    return LIVE_OBTAIN(frame,ticket)


def baseline(seed,band,rep,arm):
    if arm=='rl' or band==-1:
        return PREVIOUS/'runs'/f'{seed}_-1_{rep}_{arm}'
    return STATION/'runs'/f'{seed}_{band}_{rep}_{arm}'


def gate():
    g=FrozenGate();assert g.sha256==GATE_SHA
    return g
