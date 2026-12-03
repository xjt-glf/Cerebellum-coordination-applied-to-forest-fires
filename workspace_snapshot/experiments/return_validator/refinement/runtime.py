from .. import common,engine
from .station import ROOT
from ...joint_control.fire_gate import planner
from ...joint_control.return_gate import screen
from ...joint_control.fire_gate.protocol import read,atomic,digest

STORE=ROOT/'sol'

def obtain(frame,ticket):
    public=planner.visible(frame)
    h=planner.key(public)
    for src in (common.STATION,common.PREVIOUS):
        path=src/'answers'/h
        if path.exists():
            ans=read(path)
            assert ans['hash']==h==planner.key(ans['observation']) and ans['author_model']=='gpt-6.1-sol'
            return h,ans['plan']
    screen.STORE=STORE
    return common.LIVE_OBTAIN(frame,'refine_'+ticket)


def configure():
    engine.obtain=obtain
