"""Inspect public snapshots and submit explicit plans written in the session."""
import sys
from .common import OUT,configure_planner
from ..fire_gate import planner
from ..fire_gate.protocol import atomic
configure_planner()
stage=sys.argv[1]
pending=planner.pending(stage)
if len(sys.argv)>2:
    for line in sys.stdin:
        k,raw,review=line.strip().split(';',2)
        item=pending[k];h=item['hash'];f=item['observation']
        atomic(OUT/stage/'answers'/h,dict(hash=h,raw=raw,review=review,observation=f,plan=planner.decode(f,raw,review)))
else:
    for item in sorted(pending.values(),key=lambda p:(p['observation']['t'],p['hash'])):
        planner.describe(item)
