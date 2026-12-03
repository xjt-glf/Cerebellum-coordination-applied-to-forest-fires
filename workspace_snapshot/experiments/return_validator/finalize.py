"""Audit the full registered panel before releasing the six tables and stopping planning."""
from pathlib import Path
import time
from .common import ROOT,STATION
from .report import completion,publish


def finalize():
    while not completion():
        if (STATION/'PLANNING_PAUSED').exists():
            return
        time.sleep(45)
    publish()
    assert (ROOT/'audit/final.json').is_file()
    marker=STATION/'PLANNING_COMPLETE'
    marker.write_text('All registered trajectories were completed, scored, and audited.\n')


if __name__=='__main__':finalize()
