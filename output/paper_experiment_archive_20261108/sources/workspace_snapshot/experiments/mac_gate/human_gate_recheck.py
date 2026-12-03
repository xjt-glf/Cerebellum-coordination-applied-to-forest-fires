"""One preselected failure-case rerun, with manually authored gate/planner actions.

No environment, delay, checkpoint or acceptance-rule changes. Evaluation only;
each answer is bound to the frozen public frame by the existing ticket protocol.
"""
from pathlib import Path

from . import teacher

teacher.ROOT = (Path(__file__).resolve().parents[3] / 'output' /
                'mac_gate_human_recheck_20261107')
teacher.SEEDS = [19013001]
teacher.EVALUATION_ONLY = True

if __name__ == '__main__':
    teacher.main()
