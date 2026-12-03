"""Manual human-gate evaluation on the anchored PPO's frozen evaluation seeds.

Each command stops at a public decision frame. Supply a hand-authored choice
(and a plan for QR) with teacher.py's ticket and context hash protocol; this
entry point deliberately contains no automatic gate or plan generator.
"""
from pathlib import Path

from . import teacher

teacher.ROOT = (Path(__file__).resolve().parents[3] / 'output' /
                'mac_gate_ppo_anchored_20261107' / 'human_gate_eval')
teacher.SEEDS = [19013000, 19013001, 19013002]
teacher.EVALUATION_ONLY = True

if __name__ == '__main__':
    teacher.main()
