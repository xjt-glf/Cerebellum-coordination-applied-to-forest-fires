"""Create an isolated, hashed runtime; never edit historical experiment files."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SOURCE = REPO / 'output/async_gate_pilot_20261105/project'
ROOT = REPO / 'output/mac_gate_online_20261107'
RUNTIME = ROOT / 'runtime'
VERSION = 'mac_gate_cycle_v1_personnel_persistence_boundary_fix'
PATCH_REVISION = 'boundary-v2'


def prepare():
    marker = RUNTIME / 'patch_revision.txt'
    if not (RUNTIME / 'manifest.json').exists() or not marker.exists() or marker.read_text() != PATCH_REVISION:
        RUNTIME.mkdir(parents=True, exist_ok=True)
        manifest = {}
        prefixes = ['Env/', 'lowlevel/', 'webapp/', 'experiments/async_gate/',
                    'experiments/local_allocator/', 'experiments/complementarity/',
                    'experiments/feedback_attribution/', 'experiments/lowlevel_training/']
        for p in sorted(SOURCE.rglob('*')):
            if not p.is_file() or '__pycache__' in p.parts:
                continue
            rel = p.relative_to(SOURCE).as_posix()
            if not (p.suffix == '.py' and any(rel.startswith(x) for x in prefixes)
                    or rel in ['research_outputs/allocator_actor_obs_v3.pt',
                               'research_outputs/lowlevel_training_final/actor_selected.pt',
                               'terrain_height.csv']):
                continue
            dest = RUNTIME / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
            original = hashlib.sha256(p.read_bytes()).hexdigest()
            if rel == 'Env/低层环境.py':
                s = dest.read_text()
                assert s.count('rescuer.x = max(0.5, min(H - 1.5, rescuer.x))') == 1
                s = s.replace('rescuer.x = max(0.5, min(H - 1.5, rescuer.x))',
                              'rescuer.x = max(0.0, min(H - 1.0, rescuer.x))')
                s = s.replace('rescuer.y = max(0.5, min(W - 1.5, rescuer.y))',
                              'rescuer.y = max(0.0, min(W - 1.0, rescuer.y))')
                old = '''            if (sx, sy) == (gx, gy):
                rescuer.cached_path = None'''
                new = '''            if (sx, sy) == (gx, gy):
                # Same rounded cell need not mean the continuous target is reached.
                distance = math.hypot(tx-rx, ty-ry)
                if distance > 1e-9:
                    fraction = min(1.0, speed/distance)
                    rescuer.x = max(0.0, min(H-1.0, rx+(tx-rx)*fraction))
                    rescuer.y = max(0.0, min(W-1.0, ry+(ty-ry)*fraction))
                rescuer.cached_path = None'''
                assert s.count(old) == 1
                s = s.replace(old, new)
                dest.write_text(s)
            if rel == 'webapp/personnel_control.py':
                s = dest.read_text().replace('.5 <= x <= H-1.5 and .5 <= y <= W-1.5',
                                             '0 <= x <= H-1 and 0 <= y <= W-1')
                dest.write_text(s)
            manifest[rel] = {'original': original, 'runtime': hashlib.sha256(dest.read_bytes()).hexdigest()}
        (RUNTIME / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        marker.write_text(PATCH_REVISION)
    else:
        for rel, hashes in json.loads((RUNTIME / 'manifest.json').read_text()).items():
            assert hashlib.sha256((RUNTIME / rel).read_bytes()).hexdigest() == hashes['runtime'], rel
    sys.path.insert(0, str(RUNTIME))
    return RUNTIME


prepare()

from experiments.async_gate.core import (CausalEnv, Feedback, execute, frozen_actor,
    load, local_candidate, old_wait_plan, rng_state, restore_rng, seed_all, valid_plan)


def actors():
    return frozen_actor(), load(str(RUNTIME / 'research_outputs/allocator_actor_obs_v3.pt'))
