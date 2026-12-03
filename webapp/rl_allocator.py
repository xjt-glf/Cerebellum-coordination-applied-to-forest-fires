"""Bridge the research allocator's obs_v3 and target protocol to the web loop."""
import collections
import copy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

_SNAPSHOT = Path(__file__).resolve().parents[1] / 'workspace_snapshot'
if str(_SNAPSHOT) not in sys.path:
    sys.path.append(str(_SNAPSHOT))
from experiments.local_allocator.environment import DistributedAllocatorEnv
from experiments.local_allocator.infer import load
from experiments.local_allocator.model import stack_obs, tensor_obs
from experiments.local_allocator.protocol import VERSION, resolve_all
from lowlevel.obs_builder import shared_cache

WEIGHTS = _SNAPSHOT / 'research_outputs/local_allocator_obs_v3_20261104_1613/allocator_actor_obs_v3.pt'


class WebAllocator(DistributedAllocatorEnv):
    """Use the trained observation builder on the actual web simulation."""
    kind = 'rl'

    def __init__(self, env, charging, goals, seed, labels_only=False):
        self.seed, self.n, self.protocol_version = seed, env.num_uavs, VERSION
        self.labels_only = labels_only
        self.kind = 'rl_labels' if labels_only else 'rl'
        self.w, self.e = env, env.env
        self.rt = SimpleNamespace(charging=charging, goals=goals)
        self.ages = [0] * self.n
        self.history = [collections.deque(maxlen=11) for _ in range(self.n)]
        self.protected = [False] * self.n
        self.lost = np.zeros(len(self.e.rescuers), int)
        self.last_sync = np.zeros(len(self.e.rescuers), dtype=int)
        self.person_prev = np.asarray([(r.x, r.y) for r in self.e.rescuers], dtype=float)
        self.prev_target_distance = np.zeros(self.n, dtype=float)
        self.last_delta = self.window_cov = self.window_protect = 0.0
        self._window_c, self._window_o = [], 0
        self._known_start = int((shared_cache(self.e)['M'] >= 0).sum())
        self.actor = load(WEIGHTS)

    def decide(self):
        snapshot = self.snapshot()
        local, _ = self.observations()
        with torch.no_grad():
            logits = self.actor(tensor_obs(stack_obs(local)))
            actions = logits.argmax(-1).tolist()
        if self.labels_only:
            plans = {i: {'task': name} for i, name in enumerate(
                [['explore', 'relay', 'charge'][a] for a in actions])}
        else:
            plans = resolve_all(snapshot, dict(enumerate(actions)))
        for i, plan in plans.items():
            from lowlevel.task_spec import UavOrder
            if UavOrder.from_llm_json(plan).to_dict() != self.w.orders[i].to_dict():
                self.ages[i] = 0
        return {'uavs': [plans[i] for i in range(self.n)]}, actions

    def after_step(self, before_charge, protected_count):
        e, w = self.e, self.w
        self.protected = before_charge
        for i, u in enumerate(e.uavs):
            self.ages[i] += 1
            self.history[i].append((float(u.x), float(u.y)))
        radius = float(getattr(e, 'communication_radius', 10))
        for j, person in enumerate(e.rescuers):
            if any(max(abs(float(person.x)-float(u.x)), abs(float(person.y)-float(u.y))) <= radius for u in e.uavs):
                self.last_sync[j] = w.t
        self.lost = np.where([not r.is_covered for r in e.rescuers], self.lost + 1, 0)
        self._window_c.append(float(np.mean([r.is_covered for r in e.rescuers])) if e.rescuers else 0.0)
        self._window_o += protected_count
        if w.t % 20 == 0:
            self.last_delta = (int((shared_cache(e)['M'] >= 0).sum()) - self._known_start) / e.grid['burning_state'].size
            self.window_cov = float(np.mean(self._window_c))
            self.window_protect = self._window_o / (self.n * len(self._window_c))
            self._window_c, self._window_o = [], 0
            self._known_start = int((shared_cache(e)['M'] >= 0).sum())
