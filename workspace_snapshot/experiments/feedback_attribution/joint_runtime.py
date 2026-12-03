"""Reconstructed joint runtime for the archived local-allocator experiments.

The original module was not included in the research snapshot.  This adapter
uses the archived environment, goal, charging, and frozen-actor interfaces so
the allocator and H3 baseline share exactly the same physical execution path.
"""
import copy

import torch

from lowlevel.env_wrapper import TaskConditionedEnv
from lowlevel.models import Actor
from lowlevel.obs_builder import OBS_DIM
from lowlevel.task_spec import TeamPlan, UavOrder
from webapp.charge_protocol import ChargeProtocol
from webapp.goal_protocol import GoalProtocol


DEFAULT_CONFIG = {
    "grid": 100,
    "uavs": 4,
    "fires": 3,
    "rescuers": 10,
    "steps": 600,
    "spread_steps": 40,
    "spread_gain": 1.0,
}


def load_actor(path):
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "actor" in state:
        state = state["actor"]
    actor = Actor(OBS_DIM, 9, hidden=int(state["head.weight"].shape[1]))
    actor.load_state_dict(state)
    actor.eval()
    return actor


class JointRuntime:
    def __init__(self, seed, cfg=None, actor=None):
        config = dict(DEFAULT_CONFIG)
        config.update(cfg or {})
        self.seed = int(seed)
        self.config = config
        self.actor = actor
        self.env = TaskConditionedEnv(
            num_uavs=int(config["uavs"]),
            num_rescuers=int(config["rescuers"]),
            n_fire_seeds=int(config["fires"]),
            n_fire_seeds_range=None,
            grid_size=(int(config["grid"]), int(config["grid"])),
            max_steps=int(config["steps"]),
            spread_steps=int(config["spread_steps"]),
            spread_gain=float(config["spread_gain"]),
            seed=self.seed,
            task_sampler="planner",
            replan_every=0,
        )
        self.env.reset(plan=[UavOrder() for _ in range(self.env.num_uavs)])
        self.goals = GoalProtocol(self.env, self.seed)
        self.charging = ChargeProtocol(self.env, self.goals)
        self.decisions = []
        self.cov_hist = []
        self.aoi_hist = []
        self.n_rewrites_charge = 0
        self._obs = self.env._obs()

    def apply_joint_plan(self, plan, source="codex_joint", event=None):
        if isinstance(plan, dict):
            source = plan.get("source", source)
        before = [order.to_dict() for order in self.env.orders]
        orders = TeamPlan.from_llm_json(plan, self.env.num_uavs).orders
        self._obs = self.env.set_plan(orders)
        self.goals.current = copy.deepcopy(orders)
        self.goals.requested = copy.deepcopy(orders)
        self.goals.event = event
        self.goals.manager.sync(self.env.env, orders, self.env.t)
        applied = {"uavs": [order.to_dict() for order in orders]}
        notes = []
        after = [order.to_dict() for order in self.env.orders]
        self.decisions.append(
            {
                "t": self.env.t,
                "source": source,
                "requested": copy.deepcopy(plan),
                "applied": applied,
                "notes": notes,
                "changed": before != after,
            }
        )
        return self._obs, applied, notes

    def run_to(self, t_end):
        if self.actor is None:
            raise RuntimeError("JointRuntime requires a frozen low-level actor")
        limit = min(int(t_end), self.env.max_steps)
        while self.env.t < limit:
            before = [order.task for order in self.env.orders]
            protected_obs, _notes = self.charging.sync()
            if protected_obs is not None:
                self._obs = protected_obs
            self.n_rewrites_charge += sum(
                old != order.task for old, order in zip(before, self.env.orders)
            )
            with torch.no_grad():
                actions = self.actor.act(
                    torch.as_tensor(self._obs), deterministic=True
                )[0].numpy()
            self._obs, _reward, done, info = self.env.step(actions)
            self.goals.current = copy.deepcopy(self.env.orders)
            self.goals.update()
            self.cov_hist.append(float(info.get("coverage_rate", 0.0)))
            rescuers = self.env.env.rescuers
            self.aoi_hist.append(
                sum(float(r.AoI) for r in rescuers) / max(1, len(rescuers))
            )
            if done:
                break
        return self._obs

    def observable_state(self):
        e = self.env.env
        return {
            "t": self.env.t,
            "uavs": [
                {
                    "id": i,
                    "x": float(u.x),
                    "y": float(u.y),
                    "energy": float(u.e),
                    "order": self.env.orders[i].to_dict(),
                }
                for i, u in enumerate(e.uavs)
            ],
            "rescuers": [
                {
                    "id": int(r.rescuer_id),
                    "x": float(r.x),
                    "y": float(r.y),
                    "covered": bool(r.is_covered),
                    "aoi": float(r.AoI),
                }
                for r in e.rescuers
            ],
        }
