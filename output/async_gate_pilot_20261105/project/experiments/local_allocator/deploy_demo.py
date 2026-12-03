"""One-window deployment demo: snapshot -> local actions -> targets -> environment."""
import argparse
import json
import torch
from .environment import DistributedAllocatorEnv, frozen_actor
from .infer import load
from .model import stack_obs, tensor_obs
from .protocol import resolve_all


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--seed", type=int, default=1003000)
    p.add_argument("--num-uavs", type=int, default=4)
    args = p.parse_args()
    actor = load(args.checkpoint)
    env = DistributedAllocatorEnv(args.seed, args.num_uavs, frozen_actor())
    try:
        snapshot = env.snapshot()
        local, _team = env.observations()
        with torch.no_grad():
            actions = actor(tensor_obs(stack_obs(local))).argmax(-1).tolist()
        plans = resolve_all(snapshot, dict(enumerate(actions)))
        reward, done = env.step(actions)
        print(json.dumps({
            "snapshot": snapshot,
            "requested_actions": actions,
            "requested_tasks": [["explore", "relay", "charge"][a] for a in actions],
            "resolved_plans": plans,
            "t_after": env.w.t,
            "reward": reward,
            "done": done,
            "metrics_after_window": env.metrics(),
        }, ensure_ascii=False))
    finally:
        env.close()


if __name__ == "__main__":
    main()
