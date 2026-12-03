"""Deployment smoke CLI for one public snapshot and shared Actor."""
import argparse
import json
from pathlib import Path
import torch
from .model import Actor, tensor_obs


def load(path, device="cpu"):
    state = torch.load(path, map_location=device, weights_only=False)
    actor = Actor().to(device).eval()
    actor.load_state_dict(state["actor"] if "actor" in state else state)
    return actor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--observation-json", required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    observation = json.loads(Path(args.observation_json).read_text())
    actor = load(args.checkpoint, args.device)
    action = actor.act(observation)
    print(json.dumps({"task": action, "task_name": ["explore", "relay", "charge"][action]}))


if __name__ == "__main__":
    main()
