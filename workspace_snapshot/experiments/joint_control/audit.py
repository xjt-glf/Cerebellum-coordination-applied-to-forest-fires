"""Canonical state comparison, independent of pickle alias/memo layout."""
import dataclasses
import hashlib
import json
from collections import deque

import numpy as np
import torch


def canonical(value):
    if isinstance(value,np.ndarray):
        return dict(dtype=str(value.dtype),shape=list(value.shape),sha=hashlib.sha256(value.tobytes()).hexdigest())
    if isinstance(value,torch.Tensor):return canonical(value.detach().cpu().numpy())
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {str(k):canonical(v) for k,v in value.items()}
    if isinstance(value,(tuple,list,deque)):return [canonical(v) for v in value]
    if dataclasses.is_dataclass(value):return canonical(dataclasses.asdict(value))
    if hasattr(value,'__dict__'):return canonical(vars(value))
    return value


def state(episode):
    e=episode.env;commands=dict(vars(e.e.personnel_controller));commands.pop('env')
    return canonical(dict(grid=e.e.grid,
        people=[(p.x,p.y,p.target_pos,p.status,p.map_info,p.cached_path,p.cached_path_target) for p in e.e.rescuers],
        uavs=[(u.x,u.y,u.e,u.map_info) for u in e.e.uavs],telemetry=e.telemetry,commands=commands,
        low=e.lowobs,orders=[o.to_dict() for o in e.w.orders],cov=e.covs,ages=e.ages,
        goals=e.rt.goals.current,charging=e.rt.charging.targets,rng=episode.rng,
        gate_rng=episode.sample_rng.get_state(),validator_rng=episode.validator_rng.get_state()))


def assert_equivalent(a,b):
    x,y=state(a),state(b)
    assert x==y,[k for k in x if x[k]!=y[k]]
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
