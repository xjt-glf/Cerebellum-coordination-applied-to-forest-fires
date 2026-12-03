"""Replay completed test trajectories using recorded plans, without new planning."""
import hashlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cloudpickle
import torch

from . import train, models, audit
from ..mac_gate import run
from ..mac_gate.runtime import actors
from ..mac_gate.model import parameter_hash


def main():
    torch.set_num_threads(1)
    root=train.ROOT
    ck=torch.load(root/'frozen.pt',map_location='cpu',weights_only=False)
    gate=models.Gate();gate.load_state_dict(ck['gate']);gate.eval()
    validator=models.Validator();validator.load_state_dict(ck['validator']);validator.eval()
    driver=SimpleNamespace(gate=gate,validator=validator,updates=ck['updates'])
    saved=cloudpickle.loads((root/'private/driver.pkl').read_bytes())
    assert saved.phase=='complete'
    assert parameter_hash(saved.gate)==ck['gate_hash']==parameter_hash(gate)
    assert parameter_hash(saved.validator)==ck['validator_hash']==parameter_hash(validator)
    answers={a['ticket']:a for a in map(json.loads,(root/'responses.jsonl').read_text().splitlines())}
    low,high=actors();records=[]
    for original in saved.episodes:
        e=train.Episode(original.seed,original.mode,original.index,low,high)
        with tempfile.TemporaryDirectory() as tmp,patch.object(train,'ROOT',Path(tmp)):
            while e.env.w.t<600:
                e.advance(driver)
                if e.pending:
                    pub=e.pending['public'];a=answers[pub['ticket']]
                    assert pub['context_sha256']==a['context_sha256']
                    e.respond(a,driver)
            e.close_validator(terminal=True)
            assert e.rows==original.rows, 'gate transitions differ'
            assert e.validator_rows==original.validator_rows, 'validator transitions differ'
            assert e.request_log==original.request_log, 'request timing/actions differ'
            assert e.reward_steps==original.reward_steps, 'reward steps differ'
            assert e.fb.eval_steps==original.fb.eval_steps, '600 physical metrics differ'
            digest=audit.assert_equivalent(e,original)
        records.append(dict(seed=e.seed,mode=e.mode,steps=600,requests=e.requests,
            canonical_terminal_sha256=digest,exact=True))
        e.env.close()
    result=dict(passed=True,trajectories=records,gate_hash=parameter_hash(gate),
        validator_hash=parameter_hash(validator),checks=['request public-context hashes',
        'gate features, actions, log-probabilities and rewards',
        'arrival features, validator actions and rewards', 'sampled delays and failures',
        'all 1200 physical-step metrics', 'terminal private maps, commands, paths and RNG states'])
    run.atomic(root/'replay_audit.json',result)
    print(run.dumps(result))


if __name__=='__main__':main()
