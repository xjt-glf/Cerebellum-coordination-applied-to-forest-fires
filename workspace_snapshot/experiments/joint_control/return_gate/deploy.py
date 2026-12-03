"""Single-frame inference for the gate frozen for formal evaluation."""
import argparse
import json
from pathlib import Path
from .core import ROOT,state
from .fit import choose,restore
from ..fire_gate.protocol import read,digest

ACTIONS=('L','QH','QR')


class FrozenGate:
    def __init__(self):
        manifest=read(ROOT/'sol/sealed/candidate.json')
        self.name=manifest['candidate'];self.sha256=manifest['checkpoint_sha256']
        if digest(ROOT/'models'/f'{self.name}.pt')!=self.sha256:raise ValueError('Checkpoint fingerprint mismatch')
        self.parameters=restore(self.name)
        if self.parameters.get('sample') or len(self.parameters['center'])!=25:
            raise ValueError('Expected the deterministic 25-feature frozen gate')

    def decide(self,frame):
        t=frame['t']
        if not 0<=t<600:raise ValueError('A decision frame must be before the end of the episode')
        available=frame['delay_prediction']['available']
        legal=[True,t>0 and available,available]
        selected,prob=choose(self.parameters,state(frame),legal)
        return dict(t=t,action=ACTIONS[selected],action_index=selected,
                    probabilities=dict(zip(ACTIONS,prob.tolist())),checkpoint_sha256=self.sha256)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('public_json',type=Path);ap.add_argument('--index',type=int,default=0)
    o=ap.parse_args();data=read(o.public_json)
    print(json.dumps(FrozenGate().decide(data[o.index] if isinstance(data,list) else data)))
