"""Fresh closed-loop evaluation of the frozen value verifier with manual LLM plans."""
import argparse,hashlib,json,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import cloudpickle
import torch
from ..mac_gate import run
from ..mac_gate.model import Gate,parameter_hash
from ..mac_gate.runtime import actors,VERSION
from . import followup as f,runner as base
from .model import Validator
from .compact_value import CompactPolicy as Policy
from .diagnose import ROOT as REVISION,jsonl

ROOT=REVISION/'evaluation'
CHECKPOINT=REVISION/'compact_value_verifier_frozen.pt'
SEEDS=[19024003,19024017,19024041]
MODES=['accept_all','validator','value']

def value_hash(policy):
    content='|'.join(parameter_hash(m) for m in policy.models)+run.dumps(policy.config)
    return hashlib.sha256(content.encode()).hexdigest()

class Episode(f.Episode):
    def finalize(self,decision,driver,reason=None):
        if self.mode!='value' or not self.arrival['timing']['accepted']:
            return super().finalize(decision,driver,reason)
        p=self.pending['public'];arrival=self.arrival
        action,details=driver.value_policy.decide(p['frame'],arrival['current'],arrival['response']['plan'],arrival['timing']['wait'])
        self.mode='assistant'
        try:super().finalize(action,driver,'Frozen paired action-value policy; no teacher acceptance label.')
        finally:self.mode='value'
        self.validator_rows[-1].update(policy_hash=driver.value_hash,value_details=details)
        self.request_log[-1].update(value_details=details)

class Driver(f.Driver):
    def __init__(self):
        self.low,self.high=actors();self.model=Gate(541)
        self.model.load_state_dict(torch.load(base.GATE,map_location='cpu',weights_only=False)['model'])
        self.validator=Validator();self.validator.load_state_dict(torch.load(f.CHECKPOINT,map_location='cpu',weights_only=False)['model'])
        self.value_policy=Policy(CHECKPOINT);self.value_hash=value_hash(self.value_policy)
        assert self.value_policy.metadata['fresh_test_seeds']==SEEDS
        for m in [self.model,self.validator]+self.value_policy.models:
            m.eval()
            for p in m.parameters():p.requires_grad_(False)
        self.cost=.001;self.updates=8;self.seed_index=0;self.metrics=[];self.cache={};self.phase='evaluation';self.start_scene()
        self.assert_frozen()
        run.atomic(ROOT/'config.json',dict(seeds=SEEDS,modes=MODES,horizon=600,environment_version=VERSION,
            gate_hash=f.EXPECTED_GATE,old_validator_hash=f.EXPECTED_VALIDATOR,value_hash=self.value_hash,
            value_file_sha256=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),training=False,
            protocol='Unchanged waiting RL, variable latency, whole-plan accept/reject, persistent personnel commands',
            planner='Explicit in-session LLM plans from immutable public requests; exact hash cache shared across arms',
            test_selection='Three fresh predeclared seeds; no weight/threshold selection on these outcomes'))
        (ROOT/'planner_protocol.txt').write_text(run.PROTOCOL)
    def start_scene(self):
        self.episodes=[Episode(SEEDS[self.seed_index],m,3000+10*self.seed_index+i,self.low,self.high) for i,m in enumerate(MODES)]
    def assert_frozen(self):
        super().assert_frozen();assert value_hash(self.value_policy)==self.value_hash
    def advance(self,answers):
        status=super().advance(answers);status.update(total=len(SEEDS)*len(MODES),value_unchanged=True)
        run.atomic(ROOT/'status.json',status);return status

def audit():
    assert json.loads((ROOT/'status.json').read_text())['phase']=='complete'
    rows=jsonl(ROOT/'private/metrics.jsonl');assert len(rows)==9
    assert {(r['seed'],r['mode']) for r in rows}=={(s,m) for s in SEEDS for m in MODES}
    prompts={r['ticket']:r for r in jsonl(ROOT/'public_prompts.jsonl')}
    replies={r['ticket']:r for r in jsonl(ROOT/'responses.jsonl')};assert set(prompts)==set(replies)
    low,high=actors();gate=Gate(541);gate.load_state_dict(torch.load(base.GATE,map_location='cpu',weights_only=False)['model'])
    validator=Validator();validator.load_state_dict(torch.load(f.CHECKPOINT,map_location='cpu',weights_only=False)['model'])
    policy=Policy(CHECKPOINT);d=SimpleNamespace(model=gate,validator=validator,value_policy=policy,value_hash=value_hash(policy),cost=.001,updates=8)
    cache={}
    for p in prompts.values():
        answer=replies[p['ticket']];assert p['context_sha256']==answer['context_sha256']
        assert cache.setdefault(p['context_sha256'],answer['plan'])==answer['plan']
    with tempfile.TemporaryDirectory() as t,patch.object(run,'ROOT',Path(t)),patch.object(base,'ROOT',Path(t)),patch.object(f,'ROOT',Path(t)):
        for i,m in enumerate(rows):
            e=Episode(m['seed'],m['mode'],m['index'],low,high)
            while e.env.w.t<600:
                e.advance(d)
                if e.pending:
                    p=e.pending['public'];assert p==prompts[p['ticket']];e.respond(replies[p['ticket']],d)
            e.close_validator(terminal=True)
            original=json.loads((ROOT/'private'/m['key']/'eval_steps.json').read_text())
            assert e.fb.eval_steps==original and [s['t'] for s in original]==list(range(1,601))
            assert original[-1]['burned']==m['burned_cells']
            old=json.loads((ROOT/'private'/m['key']/'validator_transitions.json').read_text())
            assert [r['action'] for r in e.validator_rows]==[r['action'] for r in old]
            e.env.close();print(json.dumps(dict(replayed=i+1,total=9)),flush=True)
    assert parameter_hash(gate)==f.EXPECTED_GATE and parameter_hash(validator)==f.EXPECTED_VALIDATOR
    assert d.value_hash==json.loads((ROOT/'config.json').read_text())['value_hash']
    result=dict(passed=True,replayed=9,physical_steps=5400,requests=len(prompts),models_unchanged=True)
    (ROOT/'audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))

def main():
    torch.set_num_threads(1);ap=argparse.ArgumentParser();ap.add_argument('--start',action='store_true');ap.add_argument('--show',action='store_true');ap.add_argument('--answers');ap.add_argument('--replay',action='store_true');args=ap.parse_args()
    if args.replay:audit();return
    ROOT.mkdir(exist_ok=True);(ROOT/'private').mkdir(exist_ok=True)
    with patch.object(run,'ROOT',ROOT),patch.object(base,'ROOT',ROOT),patch.object(f,'ROOT',ROOT),patch.object(f,'SEEDS',SEEDS):
        if args.show:f.show();return
        if args.start:
            assert not (ROOT/'private/driver.pkl').exists();driver=Driver()
        else:driver=cloudpickle.loads((ROOT/'private/driver.pkl').read_bytes())
        answers=[]
        if args.answers:
            visible={x['public']['ticket']:x['public'] for x in json.loads((ROOT/'pending.json').read_text())}
            for ticket,plan in json.loads(Path(args.answers).read_text()).items():
                answers.append(dict(ticket=ticket,context_sha256=visible[ticket]['context_sha256'],plan=plan))
        print(run.dumps(driver.advance(answers)))

if __name__=='__main__':main()
