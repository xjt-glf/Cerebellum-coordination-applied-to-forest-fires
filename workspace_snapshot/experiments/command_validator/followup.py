"""Frozen three-arm follow-up, with a real public-only assistant arrival inbox."""
import argparse,copy,hashlib,json
from pathlib import Path
from unittest.mock import patch
import cloudpickle
import torch
from ..mac_gate import run
from ..mac_gate.model import Gate,parameter_hash
from ..mac_gate.runtime import actors,execute,local_candidate,restore_rng,rng_state,valid_plan,VERSION
from ..mac_gate.latency import timing
from . import runner as base
from .model import Validator,encode

ROOT=base.REPO/'output/command_validator_followup_20261110'
ORIGINAL=base.ROOT
CHECKPOINT=ORIGINAL/'validator_frozen.pt'
SEEDS=[19023003,19023017,19023041,19023067,19023089]
MODES=['accept_all','validator','assistant']
EXPECTED_GATE='5dec8e81b2c60ac5b49b0a65f7d9aa795dc4e88186269ecbbde7297d428d6802'
EXPECTED_VALIDATOR='fa2cc5b960e1a8f67aa71ca792d6cbbc57c2922e8906fa42cffab37353b4847b'

def sha(x):return hashlib.sha256(run.dumps(x).encode()).hexdigest()

class Episode(base.Episode):
    def __init__(self,*args):
        super().__init__(*args);self.verify_pending=None;self.arrival=None
    def respond(self,response,driver):
        assert self.verify_pending is None and self.arrival is None
        restore_rng(self.rng);p=self.pending;pub=p['public'];f=pub['frame']
        assert response['ticket']==pub['ticket'] and response['context_sha256']==pub['context_sha256']
        valid_plan(response['plan'],self.env)
        s=p['sample'];tm=timing(f['t'],s['delay'],s['failure'])
        left=tm['wait'];first=True
        while left:
            wait=f['wait'] if first else local_candidate(self.env,self.high)
            n=min(20,left);execute(self.env,wait,n,people=[],phase='waiting_preserve_people')
            left-=n;first=False
        run.append(ROOT/'responses.jsonl',response)
        self.arrival=dict(response=response,timing=tm)
        if not tm['accepted']:
            self.finalize(None,driver);return
        self.close_validator();current=self.peek(driver.cost)
        self.arrival['current']=current
        if self.mode=='assistant':
            context=dict(request_frame=f,arrival_frame=current,elapsed=tm['wait'],plan=response['plan'],
                         protocol='whole-plan accept/reject only; reject uses arrival RL and preserves valid personnel missions')
            self.verify_pending=dict(ticket='v:'+pub['ticket'],context_sha256=sha(context),**context)
            run.append(ROOT/'public_verifications.jsonl',self.verify_pending)
            self.rng=rng_state();return
        self.finalize('automatic',driver)
    def verify(self,answer,driver):
        p=self.verify_pending;assert p is not None
        assert answer['ticket']==p['ticket'] and answer['context_sha256']==p['context_sha256']
        assert answer['decision'] in ['accept','reject'] and answer.get('reason','').strip()
        run.append(ROOT/'verification_responses.jsonl',answer)
        self.finalize(int(answer['decision']=='accept'),driver,answer['reason'])
    def finalize(self,decision,driver,reason=None):
        if self.verify_pending is not None:restore_rng(self.rng)
        p=self.pending;f=p['public']['frame'];a=self.arrival;tm=a['timing'];response=a['response'];plan=response['plan']
        prob=None
        if tm['accepted']:
            current=a['current'];x=encode(f,current,plan,tm['wait'])
            if self.mode=='assistant':
                assert decision in [0,1];lp=value=None;policy_hash='assistant-explicit-public-only-v1'
            else:
                with torch.no_grad():
                    logits,v,q=driver.validator(torch.tensor(x)[None]);dist=torch.distributions.Categorical(logits=logits)
                    prob=float(dist.probs[0,1]);decision=1 if self.mode=='accept_all' else int(logits.argmax(-1)[0])
                    lp=float(dist.log_prob(torch.tensor([decision])));value=float(v[0])
                policy_hash=parameter_hash(driver.validator)
            self.validator_rows.append(dict(t=self.env.w.t,request_t=f['t'],elapsed=tm['wait'],features=x.tolist(),
                action=decision,prob_accept=prob,log_prob=lp,value=value,policy_hash=policy_hash,
                request_frame_sha256=p['public']['context_sha256'],arrival_frame=current,plan=plan,reason=reason))
        if self.env.w.t<600:
            if decision==1:
                execute(self.env,plan['uavs'],tm['formal_steps'],people=plan.get('people',[]),phase='llm_formal');self.has_llm=True
            else:execute(self.env,local_candidate(self.env,self.high),tm['formal_steps'],people=[],phase='return_fallback')
        self.request_log.append(dict(ticket=p['public']['ticket'],snapshot_t=f['t'],prediction=f['delay_prediction'],
            private_sample=p['sample'],**tm,validator_action=decision,prob_accept=prob,adopted=decision==1,end=self.env.w.t,
            response_sha256=sha(response),reason=reason))
        self.finish_cycle(p['row'],driver.cost);self.pending=None;self.verify_pending=None;self.arrival=None;self.rng=rng_state()

def visible_events(events):
    if not events:return []
    t=min(e['t'] for e in events)
    return [e for e in events if e['t']==t]

class Driver:
    def __init__(self):
        self.low,self.high=actors();self.model=Gate(541)
        self.model.load_state_dict(torch.load(base.GATE,map_location='cpu',weights_only=False)['model'])
        self.validator=Validator();self.validator.load_state_dict(torch.load(CHECKPOINT,map_location='cpu',weights_only=False)['model'])
        for m in [self.model,self.validator]:
            m.eval()
            for p in m.parameters():p.requires_grad_(False)
        self.cost=.001;self.updates=8;self.seed_index=0;self.metrics=[];self.cache={};self.phase='evaluation';self.start_scene()
        self.assert_frozen()
        run.atomic(ROOT/'config.json',dict(seeds=SEEDS,modes=MODES,horizon=600,gate_hash=EXPECTED_GATE,
            validator_hash=EXPECTED_VALIDATOR,environment_version=VERSION,validator_checkpoint=str(CHECKPOINT),
            gate_checkpoint=str(base.GATE),training=False,timeout=40,formal_steps=20,
            latency='unchanged synthetic variable delay; actual elapsed revealed only at arrival',
            exclusion=dict(seed=19022001,source=str(ORIGINAL),scope='previous test main summary only',
                reason='user-requested post-hoc exclusion of unusually large improvement; no confirmed numerical error; raw data retained'),
            primary='all five predeclared new seeds; do not pool selectively retained old seeds',
            assistant='explicit binary decision on request snapshot, delayed plan, public arrival snapshot and elapsed time; no rewrite, no future outcome, no learned probability',
            scheduler='display earliest unresolved public event only; exact public hash plan cache shared across arms',
            target_order='assistant < trained validator < accept-all is a hypothesis, not a selection criterion',
            limitations=['single assistant also plans; not independently blinded','legacy lowlevel privileged inputs unchanged',
                'common initial RNG is not an action-independent exogenous tape','five seeds, one frozen trained initialization']))
        (ROOT/'planner_protocol.txt').write_text(run.PROTOCOL)
    def assert_frozen(self):
        assert parameter_hash(self.model)==EXPECTED_GATE
        assert parameter_hash(self.validator)==EXPECTED_VALIDATOR
    def start_scene(self):
        seed=SEEDS[self.seed_index]
        self.episodes=[Episode(seed,mode,2000+self.seed_index*10+i,self.low,self.high) for i,mode in enumerate(MODES)]
    def events(self):
        events=[]
        for e in self.episodes:
            if e.verify_pending:
                p=e.verify_pending;events.append(dict(kind='verify',t=p['arrival_frame']['t'],public=p))
            elif e.pending:
                p=e.pending['public'];events.append(dict(kind='plan',t=p['frame']['t'],public=p))
        return events
    def advance(self,answers):
        visible={x['public']['ticket']:x for x in visible_events(self.events())}
        for a in answers:
            x=visible[a['ticket']];assert a['context_sha256']==x['public']['context_sha256']
            if x['kind']=='verify':assert a['decision'] in ['accept','reject'] and a.get('reason','').strip()
            else:
                e=next(e for e in self.episodes if e.pending and e.pending['public']['ticket']==a['ticket'])
                valid_plan(a['plan'],e.env)
                old=self.cache.get(a['context_sha256']);assert old is None or old==a['plan'],'identical public contexts must get identical plans'
        for a in answers:
            x=visible[a['ticket']]
            if x['kind']=='verify':
                e=next(e for e in self.episodes if e.verify_pending and e.verify_pending['ticket']==a['ticket']);e.verify(a,self)
            else:
                e=next(e for e in self.episodes if e.pending and e.pending['public']['ticket']==a['ticket'])
                self.cache[a['context_sha256']]=a['plan'];e.respond(a,self)
        while True:
            for e in self.episodes:
                if not e.done and e.pending is None:e.advance(self)
                if not e.done and e.env.w.t==600 and e.pending is None:
                    m=e.finish();m['phase']='followup';self.metrics.append(m);run.append(ROOT/'private/metrics.jsonl',m)
            if all(e.done for e in self.episodes):
                self.seed_index+=1
                if self.seed_index==len(SEEDS):self.phase='complete';break
                self.start_scene();continue
            reused=False
            for x in visible_events(self.events()):
                p=x['public']
                if x['kind']=='plan' and p['context_sha256'] in self.cache:
                    e=next(e for e in self.episodes if e.pending and e.pending['public']['ticket']==p['ticket'])
                    e.respond(dict(ticket=p['ticket'],context_sha256=p['context_sha256'],plan=self.cache[p['context_sha256']]),self);reused=True
            if not reused:break
        self.assert_frozen();events=self.events();run.atomic(ROOT/'pending.json',visible_events(events))
        status=dict(phase=self.phase,completed=len(self.metrics),total=15,completed_seeds=self.seed_index,
                    visible_pending=len(visible_events(events)),gate_unchanged=True,validator_unchanged=True)
        run.atomic(ROOT/'status.json',status)
        tmp=ROOT/'private/driver.tmp';tmp.write_bytes(cloudpickle.dumps(self));tmp.replace(ROOT/'private/driver.pkl')
        return status

def compact(f):
    f=copy.deepcopy(f);f['R']=sorted(f['R'],key=lambda r:r[4],reverse=True)[:8]
    assert f['wait']==f['rl'];f.pop('wait');f.pop('request_cost')
    f['delay_prediction']={k:f['delay_prediction'][k] for k in ['mean','p90','p_failure','p_timeout','available']}
    return f

def show():
    groups={}
    for x in json.loads((ROOT/'pending.json').read_text()):
        p=x['public'];key=p['context_sha256']
        if key not in groups:
            if x['kind']=='plan':g=dict(kind='plan',tickets=[],frame=compact(p['frame']))
            else:g=dict(kind='verify',tickets=[],elapsed=p['elapsed'],request=compact(p['request_frame']),
                        arrival=compact(p['arrival_frame']),plan=p['plan'],allowed='accept or reject whole plan; no edit; reject uses arrival RL')
            groups[key]=g
        groups[key]['tickets'].append(p['ticket'])
    for g in groups.values():print(run.dumps(g))

def main():
    torch.set_num_threads(1);ap=argparse.ArgumentParser();ap.add_argument('--start',action='store_true')
    ap.add_argument('--show',action='store_true');ap.add_argument('--answers');args=ap.parse_args()
    if args.show:show();return
    ROOT.mkdir(exist_ok=True);(ROOT/'private').mkdir(exist_ok=True)
    with patch.object(run,'ROOT',ROOT),patch.object(base,'ROOT',ROOT):
        if args.start:
            assert not (ROOT/'private/driver.pkl').exists();driver=Driver()
        else:driver=cloudpickle.loads((ROOT/'private/driver.pkl').read_bytes())
        answers=[]
        if args.answers:
            visible={x['public']['ticket']:x for x in json.loads((ROOT/'pending.json').read_text())}
            for ticket,value in json.loads(Path(args.answers).read_text()).items():
                x=visible[ticket];a=dict(ticket=ticket,context_sha256=x['public']['context_sha256'])
                if x['kind']=='plan':a['plan']=value
                else:a.update(value)
                answers.append(a)
        print(run.dumps(driver.advance(answers)))

if __name__=='__main__':main()
