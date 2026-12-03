"""Closed-loop comparison of a frozen imitation gate; planner answers are manual."""
import argparse, json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import cloudpickle, torch
from . import run
from .model import Gate, parameter_hash
from .runtime import actors, ROOT as ONLINE_ROOT

BASE = ONLINE_ROOT.parent/'mac_gate_teacher_20261107'
ROOT = BASE/'closed_loop_round3'
CHECKPOINT = BASE/'gate_candidate_round3_frozen.pt'
SEED = 19007000

def save(d):
    p=ROOT/'driver.tmp'
    with p.open('wb') as f: cloudpickle.dump(d,f)
    p.replace(ROOT/'driver.pkl')

def start(v2_only=False):
    assert not (ROOT/'driver.pkl').exists()
    for d in (ROOT, ROOT/'private'): d.mkdir(parents=True,exist_ok=True)
    low,high=actors();checkpoint=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)
    model=Gate(checkpoint['dim']);model.load_state_dict(checkpoint['model']);model.eval()
    d=SimpleNamespace(model=model,cost=.001,updates=0,episodes=[],metrics=[])
    groups=['R','H','B','student_relational' if v2_only else 'student_deterministic']
    if v2_only:
        c=torch.load(BASE/'gate_relational_v2.pt',map_location='cpu',weights_only=False)
        d.v2_model=Gate(c['dim']);d.v2_model.load_state_dict(c['model']);d.v2_model.eval()
    d.episodes=[run.Episode(SEED,k,i,low,high) for i,k in enumerate(groups)]
    run.atomic(ROOT/'config.json',{'seed':SEED,'gate_hash':parameter_hash(d.v2_model if v2_only else model),'gate':'frozen behavior cloning; deterministic argmax','groups':groups,'planner':'in-session manual; same public protocol','delay':'shared synthetic model and timings; random draws can differ after trajectories diverge','limitation':'single scenario, exploratory; no causal statistical conclusion'})
    return d

def advance(d,answer=None):
    waiting=[e for e in d.episodes if e.pending]
    if answer is not None:
        matches=[e for e in waiting if e.pending['public']['ticket']==answer['ticket']]
        assert len(matches)==1
        matches[0].respond(answer,d)
    for e in d.episodes:
        if not e.done and not e.pending:
            actor = SimpleNamespace(model=d.v2_model,cost=d.cost,updates=d.updates) if e.kind=='student_relational' else d
            e.advance(actor)
            if e.env.w.t==600:
                m=e.finish();d.metrics.append(m);run.append(ROOT/'private/metrics.jsonl',m)
    pending=[dict(kind=e.kind,**e.pending['public']) for e in d.episodes if e.pending]
    run.atomic(ROOT/'pending.json',pending)
    status={'finished':[m['kind'] for m in d.metrics], 'pending':[{'kind':p['kind'],'ticket':p['ticket'],'t':p['frame']['t']} for p in pending]}
    run.atomic(ROOT/'status.json',status);save(d);return status

def main():
    global ROOT, SEED
    torch.set_num_threads(1);ap=argparse.ArgumentParser();ap.add_argument('--start',action='store_true');ap.add_argument('--add-relational',action='store_true');ap.add_argument('--v2-only',action='store_true');ap.add_argument('--root');ap.add_argument('--seed',type=int,default=SEED);ap.add_argument('--answer');args=ap.parse_args()
    if args.root:ROOT=Path(args.root).resolve()
    SEED=args.seed
    with patch.object(run,'ROOT',ROOT):
        if args.start:d=start(args.v2_only)
        else:
            with (ROOT/'driver.pkl').open('rb') as f:d=cloudpickle.load(f)
        if args.add_relational:
            assert not any(e.kind=='student_relational' for e in d.episodes)
            c=torch.load(BASE/'gate_relational_v2.pt',map_location='cpu',weights_only=False)
            d.v2_model=Gate(c['dim']);d.v2_model.load_state_dict(c['model']);d.v2_model.eval()
            low,high=actors();d.episodes.append(run.Episode(SEED,'student_relational',4,low,high))
            config=json.loads((ROOT/'config.json').read_text());config['groups'].append('student_relational');config['relational_gate_hash']=parameter_hash(d.v2_model);run.atomic(ROOT/'config.json',config)
        answer=json.loads(Path(args.answer).read_text()) if args.answer else None
        print(json.dumps(advance(d,answer),ensure_ascii=False))
if __name__=='__main__':main()
