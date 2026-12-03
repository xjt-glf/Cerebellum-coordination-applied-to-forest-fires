"""Replay completed trajectories while the public-only planner continues.

Only completion counts are printed. Outcomes are never displayed to the planner.
"""
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor

from ..mac_gate import run
from .baseline_suite import ROOT, jsonl, replay_one


def evidence(m):
    path=ROOT/'private'/m['key']
    names=['metrics.json','eval_steps.json','requests.json']
    if (path/'validator_transitions.json').exists(): names.append('validator_transitions.json')
    files={n:hashlib.sha256((path/n).read_bytes()).hexdigest() for n in names}
    tickets={r['ticket'] for r in json.loads((path/'requests.json').read_text())}
    public=[r for r in jsonl(ROOT/'public_prompts.jsonl') if r['ticket'] in tickets]
    replies=[r for r in jsonl(ROOT/'responses.jsonl') if r['ticket'] in tickets]
    return dict(files=files,public_sha=hashlib.sha256(run.dumps(public).encode()).hexdigest(),
                replies_sha=hashlib.sha256(run.dumps(replies).encode()).hexdigest(),
                metric_sha=hashlib.sha256(run.dumps(m).encode()).hexdigest())


def checked(m):
    before=evidence(m); key=replay_one(m); assert evidence(m)==before
    return dict(key=key,passed=True,evidence=before)


def main():
    path=ROOT/'replay_checks.jsonl'
    saved={r['key']:r for r in jsonl(path)} if path.exists() else {}
    running={}
    with ProcessPoolExecutor(max_workers=2) as pool:
        while True:
            metrics=ROOT/'private/metrics.jsonl'
            rows=jsonl(metrics) if metrics.exists() else []
            for m in rows:
                if m['key'] not in saved and m['key'] not in running:
                    running[m['key']]=pool.submit(checked,m)
            for key,future in list(running.items()):
                if future.done():
                    result=future.result();run.append(path,result);saved[key]=result;del running[key]
                    print(run.dumps(dict(replayed=len(saved),total=40)),flush=True)
            if len(saved)==40:
                break
            time.sleep(10)


if __name__=='__main__':main()
