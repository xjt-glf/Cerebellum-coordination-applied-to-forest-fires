"""Re-execute archived answers without planning or outcome selection."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from .core import frozen_actor,load,rng_state,dump
from .runner import Run

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path('..'));a=ap.parse_args();root=a.root.resolve();orig=root/'runs';out=root/'replay';out.mkdir(exist_ok=False);(out/'private').mkdir()
    torch.set_num_threads(1);low=frozen_actor();high=load('research_outputs/allocator_actor_obs_v3.pt')
    frames={p['ticket']:{k:v for k,v in p.items() if k!='sha256'} for p in map(json.loads,(orig/'public_prompts.jsonl').read_text().splitlines())}
    manifest=json.loads((orig/'private/run_manifest.json').read_text());results=[]
    # Retain correct per-run RNG behavior without writing hundreds of redundant checkpoints.
    def light_save(self):self.rng=rng_state()
    Run.save=light_save
    for m in manifest:
        start=time.time();r=Run(out,m['seed'],m['arm'],m['key'],low,high);n=0
        while r.env.w.t<600:
            r.advance()
            if r.pending:
                p=r.pending['public'];assert p==frames[p['ticket']],f"Public frame diverged: {p['ticket']}"
                r.respond(json.loads((orig/'processed'/f"{p['ticket']}.json").read_text()));n+=1
        old=[json.loads(x) for x in (orig/f"eval_{r.key}.jsonl").read_text().splitlines()]
        assert r.fb.eval_steps==old,f'Curve divergence {r.key}'
        oldcycles=json.loads((orig/f'cycles_{r.key}.json').read_text())
        def strip(c):return {k:v for k,v in c.items() if k!='response_wall_seconds'}
        assert list(map(strip,r.cycles))==list(map(strip,oldcycles))
        oldevents=json.loads((orig/f'personnel_{r.key}.json').read_text());assert r.env.e.personnel_controller.events==oldevents
        r.env.close();v=dict(seed=r.seed,arm=r.arm,key=r.key,steps=600,frames=n,public_frames_exact=True,curves_exact=True,cycles_exact=True,personnel_events_exact=True,seconds=round(time.time()-start,2));results.append(v);print(dump(v),flush=True)
        (out/'audit.json').write_text(json.dumps(results,indent=2)+'\n')
    print('PASS: all 21 full trajectories replay exactly.',flush=True)
if __name__=='__main__':main()
