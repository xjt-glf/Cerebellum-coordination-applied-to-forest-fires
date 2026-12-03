"""Post-hoc execution diagnostics; original trajectories and runtime stay frozen."""
import json,math
from pathlib import Path
import numpy as np
from .core import CausalEnv,seed_all

def main():
    root=Path('..').resolve();seed_all(321);env=CausalEnv(19001000,4);e=env.e;r=e.rescuers[0];e.rescuers=[r]
    e.grid['burning_state'][:]=0;r.map_info[:]=0;r.x,r.y=98.5,50.;r.target_pos=(99.,50.);r.status='commanded';r.cached_path=None;r.cached_path_target=None
    positions=[]
    for _ in range(25):e.move_rescuers_one_step();positions.append([r.x,r.y])
    assert positions==[[98.5,50.]]*25
    r.target_pos=(97.,50.);r.status='commanded';r.cached_path=None;r.cached_path_target=None
    for _ in range(4):e.move_rescuers_one_step()
    assert r.x<98.5
    frames=[json.loads(x) for x in (root/'runs/public_prompts.jsonl').read_text().splitlines()];by={p['ticket']:p['frame'] for p in frames}
    before=by['898519-013'];after=by['898519-014'];p0=next(p for p in before['P'] if p[0]==3);p1=next(p for p in after['P'] if p[0]==3)
    result={'boundary_goal_reproducer':{'start':[98.5,50],'integer_goal':[99,50],'steps':25,'positions_unchanged':True,'interior_goal':[97,50],'interior_position_after4':[r.x,r.y],'cause':'BFS may target grid index 99, but ordinary movement is clamped to H-1.5 = 98.5. The goal cannot be reached; the escape branch can also place people at index99 before the clamp.'},'observed_local_reversal':{'seed':19001001,'arm':'E','t0':360,'t1':380,'person_id':3,'before':p0,'after':p1,'east_target':[79,50],'distance_before':math.dist(p0[1:3],[79,50]),'distance_after':math.dist(p1[1:3],[79,50])},'scope':'Diagnostic only. Boundary issue is proven for this controlled state; its aggregate contribution to these outcomes is not established. No original-run source edits or selective reruns.'}
    (root/'analysis/execution_diagnostics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False));env.close()
if __name__=='__main__':main()
