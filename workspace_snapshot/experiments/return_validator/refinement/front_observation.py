"""Display-only summaries of the shared aircraft map at request time."""
import math
from collections import Counter

import numpy as np


def fire_memory(env, observation, past):
    from lowlevel.obs_builder import shared_cache
    cache=shared_cache(env.env.e)
    shared=cache['M']
    now=observation['t']
    seen=env.survey_seen
    # Explicit map argument is essential: nobody's disconnected private map is used.
    tiny=[c for c in env.env.e.known_fire_clusters(map_info=shared,min_cells=1)
          if c['size']<3 and not c['contained']]
    clusters=[*cache['clusters'],*tiny]
    fronts=[list(f) for f in observation['F']]
    assert len(fronts)==len(cache['clusters'])
    for c in tiny:
        cx,cy=c['centroid']
        sides=[]
        for dx,dy in [(-1,0),(1,0),(0,-1),(0,1)]:
            pts=[q for q in c['approach'] if (q[0]-cx)*dx+(q[1]-cy)*dy>=abs((q[0]-cx)*dy-(q[1]-cy)*dx)]
            sides.append(list(min(pts,key=lambda q:math.dist(q,(cx,cy)))) if pts else None)
        fronts.append([round(cx,1),round(cy,1),c['size'],*sides])
    observation['F']=fronts
    evidence=[]
    for i,c in enumerate(clusters):
        cells=set(map(tuple,c['cells']))
        edge=set(map(tuple,c['approach']))
        # A new observation on a previous request's unknown tile is not evidence of spread.
        growth=sum(int(past['known'][q]==0) for q in cells) if past else 0
        discovery=sum(int(past['known'][q]<0) for q in cells) if past else len(cells)
        sample_age=[now-int(seen[q]) for q in cells if seen[q]>=0]
        evidence_age=min(sample_age) if sample_age else None
        # Representatives of known healthy approaches with live fire within suppression radius.
        # Rank by local fire contacts, spacing points apart. Coordinates are evidence only.
        wind=observation['wind'];cx,cy=c['centroid']
        density=Counter()
        for x,y in cells:
            for xx in range(x-2,x+3):
                for yy in range(y-2,y+3):
                    if (xx,yy) in edge:
                        density[xx,yy]+=1
        pts=sorted(edge,key=lambda q:(-density[q],-((q[0]-cx)*wind[0]+(q[1]-cy)*wind[1]),q))
        sites=[]
        for x,y in pts:
            if all(math.hypot(x-a[0],y-a[1])>=5 for a in sites):
                assert shared[x,y]==0
                sites.append([x,y,density[x,y],now-int(seen[x,y]) if seen[x,y]>=0 else None])
            if len(sites)==5: break
        evidence.append(dict(front=i,size=c['size'],known_growth=growth,discovered=discovery,
                             freshest_uav_fire_view=evidence_age,sites=sites))
    observation['front_evidence']=evidence
    observation['prior_request_t']=past['t'] if past else None
    # Include the factual feedback even where a current target is an automatic one,
    # not an explicit prior order. Ground-side information is already delivered telemetry.
    return dict(t=now,known=np.array(shared,copy=True))
