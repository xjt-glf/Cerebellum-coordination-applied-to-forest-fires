"""Second review of original PPO plans and new causal observations, in a separate desk."""
import argparse
import os
import sys
import time
from pathlib import Path

from . import review_station as station
from ...joint_control.fire_gate import planner

REVISION = os.environ.get('BRAIN_PLANNER_REVIEW_VERSION','2')
assert REVISION in ('2','3')
ROOT = station.ROOT.parent / ('new40_planner_revision_v'+REVISION)
DESK = Path(os.environ['BRAIN_VALIDATOR_BRANCH_DESK']) if 'BRAIN_VALIDATOR_BRANCH_DESK' in os.environ else ROOT / 'desk'
GUIDE = """Use only the displayed request-time public observation. Goal: minimize the 600-step burned area.
Each powered UAV has sensing radius 4; its coverage reaches people within 12. People move 0.5 cells/step and
extinguish within Chebyshev radius 2. A person loses an active remote assignment on leaving coverage.
All UAVs share their map, but a disconnected person cannot receive it. Forecast delivery and the next
20 formal steps. Never assume a fresh packet or fire locations in unknown tiles.
Opening: when people start bunched on an edge, plan how an aircraft will actually escort/reach them
while the other scouts search separate inward and cross-field corridors. Try complementary, reachable
forward staging for idle squads instead of one target for all. Do not chain long arbitrary staging moves.
Known fire: direct available separated responders to viable observed flanks, especially a second uncovered
front or an advancing edge. Prefer short near-side approaches rather than crossing a fire. If containing
fixes a crew on stale/blocked geometry, use a nearby explicit healthy approach waypoint; it releases on arrival.
Use specific IDs to keep working people and split redundant or idle responders. Leave an order blank only
when ground autonomy or a current reachable goal is appropriate. Check remaining horizon, active/pending
waypoint, recent progress and telemetry age. Avoid abandoning useful crews, chasing stale centroids, or
sacrificing a productive front to cover a remote one. Maintain data contact at crew dispatch/handover.
Mid/late: revisit the already known flanks when active ground control fails or a second front remains unattended.
Scout empty sectors if there is no stronger use. Keep viable charge/relief commitments. No hindsight, outcomes or seed IDs.
"""
if REVISION=='3':
    GUIDE += """
Front-focused review. 'EDGE' is public sensor evidence. For each open front it gives cells newly burning
on previously known healthy terrain (G), newly discovered burning cells on previously unknown terrain (D),
freshest UAV sighting age (A), and up to five separated healthy service points as x,y:active cells within
the responders' two-cell action radius @ last UAV sighting age. Unknown sighting age is marked '?'. Small
public fires of one or two cells are included. Data reflect the request snapshot, not the later true fire.
Make ground orders operational. On observable fire, read the numbers: is any currently reported target
actually within two cells of a viable fire edge, will it be reached before the horizon, are all ten people
heading to the same site while another active front grows? Send underused teams to different *specific*
healthy edge positions, ideally where one responder can reach multiple known burning cells, without
moving responders already doing valuable work. An intermediate staging point 20+ cells from a viable
fire needs a concrete relay/route reason. Small recent fires with a short intercept can deserve priority.
Don't infer physical spread from new discovery alone. For stale fire, scout the last known active edge to
refresh its status; for freshly growing fronts work both adjacent downwind edge segments with separate
small teams. Distinct individual intercept positions avoid ten responders extinguishing the same cells.
A base at (0,50) can carry commands within 15, while a UAV flight within 12 is needed to share its fire
map with personnel. Give distant unserved fronts a travelling party and a practical relay handoff. Check
non-operational crews late, even if the autos show a destination: it may be far from every active front.
"""

def init():
    station.DESK = DESK
    station.init()
    (DESK/'live').mkdir(exist_ok=True)


def obtain(frame, ticket):
    public = planner.visible(frame)
    key = planner.key(public)
    (DESK/'live'/key).touch(exist_ok=True)
    return station.obtain(frame, ticket)


def pending(actor, limit):
    # Original signed plans are archived drafts awaiting a new review. Live tasks
    # take precedence so background review cannot block active simulation workers.
    requests = station.names(DESK/'requests')
    drafts = station.names(DESK/'drafts')
    answers = station.names(DESK/'answers')
    live = station.names(DESK/'live')
    work = [('review', k) for k in drafts-answers] + [('draft', k) for k in requests-drafts]
    work.sort(key=lambda x: (x[1] not in live, x[0] != ('review' if actor in ('north','lead') else 'draft'), x[1]))
    count = 0
    for role, key in work:
        dest = DESK/('answers' if role=='review' else 'drafts')/key
        draft = station.read(DESK/'drafts'/key) if role=='review' else None
        if draft and draft['actor']==actor:
            continue
        lease = DESK/'leases'/(role+'-'+key)
        try:
            if time.time()-lease.stat().st_mtime > 300:
                lease.unlink(missing_ok=True)
        except FileNotFoundError:
            pass
        station.once(lease, actor)
        if not lease.is_file() or station.read(lease)!=actor or dest.exists():
            continue
        obs=station.read(DESK/'requests'/key)
        print(role,key[:12],station.describe(obs))
        if 'front_evidence' in obs:
            def value(x):
                return '?' if x is None else str(x)
            parts=[]
            for e in obs['front_evidence']:
                points='/'.join(f'{x},{y}:{n}@{value(age)}' for x,y,n,age in e['sites'])
                parts.append(f"F{e['front']} G{e['known_growth']} D{e['discovered']} A{value(e['freshest_uav_fire_view'])} [{points}]")
            print('EDGE since',obs['prior_request_t'],*parts)
        if draft:
            print('DRAFT',draft['raw'])
        count+=1
        if count==limit:
            break
    return count


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('actor',choices=['east','west','north','lead'])
    cli.add_argument('mode',choices=['read','send','detail','guide'])
    cli.add_argument('--limit',type=int,default=5)
    cli.add_argument('--wait',type=int,default=0)
    cli.add_argument('--key')
    args=cli.parse_args()
    init()
    if args.mode=='read':
        deadline=time.monotonic()+min(45,args.wait)
        while True:
            if (DESK/'COMPLETE').exists():
                print('COMPLETE')
                break
            if pending(args.actor,args.limit) or time.monotonic()>=deadline:
                break
            time.sleep(.6)
    elif args.mode=='send':
        for line in sys.stdin:
            if line.strip():
                role,body=line.strip().split(maxsplit=1)
                assert role in ('review','draft')
                station.submit(role,args.actor,body)
    elif args.mode=='detail':
        print(next((DESK/'requests').glob(args.key+'*')).read_text())
    else:
        print(GUIDE)
