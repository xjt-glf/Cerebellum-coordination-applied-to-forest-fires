"""Two signatures per public observation; no outcome or experiment arm in the desk."""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import time
import uuid

from ...joint_control.fire_gate import planner


ROOT = Path(__file__).resolve().parents[4] / 'output/return_validator_refinement_20261127/reviewed10_v1'
DESK = Path(os.environ.get('BRAIN_REVIEW_DESK', ROOT / 'desk'))
REVIEW_FIELD = 'Direct GPT-6.1 Sol planner order'  # Literal payload used by the frozen lookup
GUIDE = """Use the request-time public snapshot. The first priority is limiting final burned cells.
Keep genuinely useful ongoing ground work. A blank crew section preserves current orders and
allows unassigned people to act on their personal map. A no-fire snapshot can justify forward
staging idle people when accessible, but not repeatedly diverting active teams. Maintain a
scout footprint in high-gain unseen tiles; finish useful scout commitments. Space scouts
according to their current position and actual 9x9 gains. A scout also supplies coverage.
Add relays only where link geometry, stale telemetry or an imminent handover warrants one.
When fire is visible, target workable unburned approaches; any picks a nearby valid local
approach on a person's own map. Use additional flanks for spatially suitable crews and split
by person ID where a group is dispersed. Prioritize short feasible ETAs and preserve working
or advancing people. If crews already attend one front, scout the rest or its outer flank
instead of repeatedly photographing its centroid. Read actual coordinates, reserve above
return-to-pad energy, time remaining, current goals, wind, predicted wait and mission
progress. Reviewers can replace the entire draft. Both roles see identical public data."""


def init():
    for name in ('requests', 'drafts', 'answers', 'leases'):
        (DESK / name).mkdir(parents=True, exist_ok=True)


def read(path):
    return json.loads(path.read_text())


def once(path, value):
    if path.exists():
        return
    tmp = path.with_name('.' + uuid.uuid4().hex)
    tmp.write_text(json.dumps(value, ensure_ascii=False))
    try:
        os.link(tmp, path)
    except FileExistsError:
        pass
    finally:
        tmp.unlink()


def obtain(frame, ticket):
    observation = planner.visible(frame)
    key = planner.key(observation)
    once(DESK / 'requests' / key, observation)
    answer = DESK / 'answers' / key
    while not answer.exists():
        time.sleep(.12)
    return key, read(answer)['plan']


def describe(f):
    def xy(point):
        return ','.join(str(round(v)) for v in point)
    ms = {m['id']:m for m in f['missions']}
    air = []
    for i,x,y,energy,order,dist,margin,pad,_,gain,links in f['U']:
        task, goal, person = order
        job = (xy(goal) if goal else '-') if task == 0 else ('r'+str(person) if task == 1 else 'c')
        air.append(f'{xy([x,y])}/E{round(energy)}/M{round(margin)}/{job}/g{gain}/L{",".join(map(str,links)) or "-"}')
    people = []
    for i,x,y,covered,age,task,state,target,ttl,pending in f['P']:
        m = ms[i]
        people.append(f'{xy([x,y])}:{age}:{task[:2]}/{state[:3]}/{xy(target) if target else "-"}/p{round(m["progress"])}/s{int(m["stalled"])}')
    fires = ['/'.join([xy(c[:2]),str(c[2])]+[xy(x) if x else '-' for x in c[3:]]) for c in f['F']]
    tiles = [xy(row[2:4])+'='+str(row[4]) for row in f['R'] if row[4] >= 25]
    d = f['delay_prediction']
    return (f't{f["t"]} d{d["p50"]:.0f}/{d["p90"]:.0f} wind{f["wind"]} U '+ ' '.join(air)
            +' P '+' '.join(people)+' F '+' '.join(fires)+' R '+' '.join(tiles))


def names(directory):
    return {p.name for p in directory.iterdir() if re.fullmatch('[0-9a-f]{64}',p.name)}


def claim(role, actor, limit):
    source, dest = ('requests','drafts') if role == 'draft' else ('drafts','answers')
    pending = names(DESK/source) - names(DESK/dest)
    count = 0
    for key in sorted(pending):
        lease = DESK/'leases'/(role+'-'+key)
        try:
            if time.time()-lease.stat().st_mtime > 90:
                lease.unlink(missing_ok=True)
        except FileNotFoundError:
            pass
        once(lease, actor)
        if not lease.exists() or read(lease) != actor:
            continue
        if (DESK/dest/key).exists():
            continue
        print(key[:12], describe(read(DESK/'requests'/key)))
        if role == 'review':
            print('DRAFT',read(DESK/'drafts'/key)['raw'])
        count += 1
        if count == limit:
            break
    return count


def submit(role, actor, line):
    prefix, raw, *reason = line.strip().split(';')
    assert re.fullmatch('[0-9a-f]{12}', prefix)
    request, = (DESK/'requests').glob(prefix+'*')
    key = request.name
    obs = read(request)
    dest = DESK/('drafts' if role == 'draft' else 'answers')/key
    if dest.exists():
        return
    assert read(DESK/'leases'/(role+'-'+key)) == actor
    if role == 'draft':
        planner.decode(obs,raw,REVIEW_FIELD)
        once(dest,dict(hash=key,raw=raw,actor=actor))
    else:
        draft = read(DESK/'drafts'/key)
        assert actor != draft['actor'] and reason and reason[0].strip()
        if raw == 'keep':
            raw = draft['raw']
        plan = planner.decode(obs,raw,REVIEW_FIELD)
        once(dest,dict(hash=key, observation=obs, raw=raw, plan=plan, draft=draft['raw'],
                       drafter=draft['actor'],reviewer=actor,reason=';'.join(reason)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('role',choices=('draft','review'))
    parser.add_argument('actor',choices=('east','west','north','lead'))
    parser.add_argument('mode',choices=('read','send','detail'))
    parser.add_argument('--limit',type=int,default=5)
    parser.add_argument('--wait',type=int,default=0)
    parser.add_argument('--key')
    args = parser.parse_args()
    init()
    if args.mode == 'detail':
        assert re.fullmatch('[0-9a-f]{12}',args.key)
        print(next((DESK/'requests').glob(args.key+'*')).read_text())
    elif args.mode == 'send':
        for line in sys.stdin:
            if line.strip():
                submit(args.role,args.actor,line)
    else:
        deadline = time.monotonic()+min(args.wait,45)
        while True:
            if (DESK/'COMPLETE').exists():
                print('COMPLETE')
                break
            if claim(args.role,args.actor,args.limit) or time.monotonic() >= deadline:
                break
            time.sleep(.4)
