"""Public-only text interface for manually answering asynchronous planner requests."""
import itertools
import math
import copy
import sys
import json
from pathlib import Path

OUT=Path(__file__).resolve().parents[3]/'output/request_value_gate_v1/development'
INBOX=OUT/'inbox'
ANS=OUT/'answers'
GROUPS={'a':[1,2,3],'b':[4,5,6],'c':[7,8,9,10]}
SECTORS={'w':'west','e':'east','s':'south','n':'north','a':'any'}
def atomic(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def draft(f):
    """Coordinates and routing aid for the planner; every answer needs explicit review."""
    groups=[f['P'][i] for i in (1,4,7)]
    d=f['delay_prediction']['p90']
    def dist(a,b):return math.dist(a,b)
    air=['c']*4
    live=[i for i,u in enumerate(f['U']) if u[3]>0 and u[6]>2.5*(d+27)]
    crews=[i for i in range(3)]
    # Assign scarce aircraft to distinct dispersed crews by distance, packet age and group size.
    pairs=min(((sum(dist(f['U'][a][1:3],groups[g][1:3])-min(groups[g][4],40)*.7-(4 if g==2 else 0)
                   for a,g in zip(aa,gg)),aa,gg)
               for aa in itertools.permutations(live,min(len(live),3))
               for gg in itertools.permutations(crews,min(len(live),3))),key=lambda v:v[0])
    for a,g in zip(pairs[1],pairs[2]):air[a]='r'+str(groups[g][0])
    for i in set(live)-set(pairs[1]):
        u=f['U'][i]
        z=max(f['R'],key=lambda r:r[1]-.75*dist(u[1:3],r[2:4]))
        air[i]=f'{z[2]},{z[3]}'
    # A sector named in a new order must actually be visible at request time.
    active=[i for i,c in enumerate(f['F']) if any(t is not None for t in c[3:])]
    orders=[]
    if active:
        def cost(combo):
            total=0.
            for g,j in enumerate(combo):
                c=f['F'][j];p=groups[g];tips=[t for t in c[3:] if t is not None]
                total+=min(dist(p[1:3],t) for t in tips)*.65
                if p[7] is not None and dist(p[7],c[:2])<14:total-=15
            return total+sum(50+min(180,f['F'][i][2])*.28 for i in active if i not in combo)
        combo=min(itertools.product(active,repeat=3),key=cost)
        for g,j in enumerate(combo):
            p=groups[g];c=f['F'][j]
            if p[5]=='contain' and p[7] is not None and dist(p[7],c[:2])<14 and p[8] is not None and p[8]>45:continue
            side=min((dist(p[1:3],t),sec) for t,sec in zip(c[3:],'wesn') if t is not None)[1]
            orders.append('abc'[g]+':'+str(j)+side)
    return ' '.join(air)+'|'+' '.join(orders)


def render(p):
    f=p['frame']
    def xy(x,y):return f'{round(x)},{round(y)}'
    fronts=' '.join(xy(c[0],c[1])+'/'+str(c[2]) for c in f['F'])
    air=' '.join(xy(u[1],u[2])+'/'+str(round(u[3])) for u in f['U'])
    crews=[]
    for g,ids in GROUPS.items():
        ps=[f['P'][i-1] for i in ids]
        rep=ps[len(ps)//2]
        crews.append(g+xy(rep[1],rep[2])+('~' if rep[4]>9 else '')+('/'+xy(*rep[7]) if rep[7] is not None else ''))
    z=sorted(f['R'],key=lambda r:r[1],reverse=True)[:3]
    return f"{p['context_sha256'][:10]} {f['t']} d{round(f['delay_prediction']['p90'])} F[{fronts}] {' '.join(crews)} E{"/".join(str(round(u[3])) for u in f['U'])} > {draft(f)}"


def plan(f, line):
    if line=='!':line=draft(f)
    air,people=line.strip().split('|')
    if air=='=':air=draft(f).split('|')[0]
    if people=='=':people=draft(f).split('|')[1]
    u=[]
    for i,t in enumerate(air.split()):
        if t=='k':u.append(copy.deepcopy(f['wait'][i]))
        elif t=='c':u.append(dict(task='charge'))
        elif t.startswith('r'):u.append(dict(task='relay',rescuer_id=int(t[1:])))
        else:u.append(dict(task='explore',target=list(map(int,t.split(',')))))
    assert len(u)==4
    ps=[]
    for tok in people.split():
        groups,dest=tok.split(':')
        ids=sum([GROUPS[g] for g in groups],[])
        if ',' in dest: task='move'; point=list(map(int,dest.split(','))); opts={}
        else:
            task='contain'; point=f['F'][int(dest[:-1])][:2];opts={'approach_sector':SECTORS[dest[-1]]}
        ps.append(dict(task=task,person_ids=ids,target=list(map(round,point)),valid_for_ticks=250,**opts))
    review='Public snapshot decision. Aircraft: '+air+'. Crew assignments: '+(people.strip() or 'retain existing orders')+'.'
    return dict(uavs=u,people=ps,review=review)


def inbox():
    if not INBOX.exists():return {}
    prompts={}
    for p in sorted(INBOX.iterdir()):
        if p.is_file() and not p.name.endswith('.tmp'):
            try:v=json.loads(p.read_text())
            except (ValueError,FileNotFoundError):continue
            if not (ANS/v['context_sha256']).exists():prompts[v['context_sha256'][:10]]=v
    return prompts


if __name__=='__main__':
    if '--root' in sys.argv:
        OUT=Path(sys.argv[sys.argv.index('--root')+1]);INBOX=OUT/'inbox';ANS=OUT/'answers'
    if sys.argv[1]=='show':
        for p in inbox().values():print(render(p))
    elif sys.argv[1]=='send':
        pending=inbox()
        for s in sys.stdin:
            key,line=s.strip().split(' ',1);p=pending[key];h=p['context_sha256']
            atomic(ANS/h,dict(hash=h,command=line,plan=plan(p['frame'],line)))
