"""Blind public observation viewer and literal transcription of assistant orders."""
import hashlib,json,sys,time
from .protocol import OUT,atomic,read
def visible(f):
    fields=['t','U','P','F','R','progress','wind','delay_prediction','missions']
    return {k:f[k] for k in fields}
def key(f):
    return hashlib.sha256(json.dumps(f,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def obtain(frame,ticket,stage):
    f=visible(frame);h=key(f);root=OUT/stage
    inbox=root/'inbox'/ticket;answer=root/'answers'/h
    if not answer.exists():
        atomic(inbox,dict(hash=h,observation=f))
        while not answer.exists():time.sleep(.12)
    a=read(answer);assert a['hash']==h
    inbox.unlink(missing_ok=True)
    return h,a['plan']
def pending(stage):
    root=OUT/stage;out={}
    for p in (root/'inbox').glob('*'):
        if p.suffix=='.partial':continue
        try:q=read(p)
        except FileNotFoundError:continue
        if not (root/'answers'/q['hash']).exists():out[q['hash'][:8]]=q
    return out
def xy(a):return ','.join(str(round(i)) for i in a[:2])
def describe(q):
    f=q['observation'];d=f['delay_prediction']
    u=' '.join(xy(v[1:3])+'/'+str(round(v[3])) for v in f['U'])
    p=[]
    for ids in ([1,2,3],[4,5,6],[7,8,9,10]):
        ps=[f['P'][i-1] for i in ids]
        rep=ps[len(ps)//2]
        p.append(xy(rep[1:3])+':'+rep[5][:2]+('/'+xy(rep[7]) if rep[7] else '')+'@'+str(max(x[4] for x in ps)))
    fires=' '.join(xy(c)+'/'+str(c[2])+'/'+''.join(s for s,v in zip('wesn',c[3:]) if v is not None) for c in f['F'])
    tiles=[''.join(str(min(9,round(r[1]/40))) for r in f['R'][i:i+5]) for i in range(0,len(f['R']),5)]
    print(q['hash'][:8],f['t'],'d',d['p50'],d['p90'],'U',u,'P',' '.join(p),'F',fires,'Z','.'.join(tiles))
def decode(f,raw,reason):
    air,crew=raw.split('|');u=[];gs={'a':[1,2,3],'b':[4,5,6],'c':[7,8,9,10]}
    def coords(t):
        x,y=map(int,t.split(','));assert 0<=x<100 and 0<=y<100;return [x,y]
    for t in air.split():
        if t=='c':order=dict(task='charge')
        elif t.startswith('r'):order=dict(task='relay',rescuer_id=int(t[1:]))
        else:order=dict(task='explore',target=coords(t))
        u.append(order)
    assert len(u)==4
    people=[];assigned=set()
    for item in crew.split():
        who,goal=item.split(':');ids=gs[who] if who in gs else list(map(int,who.split(',')))
        assert all(1<=i<=10 for i in ids) and not assigned.intersection(ids)
        assigned.update(ids)
        if ',' in goal:order=dict(task='move',target=coords(goal))
        else:
            c=f['F'][int(goal[:-1])];side=goal[-1]; assert side in 'wesna'
            order=dict(task='contain',target=list(map(round,c[:2])),approach_sector=dict(w='west',e='east',s='south',n='north',a='any')[side])
        people.append(dict(order,person_ids=ids,valid_for_ticks=220))
    assert reason.strip()
    return dict(uavs=u,people=people,review=reason)
if __name__=='__main__':
    stage=sys.argv[1];qs=pending(stage)
    if len(sys.argv)>2:
        for line in sys.stdin:
            k,raw,reason=line.strip().split(';',2);q=qs[k];f=q['observation'];h=q['hash']
            atomic(OUT/stage/'answers'/h,dict(hash=h,raw=raw,review=reason,observation=f,plan=decode(f,raw,reason)))
    else:
        for q in sorted(qs.values(),key=lambda q:(q['observation']['t'],q['hash'])):describe(q)
