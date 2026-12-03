"""Display observations and transcribe explicit model text. No action suggestion or selection."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def pending():
    frames={}
    for file in (ROOT/'inbox').glob('*'):
        if file.suffix=='.tmp':continue
        try:p=json.loads(file.read_text())
        except FileNotFoundError:continue
        h=p['context_sha256']
        if not (ROOT/'answers'/h).exists():frames[h[:8]]=p
    return frames

def point(v):
    return ','.join(str(round(x)) for x in v[:2])
def show(p):
    f=p['frame'];d=f['delay_prediction']
    print(p['context_sha256'][:8], 'step',f['t'],'delay',round(d['mean']),round(d['p90']),'wind',point([100*v for v in f['wind'][:2]]),'expl/cov',round(100*f['progress'][0]),round(100*f['progress'][3]))
    print('U xy/E/return_margin',' '.join(point(u[1:3])+'/'+str(round(u[3]))+'/'+str(round(u[6])) for u in f['U']))
    print('P id:xy@age(task:goal,ttl)',' '.join(str(p[0])+':'+point(p[1:3])+('@'+str(p[4]) if p[4] or not p[3] else '')+('('+str(p[5])+':'+(point(p[7]) if p[7] else '-')+','+str(p[8])+')' if p[5]!='auto' else '') for p in f['P']))
    print('F xy/size/sides',' '.join(point(c)+'/'+str(c[2])+'/'+''.join(s for s,v in zip('wesn',c[3:]) if v is not None) for c in f['F']))
    print('unknown tiles x-major, 0..9',' '.join(''.join(str(min(9,round(r[1]/40))) for r in f['R'][i:i+5]) for i in range(0,len(f['R']),5)))
def decode(command,reason):
    air,crew=command.split('|')
    def xy(token):
        a,b=map(int,token.split(','));assert 0<=a<100 and 0<=b<100
        return [a,b]
    uavs=[]
    for tok in air.split():
        if tok=='c':order={'task':'charge'}
        elif tok.startswith('r'):order={'task':'relay','rescuer_id':int(tok[1:])}
        else:order={'task':'explore','target':xy(tok)}
        uavs.append(order)
    assert len(uavs)==4
    people=[];assigned=set()
    for tok in crew.split():
        ids,task,tgt,ttl=tok.split(':')
        ids=[int(k) for k in ids.split(',')];assert not assigned.intersection(ids) and all(1<=k<=10 for k in ids)
        assigned.update(ids)
        if task=='m':order={'task':'move'}
        else:order={'task':'contain','approach_sector':{'w':'west','e':'east','s':'south','n':'north','a':'any'}[task]}
        people.append(dict(order,person_ids=ids,target=xy(tgt),valid_for_ticks=int(ttl)))
    return dict(uavs=uavs,people=people,review=reason)
def save():
    req=pending()
    for line in sys.stdin:
        key,command,reason=line.strip().split(';')
        p=req[key];h=p['context_sha256'];plan=decode(command,reason)
        if not reason.strip():raise ValueError('A review must be recorded')
        path=ROOT/'answers'/h;tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(hash=h,command=command,plan=plan,author='in-session Codex',source='direct explicit command'),ensure_ascii=False))
        tmp.replace(path)
if __name__=='__main__':
    if sys.argv[1]=='send':save()
    else:
        for p in sorted(pending().values(),key=lambda p:(p['frame']['t'],p['context_sha256'])):show(p)
