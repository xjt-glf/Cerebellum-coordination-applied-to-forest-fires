"""Read the same public view for each arm. Transcribe explicit assistant orders."""
import sys
from pathlib import Path
STORE=Path(__file__).resolve().parents[4]/"output/return_gate_20261118/live"
from ..fire_gate import planner
from ..fire_gate.protocol import atomic, read


def pending():
    items={}
    for path in (STORE/'inbox').iterdir():
        if path.suffix=='.partial':continue
        try:item=read(path)
        except FileNotFoundError:continue
        if not (STORE/'answers'/item['hash']).exists():items[item['hash'][:8]]=item
    return items


def describe(h,f):
    def xy(p):return ','.join(str(int(round(v))) for v in p)
    u=' '.join(xy(r[1:3])+'/'+str(round(r[3])) for r in f['U'])
    crew=' '.join(xy(p[1:3])+('/'+str(p[4]) if p[4]>2 else '') for p in f['P'])
    fire=' '.join(xy(c[:2])+'/'+str(c[2])+'/'+''.join(s for s,v in zip('wesn',c[3:]) if v is not None) for c in f['F'])
    z='.'.join(''.join(str(min(9,round(v[1]/40))) for v in f['R'][i:i+5]) for i in range(0,25,5))
    print(h,f['t'],'d',f['delay_prediction']['p50'],'u',u,'p',crew,'f',fire,'z',z)


if __name__=='__main__':
    items=pending()
    if len(sys.argv)>1 and sys.argv[1]=='send':
        for line in sys.stdin:
            if not line.strip():continue
            h,raw=line.strip().split(';',1);item=items[h]
            plan=planner.decode(item['observation'],raw,'Direct assistant order from request-time public telemetry.')
            atomic(STORE/'answers'/item['hash'],dict(**item,raw=raw,plan=plan))
    else:
        for h,item in sorted(items.items(),key=lambda kv:(kv[1]['observation']['t'],kv[0])):
            describe(h,item['observation'])
