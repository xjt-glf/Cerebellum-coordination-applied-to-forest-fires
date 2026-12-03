"""Factor the consistently helpful missed veto without changing the signed command bank."""
from concurrent.futures import ProcessPoolExecutor
from .runtime import ROOT,configure,read,atomic
from . import geometry,precision_eval
from .. import engine,common

SEED,BAND,REP,T=18427307,1,0,80
D=ROOT/'diagnosis'/'v9_missed_parts'
MODES=('air_only','crew_only','neither')


def run(mode):
    src=ROOT/precision_eval.FRESH/f'{SEED}_{BAND}_{REP}_accept'
    target=next(v for v in read(src/'decisions.json') if v.get('arrival')==T)
    out=D/mode
    if (out/'comparison.json').exists():return
    configure()
    engine.encode=geometry.encode
    hits=[]
    def change(env,frame,action,plan,n,row):
        if row['arrival']==T:
            assert row['hash']==target['hash']
            hits.append(row['hash'])
            if mode in ('crew_only','neither'):
                plan['uavs']=env.peek()['rl']
            if mode in ('air_only','neither'):
                plan['people']=[]
    result,rows=engine.run(SEED,BAND,REP,engine.accept_all,f'miss_parts_{mode}',out,change)
    assert len(hits)==1 and read(out/'steps.json')[:T]==read(src/'steps.json')[:T]
    atomic(out/'comparison.json',dict(mode=mode,burn=result['burn'],arrival=T,hash=target['hash'],
         full_adopt=read(src/'result.json')['burn'],
         full_veto=read(ROOT/'missed_precision'/f'{SEED}_{BAND}_{REP}_{T}/0_0.json')['burn'],
         description='Diagnostic only. Hold successful-adoption metadata fixed and remove exactly the specified content at the index event; subsequent gate decisions may differ.'))


if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(run,MODES))
