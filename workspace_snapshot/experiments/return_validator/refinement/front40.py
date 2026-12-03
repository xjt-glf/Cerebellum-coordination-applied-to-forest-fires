"""Front evidence displayed only to planners; frozen gate, delay sampler, and executor."""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from statistics import mean
from decimal import Decimal, ROUND_HALF_UP

from . import renew40 as panel, renew40_desk as desk, review_station as station
from . import front_observation, fresh10, hundred, fixed50
from .runtime import read, atomic, digest
from .. import engine,common,report
from ...joint_control.fire_gate import planner

BASE=desk.ROOT.parent/'new40_planner_revision_v2'
OUT=BASE.with_name('new40_planner_revision_v3')
TABLES=hundred.PAPER.parent/OUT.name
NEW_ENV=engine.new_env


def display_cells(value):
    return str(Decimal(str(value)).quantize(Decimal("0.01"),rounding=ROUND_HALF_UP))


def path(s,r):
    return OUT/'revised'/f'{s}_{r}'


def init():
    assert desk.ROOT==OUT
    desk.init();TABLES.mkdir(parents=True,exist_ok=True)
    spec=dict(seeds=list(panel.SEEDS),streams=list(hundred.REPS),horizon=600,latency='natural',gate=common.GATE_SHA,
              validator='accept all',guide=desk.GUIDE,change='Display of public shared UAV map edges and changes since preceding request. No-fire openings reuse version 2 when available.',
              target=30,comparison='Same 40 development fires as the two prior planners; no per-case result selection.')
    protocol=OUT/'protocol.json'
    if protocol.exists():assert read(protocol)==spec
    else:atomic(protocol,spec)
    atomic(TABLES/'protocol.json',spec)


def run(job):
    s,r,mode=job
    d=path(s,r) if mode=='run' else OUT/'diagnostics'/f'{s}_{r}'
    if (d/'checked.json').is_file():return
    d.mkdir(exist_ok=True,parents=True)
    holder=[];history=None;had_fire=False;exposures=[];ground=[]
    def make(*args):
        e=NEW_ENV(*args);holder.append(e);ground.append(e.env.e.personnel_controller.events);return e
    def request(frame,ticket):
        nonlocal history,had_fire
        raw=planner.visible(frame);original_key=planner.key(raw);obs=dict(raw)
        history=front_observation.fire_memory(holder[0],obs,history)
        had_fire|=bool(obs['F'])
        key=planner.key(obs)
        prior=BASE/'desk/answers'/original_key
        exposures.append(dict(t=obs['t'],base_fronts=len(raw['F']),shown_fronts=len(obs['F']),
                             growth=sum(z['known_growth'] for z in obs['front_evidence']),
                             service_sites=sum(len(z['sites']) for z in obs['front_evidence'])))
        if mode=='diagnose':
            assert prior.exists()
            return original_key,read(prior)['plan']
        (desk.DESK/'live'/key).touch(exist_ok=True)
        if prior.is_file():
            prev=read(prior);assert prev['observation']==raw
            if not had_fire:
                # Exact reuse of the previously signed opening command, visibly marked in audit.
                station.once(desk.DESK/'drafts'/key,dict(hash=key,actor=prev['drafter'],raw=prev['draft']))
                station.once(desk.DESK/'answers'/key,dict(prev,hash=key,observation=obs,reused_v2=original_key))
            else:
                station.once(desk.DESK/'drafts'/key,dict(hash=key,actor='v2:'+prev['drafter']+'+'+prev['reviewer'],raw=prev['raw']))
        station.once(desk.DESK/'requests'/key,obs)
        result=desk.DESK/'answers'/key
        while not result.exists():time.sleep(.1)
        return key,read(result)['plan']
    engine.new_env=make;engine.obtain=request
    engine.encode=fixed50.use_fingerprint(lambda key:None)
    z,decisions=engine.run(s,-1,r,engine.accept_all,'front40',d if mode=='run' else None)
    ref=hundred.baseline(s,r,'rl')
    assert z['initial']==read(ref/'result.json')['initial'] and z['gate_sha256']==common.GATE_SHA and z['rejected']==0
    if mode=='diagnose':
        before=BASE/'revised'/f'{s}_{r}'
        assert z==read(before/'result.json') and decisions==read(before/'decisions.json')
    else:
        fresh10.signed_order=lambda k:read(desk.DESK/'answers'/k)
        fresh10.audit_gate_orders(d,z)
        tr=read(d/'steps.json')
        assert [v['t'] for v in tr]==list(range(1,601)) and tr[-1]['burned']==z['burn']
        assert all(abs(mean(v[k] for v in tr)-z[k])<1.e-8 for k in ('coverage','exploration'))
        atomic(d/'ground_events.json',ground[0])
    atomic(d/'exposures.json',exposures)
    atomic(d/'checked.json',dict(gate=common.GATE_SHA,burn=z['burn'],initial=z['initial']))
    print(mode,s,r,z['burn'],flush=True)


def publish():
    rows=[];seeds=[];totals=[];pair=[]
    for s,r in panel.CASES:
        a=[]
        for name,d in [('rl',hundred.baseline(s,r,'rl')),('original',hundred.baseline(s,r)),
                        ('revised_v2',BASE/'revised'/f'{s}_{r}'),('revised_v3',path(s,r))]:
            assert (d/'checked.json').exists()
            v=read(d/'result.json'); tr=read(d/'steps.json');assert len(tr)==600 and tr[-1]['burned']==v['burn']
            assert all(abs(mean(x[k] for x in tr)-v[k])<1.e-8 for k in ('coverage','exploration'))
            a.append(v)
            rows.append(dict(seed=s,repeat=r,method=name,source=str(d.relative_to(hundred.REPO)),
                             **{k:v[k] for k in ('burn','coverage','exploration','requests')},fusion=(v['coverage']+v['exploration'])/2))
        assert len({v['initial'] for v in a})==1
        pair.append(dict(seed=s,repeat=r,rl=a[0]['burn'],original=a[1]['burn'],v2=a[2]['burn'],v3=a[3]['burn'],saved_vs_rl=a[0]['burn']-a[3]['burn']))
    for s in panel.SEEDS:
        v=[z for z in pair if z['seed']==s]
        seeds.append(dict(seed=s,**{k:mean(z[k] for z in v)for k in ('rl','original','v2','v3','saved_vs_rl')}))
    for name in ('rl','original','revised_v2','revised_v3'):
        v=[q for q in rows if q['method']==name]
        totals.append(dict(method=name,episodes=len(v),**{k:mean(z[k] for z in v)for k in ('burn','coverage','exploration','fusion','requests')}))
    signed=[]
    for key in sorted(station.names(desk.DESK/'requests')):
        v=read(desk.DESK/'answers'/key);draft=read(desk.DESK/'drafts'/key)
        assert v['hash']==key==planner.key(v['observation']) and v['drafter']==draft['actor']!=v['reviewer'] and draft['raw']==v['draft']
        assert planner.decode(v['observation'],v['raw'],station.REVIEW_FIELD)==v['plan']
        signed.append(dict(hash=key,t=v['observation']['t'],draft=v['draft'],final=v['raw'],drafter=v['drafter'],reviewer=v['reviewer'],reason=v['reason'],reuse=v.get('reused_v2')))
    assert len(rows)==len({(v['seed'],v['repeat'],v['method']) for v in rows})==480
    for file,records in [('episodes',rows),('method_summary',totals),('paired_streams',pair),('paired_seeds',seeds),('signed_orders',signed)]:
        report.write_csv(TABLES/(file+'.csv'),records)
    streams=[]
    for rep in hundred.REPS:
        pack=[v for v in pair if v['repeat']==rep]
        streams.append(dict(repeat=rep,seeds=len(pack),**{k:mean(v[k] for v in pack) for k in ('rl','original','v2','v3','saved_vs_rl')}))
    report.write_csv(TABLES/'by_stream.csv',streams)
    gains=[v['saved_vs_rl'] for v in seeds]
    result=dict(mean_saved=mean(gains),target=30,target_met=mean(gains)>=30,wins=sum(v>0 for v in gains),ties=gains.count(0),losses=sum(v<0 for v in gains),signed=len(signed),reused=sum(bool(v['reuse']) for v in signed))
    atomic(TABLES/'result.json',result)
    lines=['# 新增 40 个种子的火线指令复核','',
           '每个火场使用三条自然通信流，每局 600 步。三个 PPO 版本的门控检查点、执行器和全采纳策略相同。第三版向规划者展示本机群公共火图的可作业格及上次请求以来的观测变化。','',
           '| 方法 | 平均过火格数 | 平均覆盖率 | 平均探索率 | 融合指标 |','|---|---:|---:|---:|---:|']
    for name,z in zip(['纯 RL','最初纯 PPO','首轮复核纯 PPO','火线复核纯 PPO'],totals):
        lines.append(f"| {name} | {display_cells(z['burn'])} | {z['coverage']:.2%} | {z['exploration']:.2%} | {z['fusion']:.2%} |")
    lines+=['',f"火线复核版平均比 RL 少烧 {result['mean_saved']:.2f} 格，按火场 {result['wins']} 胜、{result['ties']} 平、{result['losses']} 负。目标为平均少烧 30 格。",
            '这 40 个种子用于指令复核和版本开发。各版本均完整计算同一批 120 局。','',
            '[逐局对照](paired_streams.csv) · [逐种子对照](paired_seeds.csv) · [指令签发](signed_orders.csv) · [第一次逐条审阅旧指令](../new40_planner_revision_v2/original_order_reviews.csv)']
    lines+=['','| 通信流 | RL | 原 PPO | 首轮复核 PPO | 火线复核 PPO | 火线复核较 RL 少烧 |','|---|---:|---:|---:|---:|---:|']
    for st in streams:
        lines.append(f"| {st['repeat']+1} | "+' | '.join(display_cells(st[k]) for k in ('rl','original','v2','v3','saved_vs_rl'))+' |')
    (TABLES/'README.md').write_text('\n'.join(lines)+'\n')
    (desk.DESK/'COMPLETE').touch()
    print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['init','run','diagnose','publish']);p.add_argument('--workers',type=int,default=12)
    a=p.parse_args()
    if a.stage=='init':init()
    elif a.stage=='publish':publish()
    else:
        jobs=[(s,r,a.stage) for s,r in panel.CASES if a.stage=='run' or (BASE/'revised'/f'{s}_{r}/checked.json').exists()]
        with ProcessPoolExecutor(a.workers) as pool:list(pool.map(run,jobs))
