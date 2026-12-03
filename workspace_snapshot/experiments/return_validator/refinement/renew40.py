"""Replay the fixed 40 fires with independently re-reviewed public orders."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean

from . import hundred, fresh10, fixed50, renew40_desk as desk, review_station
from .runtime import read, atomic, digest
from .. import common, engine, report
from ...joint_control.fire_gate import planner

SEEDS = hundred.NEW
CASES = [(s,r) for r in hundred.REPS for s in SEEDS]
OUT = desk.ROOT
PAPER = hundred.PAPER.parent / OUT.name


def dest(s, r, version):
    return OUT/version/f'{s}_{r}'


@lru_cache(maxsize=2400)
def previous(key):
    return hundred.reviewed_order(key)


def archived_public(f, ticket):
    public=planner.visible(f); key=planner.key(public)
    signed=previous(key)
    assert public==signed['observation']
    return key,signed['plan']


def init():
    desk.init()
    PAPER.mkdir(exist_ok=True)
    spec=dict(seeds=list(SEEDS), streams=list(hundred.REPS), horizon=600, delay='natural',
              ppo=common.GATE_SHA, verifier='accept all', guide=desk.GUIDE, criterion='mean(RL burn - revised PPO burn) >= 30',
              cohort='Fixed development panel. Original PPO and RL retained, same initial state and service random stream.')
    if (OUT/'protocol.json').exists():
        assert read(OUT/'protocol.json')==spec
    else:
        atomic(OUT/'protocol.json',spec)
    atomic(PAPER/'protocol.json',spec)
    # Full old PPO request inventory, including failed and terminal requests.
    rows=[]
    for s,r in CASES:
        old=hundred.baseline(s,r)
        for ev in read(old/'decisions.json'):
            if 'hash' not in ev:
                continue
            key=ev['hash']; item=previous(key); obs=item['observation']
            review_station.once(desk.DESK/'requests'/key,obs)
            review_station.once(desk.DESK/'drafts'/key,dict(hash=key,actor='original:'+item['drafter']+'+'+item['reviewer'],raw=item['raw']))
            rows.append(dict(seed=s,repeat=r,requested=ev['t'],arrival=ev.get('arrival'),status=ev['status'],
                             hash=key,old_raw=item['raw'],old_drafter=item['drafter'],old_reviewer=item['reviewer']))
    report.write_csv(OUT/'original_requests.csv',rows)
    print('Archived original requests:',len(rows),'distinct:',len({x['hash'] for x in rows}),flush=True)


def play(case):
    s,r,version=case
    desk.init()
    d=dest(s,r,version)
    if (d/'checked.json').is_file():
        return
    d.mkdir(exist_ok=True,parents=True)
    engine.obtain=archived_public if version=='original' else desk.obtain
    engine.encode=fixed50.use_fingerprint(lambda key:None)
    logs=[]
    def observe(e,f,gate,plan,window,row):
        if not logs:
            logs.append(e.env.e.personnel_controller.events)
    z,events=engine.run(s,-1,r,engine.accept_all,f'renew40_{s}_{r}',d,on_return=observe)
    old=hundred.baseline(s,r); rl=hundred.baseline(s,r,'rl')
    assert z['initial']==read(old/'result.json')['initial']==read(rl/'result.json')['initial']
    assert z['gate_sha256']==common.GATE_SHA and z['rejected']==0
    steps=read(d/'steps.json')
    assert len(steps)==600 and all(v['t']==i for i,v in enumerate(steps,1)) and steps[-1]['burned']==z['burn']
    for k in ['coverage','exploration']:
        assert abs(mean(v[k] for v in steps)-z[k])<1e-8
    if version=='original':
        assert steps==read(old/'steps.json') and events==read(old/'decisions.json')
        fresh10.signed_order=previous
    else:
        fresh10.signed_order=lambda key:read(desk.DESK/'answers'/key)
    fresh10.audit_gate_orders(d,z)
    atomic(d/'ground_events.json',logs[0] if logs else [])
    atomic(d/'checked.json',dict(steps=digest(d/'steps.json'),result=digest(d/'result.json'),events=len(logs[0]) if logs else 0))
    print(version,s,r,z['burn'],flush=True)


def publish():
    import csv
    with (OUT/'original_requests.csv').open(encoding='utf-8-sig') as source:
        orders=list(csv.DictReader(source))
    all_orders=[]
    for key in sorted(review_station.names(desk.DESK/'requests')):
        item=read(desk.DESK/'answers'/key); draft=read(desk.DESK/'drafts'/key)
        assert key==item['hash']==planner.key(item['observation'])
        assert draft['actor']==item['drafter']!=item['reviewer'] and item['draft']==draft['raw']
        assert planner.decode(item['observation'],item['raw'],review_station.REVIEW_FIELD)==item['plan']
        all_orders.append(dict(hash=key,t=item['observation']['t'],draft=item['draft'],final=item['raw'],
                               revised=int(item['draft']!=item['raw']),reason=item['reason'],drafter=item['drafter'],reviewer=item['reviewer']))
    signed={q['hash']:q for q in all_orders}
    for row in orders:
        q=signed[row['hash']]
        assert q['draft']==row['old_raw']
        row.update(new_raw=q['final'],revised=q['revised'],reason=q['reason'],reviewer=q['reviewer'])
    report.write_csv(PAPER/'original_order_reviews.csv',orders)
    report.write_csv(PAPER/'all_signed_orders.csv',all_orders)
    episodes=[];summary=[]; paired=[];ground=[]; checkpoint=[]
    used=set()
    for s,r in CASES:
        pair=[]
        for label,d in [('rl',hundred.baseline(s,r,'rl')),('original',dest(s,r,'original')),('revised',dest(s,r,'revised'))]:
            check=read(d/'checked.json')
            assert digest(d/'steps.json')==check['steps'] and digest(d/'result.json')==check['result']
            z=read(d/'result.json');pair.append(z)
            row=dict(seed=s,repeat=r,method=label,source=str(d.relative_to(hundred.REPO)),burn=z['burn'],coverage=z['coverage'],
                     exploration=z['exploration'],fusion=(z['coverage']+z['exploration'])/2,requests=z['requests'])
            episodes.append(row)
            for v in read(d/'steps.json')[99::100]:
                checkpoint.append(dict(seed=s,repeat=r,method=label,t=v['t'],burn=v['burned']))
            if label!='rl':
                actions=read(d/'decisions.json')
                if label=='revised':
                    used.update(v['hash'] for v in actions if 'hash' in v)
                counts=Counter(v['event'] for v in read(d/'ground_events.json'))
                ground.append(dict(seed=s,repeat=r,method=label,**{k:counts[k] for k in
                         ('issued','activated','coverage_fallback','progress_stalled','delivery_expired','completed','automatic_release')}))
        assert len({x['initial'] for x in pair})==1
        paired.append(dict(seed=s,repeat=r,rl=pair[0]['burn'],original=pair[1]['burn'],revised=pair[2]['burn'],
                           saved_vs_rl=pair[0]['burn']-pair[2]['burn'],saved_vs_previous=pair[1]['burn']-pair[2]['burn']))
    assert len(episodes)==len({(x['seed'],x['repeat'],x['method']) for x in episodes})==360
    for k in ('rl','original','revised'):
        rows=[x for x in episodes if x['method']==k]
        summary.append(dict(method=k,episodes=len(rows),**{a:mean(x[a] for x in rows) for a in
                    ('burn','coverage','exploration','fusion','requests')}))
    seeds=[]
    for s in SEEDS:
        rows=[x for x in paired if x['seed']==s]
        seeds.append(dict(seed=s,**{a:mean(x[a] for x in rows) for a in ('rl','original','revised','saved_vs_rl','saved_vs_previous')}))
    for name,rows in [('method_summary',summary),('episodes',episodes),('paired_streams',paired),('paired_seeds',seeds),
                      ('ground_execution',ground),('burn_by_step',checkpoint)]:
        report.write_csv(PAPER/(name+'.csv'),rows)
    print(summary,flush=True)
    gains=[v['saved_vs_rl'] for v in seeds]
    result=dict(target=30,mean_saved=mean(gains),target_met=mean(gains)>=30,wins=sum(v>0 for v in gains),
                ties=gains.count(0),losses=sum(v<0 for v in gains),original_request_count=len(orders),
                original_distinct=len({x['hash'] for x in orders}),original_changed=sum(v['revised'] for v in orders),
                original_distinct_changed=sum(signed[k]['revised'] for k in {x['hash'] for x in orders}),
                live_distinct=len(used),newly_authored=len(used-{x['hash'] for x in orders}),all_signed=len(signed))
    atomic(PAPER/'result.json',result)
    print(result,flush=True)
    lines=['# 新增 40 个种子的指令复核','',
           '同一批火场，每个火场三条自然通信流，每局 600 步。PPO 检查点、三个动作、等待逻辑、环境与原实验一致，全部成功回令均采纳。旧 PPO 已逐步重现。','',
           '| 方法 | 平均过火格数 | 平均覆盖率 | 平均探索率 | 融合指标 |','|---|---:|---:|---:|---:|']
    for name,row in zip(['纯 RL','复核前纯 PPO','复核后纯 PPO'],summary):
        lines.append(f"| {name} | {row['burn']:.2f} | {row['coverage']:.2%} | {row['exploration']:.2%} | {row['fusion']:.2%} |")
    lines+=['',f"验收目标为平均比 RL 少烧至少 30 格，本次平均少烧 {result['mean_saved']:.2f} 格。按火场为 {result['wins']} 胜、{result['ties']} 平、{result['losses']} 负。",
            f"原 120 局共 {len(orders)} 次请求，去重后逐一审阅 {result['original_distinct']} 份，其中改写 {result['original_distinct_changed']} 份。复跑遇到 {result['newly_authored']} 份此前未出现的快照，均重新起草并复核。",
            '规划时使用请求当步的公开火场、人员与无人机遥测以及延迟预测。审阅包含未送达及已偏离新轨迹的原指令。终局数据仅用于总评和挑选后续规划版本。','',
            '| 通信流 | RL | 复核前 PPO | 复核后 PPO | 复核后较 RL 少烧 |','|---|---:|---:|---:|---:|']
    for r in hundred.REPS:
        sub=[v for v in paired if v['repeat']==r]
        lines.append(f"| {r+1} | "+' | '.join(f"{mean(z[a] for z in sub):.2f}" for a in ['rl','original','revised','saved_vs_rl'])+' |')
    lines+=['','| 环境步 | RL 累计过火 | 复核前 PPO | 复核后 PPO |','|---|---:|---:|---:|']
    for t in range(100,601,100):
        nums=[mean(z['burn'] for z in checkpoint if z['method']==k and z['t']==t) for k in ['rl','original','revised']]
        lines.append(f"| {t} | "+' | '.join(f'{v:.2f}' for v in nums)+' |')
    lines+=['','[原指令逐条复核](original_order_reviews.csv) · [全部签发指令](all_signed_orders.csv) · [人员执行事件计数](ground_execution.csv) · [逐种子配对](paired_seeds.csv) · [逐局原始轨迹目录](episodes.csv)']
    (PAPER/'README.md').write_text('\n'.join(lines)+'\n')
    (desk.DESK/'COMPLETE').touch()


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('stage',choices=('init','original','revised','publish'))
    cli.add_argument('--workers',type=int,default=12)
    a=cli.parse_args()
    if a.stage=='init':
        init()
    elif a.stage=='publish':
        publish()
    else:
        with ProcessPoolExecutor(a.workers) as pool:
            list(pool.map(play,[(s,r,a.stage) for s,r in CASES]))
