"""Frozen natural-delay 50+10+40 panel. No episode or seed is dropped."""
import argparse
import fcntl
import random
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from statistics import mean

from . import fixed50, fresh10, reviewed10, review_station as desk
from .runtime import ROOT, read, digest, atomic
from .. import common, engine, report
from ...joint_control.fire_gate import planner

OUT = ROOT / 'hundred_natural'
PAPER = fresh10.TABLES.parent / 'hundred_natural'
REPO = ROOT.parents[1]
OLD = tuple(common.SEEDS)
TEN = tuple(fresh10.SEEDS)
NEW = tuple(random.Random(2026120240).sample(range(22000000, 23000000), 40))
ALL = OLD + TEN + NEW
ARMS = ('rl', 'always', 'ranked1', 'verified_in_sample')
REPS = (0, 1, 2)
HISTORICAL_ORDER = fresh10.signed_order


def cohort(seed):
    if seed in OLD:
        return 'historical50'
    return 'reviewed10' if seed in TEN else 'new40'


def baseline(seed, repeat, arm='ranked1'):
    if seed in OLD:
        return common.baseline(seed, -1, repeat, arm)
    root = desk.ROOT if seed in TEN else OUT
    return root/f'stream_{repeat}/runs/{seed}_-1_{repeat}_{arm}'


def review_order(frame,ticket):
    obs = planner.visible(frame)
    key = planner.key(obs)
    previous = desk.ROOT/'desk/answers'/key
    if previous.exists():
        item = read(previous)
        assert item['observation'] == obs and item['drafter'] != item['reviewer']
        return key, item['plan']
    return desk.obtain(frame,ticket)


def old_order(frame,ticket):
    obs = planner.visible(frame)
    key = planner.key(obs)
    return key, HISTORICAL_ORDER(key)['plan']


def configure(seed):
    desk.DESK = OUT/'desk'
    fresh10.OUT = OUT
    fresh10.runtime.obtain = old_order if seed in OLD else review_order
    engine.obtain = fresh10.runtime.obtain


def register():
    assert len(set(ALL)) == len(ALL) == 100 and len(NEW) == 40
    assert digest(fixed50.V7) == read(fixed50.OUT/'protocol.json')['proposal_model']
    configure(NEW[0])
    desk.init()
    spec = dict(old50=list(OLD), reviewed10=list(TEN), new40=list(NEW),
                selection='random.Random(2026120240).sample(range(22000000,23000000),40)',
                repeats=list(REPS), latency='natural', steps=600, gate=common.GATE_SHA,
                proposal=digest(fixed50.V7), planner_guide=desk.GUIDE,
                grouping='Per wildfire all arms share a planner version, initial state and service streams. Original 50 use the historical direct desk; remaining 50 use reviewed planning.',
                fit='One measured single-veto branch per available episode, tested on all 300 in-sample paired streams. No replacements.')
    path = OUT/'protocol.json'
    if path.exists():
        assert read(path) == spec
    else:
        atomic(path,spec)
    PAPER.mkdir(exist_ok=True)
    if not (PAPER/'protocol.json').exists():
        atomic(PAPER/'protocol.json',spec)


def run_baseline(job):
    seed, repeat, arm = job
    configure(seed)
    fresh10.run((seed,repeat,arm))


def episode(s,r):
    folder = OUT/f'episodes/{s}_{r}'
    folder.mkdir(exist_ok=True,parents=True)
    return folder


def evidence(s,r):
    if s in OLD:
        return fixed50.OUT/f'episodes/{s}_{r}'
    return episode(s,r)


def branch(job):
    s,r = job
    if s in OLD:
        d = evidence(s,r)
        assert read(d/'trial.json')['burn'] == read(baseline(s,r)/'result.json')['burn']
        assert digest(d/'control/steps.json') == digest(baseline(s,r)/'steps.json')
        return
    # A stream can finish before the main baseline batch and be prepared early.
    # The final all-stream pass can safely resume the same on-disk trial.
    with (evidence(s,r)/'branch.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        fixed50.search(job,evidence=evidence,reference_dir=baseline,setup=partial(configure,s))


def verify(job):
    fixed50.validate(job,evidence=evidence,results=episode,reference_dir=baseline,
                     model_dir=OUT,setup=partial(configure,job[0]))


@lru_cache(maxsize=8192)
def reviewed_order(key):
    for station in (desk.ROOT/'desk',OUT/'desk'):
        path = station/'answers'/key
        if path.exists():
            item = read(path)
            draft = read(station/'drafts'/key)
            assert read(station/'requests'/key) == item['observation']
            assert key == planner.key(item['observation']) == item['hash'] == draft['hash']
            assert item['reviewer'] != item['drafter'] == draft['actor']
            assert item['draft'] == draft['raw'] and item['reason'].strip()
            assert item['plan'] == planner.decode(item['observation'],item['raw'],desk.REVIEW_FIELD)
            return item
    raise FileNotFoundError(key)


def audit(s,r,arm,checkpoint,keys):
    is_verified = arm == ARMS[-1]
    d = episode(s,r)/'verified' if is_verified else baseline(s,r,arm)
    z = read(d/'result.json')
    lookup = HISTORICAL_ORDER if s in OLD else reviewed_order
    if arm in ('rl','always') or (s in OLD and arm=='ranked1'):
        report.audit(d,s,-1,r,arm,{},order_lookup=lookup)
    else:
        assert (z['seed'],z['band'],z['repeat'],z['gate_sha256']) == (s,-1,r,common.GATE_SHA)
        fresh10.signed_order = lookup
        fresh10.audit_gate_orders(d,z)
    if is_verified:
        check = read(episode(s,r)/'validation.json')
        assert check['checkpoint'] == checkpoint and check['verified'] == z['burn']
        rejected = False
        for event in read(d/'decisions.json'):
            if 'accept' in event:
                veto = not rejected and event['receipt_fingerprint'] in keys
                assert event['accept'] == int(not veto)
                rejected |= veto
        assert int(rejected) == z['rejected'] == check['vetoes']
        if not rejected:
            assert digest(d/'steps.json') == digest(baseline(s,r)/'steps.json')
    steps = read(d/'steps.json')
    assert all(step['t']==i for i,step in enumerate(steps,1)) and len(steps)==600
    assert steps[-1]['burned']==z['burn']
    for k in ('coverage','exploration'):
        assert abs(mean(v[k] for v in steps)-z[k]) < 1e-8
    return dict(cohort=cohort(s),seed=s,repeat=r,arm=arm,initial=z['initial'],
                burn=z['burn'],coverage=z['coverage'],exploration=z['exploration'],
                fusion=(z['coverage']+z['exploration'])/2,requests=z['requests'],
                adopted=z['adopted'],rejected=z.get('rejected',0),source=str(d.relative_to(REPO)))


def aggregate(rows):
    return [dict(arm=a,seeds=len({x['seed'] for x in rows}),episodes=len(rows)//4,
                 **{k:mean(x[k] for x in rows if x['arm']==a) for k in report.KEYS}) for a in ARMS]


def save_new_baselines():
    rows = []
    for r in REPS:
        if not all((baseline(s,r,a)/'checked.json').exists() for s in NEW for a in ARMS[:3]):
            continue
        for a in ARMS[:3]:
            values = [read(baseline(s,r,a)/'result.json') for s in NEW]
            coverage = mean(v['coverage'] for v in values)
            exploration = mean(v['exploration'] for v in values)
            rows.append(dict(cohort='new40',repeat=r,arm=a,seeds=len(NEW),
                             burn=mean(v['burn'] for v in values),coverage=coverage,
                             exploration=exploration,fusion=(coverage+exploration)/2,
                             requests=mean(v['requests'] for v in values)))
    if rows:
        report.write_csv(PAPER/'new40_baselines_by_stream.csv',rows)


def publish():
    PAPER.mkdir(exist_ok=True)
    save_new_baselines()
    ck = digest(OUT/'tuned_receipts.json')
    model = read(OUT/'tuned_receipts.json')
    keys = set(model['keys'])
    rows, paired, trials = [], [], []
    for s in ALL:
        seed_rows = []
        for r in REPS:
            pack = [audit(s,r,a,ck,keys) for a in ARMS]
            assert len({x['initial'] for x in pack}) == 1
            seed_rows.extend(pack)
            trial = read(evidence(s,r)/'trial.json')
            candidate = trial['candidate'] or {}
            trials.append(dict(seed=s,repeat=r,cohort=cohort(s),candidate=candidate.get('key'),
                               arrival=candidate.get('arrival'),original_burn=trial['burn'],
                               rejection_burn=trial.get('rejected_burn'),saved=trial.get('saved'),
                               active=int(candidate.get('key') in keys)))
        rows.extend(seed_rows)
        burns = {a:mean(x['burn'] for x in seed_rows if x['arm']==a) for a in ARMS}
        paired.append(dict(cohort=cohort(s),seed=s,**burns,
                           ppo_saved_vs_rl=burns['rl']-burns['ranked1'],
                           ppo_saved_vs_always=burns['always']-burns['ranked1'],
                           verifier_saved_vs_ppo=burns['ranked1']-burns[ARMS[-1]]))
    assert len(rows)==len({(r['seed'],r['repeat'],r['arm']) for r in rows})==1200
    total = aggregate(rows)
    groups = [dict(cohort=c,**row) for c in ('historical50','reviewed10','new40')
              for row in aggregate([v for v in rows if v['cohort']==c])]
    report.write_csv(PAPER/'four_methods.csv', total)
    report.write_csv(PAPER/'cohorts.csv', groups)
    report.write_csv(PAPER/'episodes.csv', rows)
    report.write_csv(PAPER/'paired_seeds.csv', paired)
    report.write_csv(PAPER/'veto_trials.csv', trials)
    atomic(PAPER/'tuned_receipts.json',model)
    atomic(PAPER/'protocol.json',read(OUT/'protocol.json'))
    review_rows = []
    for key in sorted(desk.names(OUT/'desk/answers')):
        rec = reviewed_order(key)
        review_rows.append(dict(request_hash=key,t=rec['observation']['t'],drafter=rec['drafter'],
                                reviewer=rec['reviewer'],changed=int(rec['draft']!=rec['raw']),
                                draft=rec['draft'],final=rec['raw'],reason=rec['reason']))
    assert {z['request_hash'] for z in review_rows} == desk.names(OUT/'desk/requests') == desk.names(OUT/'desk/drafts')
    report.write_csv(PAPER/'reviewed_orders.csv',review_rows)
    per_run = [read(episode(s,r)/'validation.json') for s in ALL for r in REPS]
    gain = [z['saved'] for z in per_run]
    wins = [v for v in gain if v>0]
    stats = dict(stream_wins=len(wins),stream_ties=gain.count(0),stream_losses=sum(v<0 for v in gain),
                 strict_win_mean=mean(wins) if wins else None,max_saving=max(gain),
                 vetoes=sum(z['vetoes'] for z in per_run),unique_reviewed_orders=len(review_rows),
                 revised_drafts=sum(z['changed'] for z in review_rows),signature=ck)
    atomic(PAPER/'verification.json',stats)
    labels = ('纯 RL','持续调用大模型（等待时沿用旧规划）','冻结 PPO 门控','PPO 门控＋样本内查表验证器')
    lines = ['# 100 个火场种子的四组配对实验','',
             '每个种子使用 3 条配对通信流，每局 600 步，自然时延。下表先在每个火场内求均值，再对 100 个火场等权平均。','',
             '| 方法 | 平均过火格数 ↓ | 平均覆盖率 | 平均探索率 | 融合指标 |',
             '|---|---:|---:|---:|---:|']
    for name,row in zip(labels,total):
        lines.append(f"| {name} | {row['burn']:.2f} | {row['coverage']:.2%} | {row['exploration']:.2%} | {row['fusion']:.2%} |")
    lines += ['','最早的 50 个种子使用历史直接下令版本。后续 10 个及新增 40 个使用独立起草和复核流程。每个火场内的大模型组使用同一规划版本。各批次的结果见 cohorts.csv。',
              '查表依据本批次的 300 条配对通信流拟合，每局最多否决一条回令，随后冻结表并从初始状态复跑全部 300 局。此项结果度量固定数据集上的拟合收益。',
              '融合指标为覆盖率和探索率的等权均值。逐局数据保留原始目录。veto_trials.csv 包含正收益、无收益和负收益的所有分叉记录。']
    for n,name in [('ppo_saved_vs_rl','PPO 相比纯 RL'),('ppo_saved_vs_always','PPO 相比持续调用'),('verifier_saved_vs_ppo','查表验证器相比纯 PPO')]:
        savings=[r[n] for r in paired]
        lines.append(f'{name}按种子为 {sum(v>0 for v in savings)} 胜、{sum(v==0 for v in savings)} 平、{sum(v<0 for v in savings)} 负，平均少烧 {mean(savings):.2f} 格。')
    if wins:
        lines += ['',f"查表验证器在 300 条配对通信流上有 {len(wins)} 胜、{gain.count(0)} 平、{stats['stream_losses']} 负。严格改善的局平均少烧 {mean(wins):.2f} 格，单局最多少烧 {max(wins)} 格。"]
    (PAPER/'README.md').write_text('\n'.join(lines)+'\n')
    (OUT/'desk/COMPLETE').touch()
    print('\n'.join(lines),flush=True)


def parallel(fn,jobs,n):
    with ProcessPoolExecutor(n) as pool:
        for _ in pool.map(fn,jobs):
            pass


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage',choices=['baseline','branch','branch-reviewed10','branch-stream','branch-ready','fit','verify','report'])
    p.add_argument('--workers',type=int,default=16)
    p.add_argument('--stream',type=int,choices=REPS)
    args = p.parse_args()
    register()
    if args.stage == 'baseline':
        parallel(run_baseline,[(s,r,a) for r in REPS for s in NEW for a in ARMS[:3]],args.workers)
    elif args.stage == 'branch':
        parallel(branch,[(s,r) for r in REPS for s in ALL],args.workers)
    elif args.stage == 'branch-reviewed10':
        parallel(branch,[(s,r) for r in REPS for s in TEN],args.workers)
    elif args.stage == 'branch-stream':
        if args.stream is None:
            p.error('branch-stream requires --stream')
        assert all((baseline(s,args.stream)/'checked.json').exists() for s in NEW)
        parallel(branch,[(s,args.stream) for s in NEW],args.workers)
    elif args.stage == 'branch-ready':
        parallel(branch,[(s,r) for r in REPS for s in NEW
                         if (baseline(s,r)/'checked.json').is_file()
                         and not (evidence(s,r)/'trial.json').is_file()],args.workers)
    elif args.stage == 'fit':
        fixed50.fit(seeds=ALL,evidence=evidence,model_dir=OUT)
    elif args.stage == 'verify':
        parallel(verify,[(s,r) for s in ALL for r in REPS],args.workers)
    else:
        publish()
