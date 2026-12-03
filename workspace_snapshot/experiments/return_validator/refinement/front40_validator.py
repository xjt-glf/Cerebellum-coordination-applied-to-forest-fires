"""Fit and independently replay a one-veto receipt lookup on the front-reviewed development panel."""
import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

from . import front40, fixed50, first_arrival, stale_return, front_observation, fresh10
from . import review_station as station
from .runtime import atomic, read, digest
from .. import engine, common, report
from ...joint_control.fire_gate import planner

OUT = front40.OUT.with_name('front40_validator_v1')
TABLES = front40.TABLES.with_name(OUT.name)
DESK = OUT / 'desk'
ARCHIVE = front40.OUT / 'desk/answers'
CASES = front40.panel.CASES
ARMS = ('rl', 'always', 'ranked1', 'verified_in_sample')


def folder(s, r):
    d = OUT / 'episodes' / f'{s}_{r}'
    d.mkdir(parents=True, exist_ok=True)
    return d


def signed(key):
    path = ARCHIVE / key
    return read(path if path.is_file() else DESK / 'answers' / key)


def configure(allow_new=False):
    history = None
    holder = []
    def make(*args):
        env = front40.NEW_ENV(*args)
        holder.append(env)
        return env
    def obtain(frame, ticket):
        nonlocal history
        obs = dict(planner.visible(frame))
        history = front_observation.fire_memory(holder[0], obs, history)
        key = planner.key(obs)
        if not (ARCHIVE / key).is_file() and not (DESK / 'answers' / key).is_file():
            if not allow_new:
                raise RuntimeError(f'Frozen replay requested an unsigned observation {key}')
            station.once(DESK / 'requests' / key, obs)
            (DESK / 'live' / key).touch()
            while not (DESK / 'answers' / key).is_file():
                time.sleep(.15)
        answer = signed(key)
        assert answer['hash'] == key and answer['observation'] == obs
        assert answer['drafter'] != answer['reviewer']
        assert planner.decode(obs, answer['raw'], station.REVIEW_FIELD) == answer['plan']
        return key, answer['plan']
    engine.new_env = make
    engine.obtain = obtain
    fresh10.signed_order = signed


def probe(case):
    s, r = case
    d = folder(s, r)
    if (d / 'trial.json').exists():
        return
    ref = front40.path(s, r)
    configure()
    keys = []
    engine.encode = fixed50.use_fingerprint(keys.append)
    v7 = first_arrival.Policy(fixed50.V7)
    contexts = []
    def receipt(env, request, action, cmd, duration, event):
        v7.inc.used = False
        adopt, info = v7(event['x'])
        score = info.get('proposal_score')
        mismatch = stale_return.public_mismatch(event['x'])
        rank = 25 * mismatch + 12 * (not adopt) + max(-40, min(40, score if score is not None else -40))
        contexts.append(dict(key=keys[-1], hash=event['hash'], arrival=event['arrival'],
                             delay=event['elapsed'], rank=rank))
    control, decisions = engine.run(s, -1, r, engine.accept_all, 'front40_control', d / 'control', receipt)
    assert control == read(ref / 'result.json') and decisions == read(ref / 'decisions.json')
    assert read(d / 'control/steps.json') == read(ref / 'steps.json')
    assert read(d / 'control/execution.json') == read(ref / 'execution.json')
    atomic(d / 'contexts.json', contexts)
    eligible = [c for c in contexts if c['arrival'] < 600]
    trial = dict(seed=s, repeat=r, burn=control['burn'], candidate=None)
    if eligible:
        window = [c for c in eligible if 475 <= c['arrival'] <= 580]
        chosen = max(window, key=lambda c: (c['rank'], -c['arrival'])) if window else min(eligible, key=lambda c: abs(c['arrival']-550))
        trial = measure(s,r,chosen,d / 'branch',control,decisions)
    atomic(d / 'trial.json', trial)
    print('probe', s, r, trial.get('saved'), flush=True)


def measure(s,r,chosen,destination,control,decisions):
    ref = front40.path(s,r)
    configure(allow_new=True)
    keylog = []
    engine.encode = fixed50.use_fingerprint(keylog.append)
    def decide(x):
        return keylog[-1] != chosen['key'], dict(receipt_fingerprint=keylog[-1])
    branch, events = engine.run(s, -1, r, decide, 'front40_probe', destination)
    veto, = [v for v in events if v.get('accept') == 0]
    assert veto['arrival'] == chosen['arrival'] and veto['elapsed'] == chosen['delay']
    assert veto['hash'] == chosen['hash'] and branch['initial'] == control['initial']
    t = chosen['arrival']
    assert read(destination / 'steps.json')[:t] == read(ref / 'steps.json')[:t]
    for actual, original in zip(events, decisions):
        assert {k:v for k,v in actual.items() if k not in ('receipt_fingerprint','accept')} == {k:v for k,v in original.items() if k != 'accept'}
        if actual.get('accept') == 0:
            break
    fresh10.audit_gate_orders(destination, branch)
    return dict(seed=s, repeat=r, burn=control['burn'], candidate=chosen, rejected_burn=branch['burn'], saved=control['burn']-branch['burn'])


EARLY_CASES = [(s,i%3) for i,s in enumerate(sorted(front40.panel.SEEDS))]


def earlier(case):
    s,r = case
    d = folder(s,r)
    if (d/'earlier_trial.json').exists():
        return
    candidates = [c for c in read(d/'contexts.json') if c['arrival'] < 475]
    pool = [c for c in candidates if 100 <= c['arrival'] <= 350] or candidates
    base = front40.path(s,r)
    control = read(base/'result.json')
    trial = dict(seed=s,repeat=r,burn=control['burn'],candidate=None)
    if pool:
        chosen = max(pool,key=lambda c:(c['rank'],-c['arrival']))
        trial = measure(s,r,chosen,d/'early_branch',control,read(base/'decisions.json'))
    atomic(d/'earlier_trial.json',trial)
    print('early',s,r,trial.get('saved'),flush=True)


def selected(s,r):
    return folder(s,r)/'selected'


def select_and_fit():
    for s,r in CASES:
        d = folder(s,r)
        trials = [('branch',read(d/'trial.json'))]
        if (s,r) in EARLY_CASES:
            trials.append(('early_branch',read(d/'earlier_trial.json')))
        path, trial = max(trials,key=lambda item:item[1].get('saved',float('-inf')))
        work = selected(s,r)
        work.mkdir(exist_ok=True)
        atomic(work/'contexts.json',read(d/'contexts.json'))
        atomic(work/'trial.json',dict(trial,branch=path))
    fixed50.fit(seeds=front40.panel.SEEDS,evidence=selected,model_dir=OUT)


def replay(case):
    s, r = case
    d = folder(s, r)
    fixed50.validate(case, evidence=selected, results=folder, reference_dir=front40.path, model_dir=OUT, setup=configure)
    z = read(d / 'verified/result.json')
    v = read(d / 'validation.json')
    fresh10.signed_order = signed
    fresh10.audit_gate_orders(d / 'verified', z)
    expected = d / (read(selected(s,r)/'trial.json')['branch'] if v['vetoes'] else 'control')
    assert z == read(expected / 'result.json')
    assert read(d / 'verified/steps.json') == read(expected / 'steps.json')
    assert read(d / 'verified/execution.json') == read(expected / 'execution.json')
    print('replay', s, r, v['saved'], flush=True)


def init():
    station.DESK = DESK
    station.init()
    (DESK/'live').mkdir(exist_ok=True)
    spec = dict(seeds=list(front40.panel.SEEDS), streams=[0,1,2], horizon=600, delay='natural',
                gate=common.GATE_SHA, baseline='new40_planner_revision_v3', ranker=digest(fixed50.V7),
                candidate='One per stream. Highest public mismatch/V7 score for arrivals 475..580, breaking ties by earliest arrival. If none, closest successful arrival to 550.',
                model='Exact fingerprint of public request, public receipt, available RL order and returned plan. Only measured terminal improvements on every occurrence qualify. At most one veto, otherwise adopt.',
                scope='Fitted and replayed on the same fixed 40 fires and three streams; in-sample only.')
    if (OUT/'protocol.json').exists():
        assert read(OUT/'protocol.json') == spec
    else:
        atomic(OUT/'protocol.json',spec)

    supplement = dict(cases=EARLY_CASES, window=[100,350],
        selection='One additional stream per seed, assigned by sorted seed index modulo three. Highest public risk in window, else any before 475. Fit the better tested veto if beneficial; retain all evaluated trials.',
        reason='In the full 120 control trajectories only 46 fires grew after step 475; the first 15 completed late branches were ties.')
    atomic(OUT/'early_supplement.json',supplement)


def publish():
    TABLES.mkdir(parents=True, exist_ok=True)
    with (front40.hundred.PAPER/'episodes.csv').open(encoding='utf-8-sig') as f:
        original = list(csv.DictReader(f))
    metrics = ('burn','coverage','exploration','fusion','requests','adopted','rejected')
    fields = ('burn','coverage','exploration','requests','adopted','rejected')
    dev_seeds = set(front40.panel.SEEDS)
    rows = []
    trained = read(OUT/'tuned_receipts.json')
    model_hash = digest(OUT/'tuned_receipts.json')
    for old in original:
        row = dict(old)
        s, r = int(row['seed']), int(row['repeat'])
        arm = row['arm']
        row.update(seed=s, repeat=r, planner='archived cohort planner' if arm!='rl' else 'local RL',
                   verifier='archived in-sample lookup' if arm=='verified_in_sample' else '')
        for k in metrics:
            row[k] = float(row[k]) if k in ('coverage','exploration','fusion') else int(row[k])
        if s in dev_seeds and arm in ARMS[2:]:
            src = front40.path(s,r) if arm=='ranked1' else folder(s,r)/'verified'
            z = read(src/'result.json')
            assert z['initial']==row['initial'] and z['gate_sha256']==common.GATE_SHA
            row.update({k:z[k] for k in fields}, source=str(src.relative_to(front40.hundred.REPO)),
                       planner='front-reviewed v3', verifier=model_hash if arm=='verified_in_sample' else '',
                       fusion=(z['coverage']+z['exploration'])/2)
        assert abs(row['fusion']-(row['coverage']+row['exploration'])/2)<1e-8
        rows.append(row)
    seeds = sorted(set(v['seed'] for v in rows))
    idx = {(v['seed'],v['repeat'],v['arm']):v for v in rows}
    assert len(rows)==len(idx)==1200 and len(seeds)==100 and len(dev_seeds)==40
    for s in seeds:
        for r in range(3):
            assert len({idx[s,r,a]['initial'] for a in ARMS})==1
    # Retain the decisions already deployed on the other 60 seeds. Check every
    # receipt on the 300 trajectories before reporting a shared lookup table.
    former = read(front40.hundred.PAPER/'tuned_receipts.json')
    retained = [record for record in former['records'] if record['seed'] not in dev_seeds]
    merged_keys = sorted({v['key'] for v in retained} | set(trained['keys']))
    combined = dict(key_type=trained['key_type'], keys=merged_keys, records=retained+trained['records'],
                    gate=common.GATE_SHA, scope='In-sample lookup on 100 fixed fires; archived planning on 60, front-reviewed planning on 40.')
    for s in seeds:
        for r in range(3):
            row = idx[s,r,'verified_in_sample']
            trace = read(front40.hundred.REPO/row['source']/'decisions.json')
            vetoed = False
            for ev in trace:
                if 'accept' in ev:
                    reject = not vetoed and ev['receipt_fingerprint'] in merged_keys
                    assert int(not reject)==ev['accept']
                    vetoed |= reject
            assert int(vetoed)==row['rejected']
    atomic(TABLES/'combined_receipts_100.json',combined)
    def summary(group):
        return [dict(arm=a,seeds=len(group),episodes=3*len(group),**{
            k:mean(mean(idx[s,r,a][k] for r in range(3)) for s in group) for k in metrics}) for a in ARMS]
    small = summary(sorted(dev_seeds))
    wide = summary(seeds)
    pairs = []
    trials = []
    for s, r in CASES:
        d = folder(s,r)
        val = read(d/'validation.json')
        assert val['checkpoint']==model_hash
        assert val['ppo']==idx[s,r,'ranked1']['burn'] and val['verified']==idx[s,r,'verified_in_sample']['burn']
        winner = read(selected(s,r)/'trial.json')
        batches = [('late',read(d/'trial.json'))]
        if (s,r) in EARLY_CASES:
            batches.append(('early',read(d/'earlier_trial.json')))
        for phase,tr in batches:
            candidate = tr.get('candidate') or {}
            trials.append(dict(seed=s,repeat=r,phase=phase,arrival=candidate.get('arrival'),actual_delay=candidate.get('delay'),
                               key=candidate.get('key'),ppo_burn=tr['burn'],forced_veto_burn=tr.get('rejected_burn'),
                               forced_veto_saved=tr.get('saved'),activated=int(bool(val['vetoes'] and winner.get('candidate')==tr.get('candidate')))))
        pairs.append(val)
    paired_seeds=[dict(seed=s,**{a:mean(idx[s,r,a]['burn'] for r in range(3)) for a in ARMS},
                       saved_vs_ppo=mean(idx[s,r,'ranked1']['burn']-idx[s,r,'verified_in_sample']['burn'] for r in range(3)))
                  for s in seeds]
    def counts(values):
        return dict(wins=sum(i>0 for i in values),ties=sum(i==0 for i in values),losses=sum(i<0 for i in values))
    gains = [p['saved'] for p in pairs]
    wins = [p for p in pairs if p['saved']>0]
    all_gains=[p['saved_vs_ppo'] for p in paired_seeds]
    outcomes = [p['forced_veto_saved'] for p in trials if p['forced_veto_saved'] is not None]
    signed_new = list((DESK/'answers').glob('[!.]*'))
    requests = list((DESK/'requests').glob('[!.]*'))
    assert {p.name for p in signed_new} == {p.name for p in requests}
    for path in signed_new:
        key=path.name
        a=signed(key)
        assert a['observation']==read(DESK/'requests'/key) and a['hash']==planner.key(a['observation'])==key
        assert a['drafter']!=a['reviewer'] and a['plan']==planner.decode(a['observation'],a['raw'],station.REVIEW_FIELD)
    stats = dict(episode=counts(gains),seed=counts([p['saved_vs_ppo'] for p in paired_seeds if p['seed'] in dev_seeds]),
                 all100=counts(all_gains),vetoes=sum(p['vetoes'] for p in pairs),keys=len(trained['keys']),
                 receipts=sum(len(read(folder(s,r)/'contexts.json')) for s,r in CASES),
                 trials=counts(outcomes),improved_mean=mean(p['saved'] for p in wins) if wins else None,
                 best=max(p['saved'] for p in pairs),new_signed_orders=len(signed_new),model=model_hash,combined_keys=len(merged_keys),
                 gain40=small[2]['burn']-small[3]['burn'],gain100=wide[2]['burn']-wide[3]['burn'])
    for name,v in [('episodes_100',rows),('four_methods_100',wide),('four_methods_40',small),
                   ('paired_seeds_100',paired_seeds),('paired_episodes_40',pairs),('training_trials_40',trials)]:
        report.write_csv(TABLES/(name+'.csv'),v)
    atomic(TABLES/'summary.json',stats)
    atomic(TABLES/'protocol.json',dict(read(OUT/'protocol.json'),early_supplement=read(OUT/'early_supplement.json')))
    atomic(TABLES/'tuned_receipts.json',trained)
    names=['纯 RL','持续调用大模型（等待时沿用旧规划）','纯 PPO 门控','PPO 门控＋样本内查表验证器']
    lines=['# 火线规划复核后，新增 40 个种子的验证器拟合与完整 100 种子汇总','',
           '自然通信延迟，每个火场有三条配对通信流，每局 600 步。指标先在火场内平均，再对火场等权平均。覆盖率、探索率是每局 600 步的均值，融合指标为两者的算术平均。','']
    for title,table in [('新增 40 个种子',small),('完整 100 个种子',wide)]:
        lines.extend(['## '+title,'','| 方法 | 平均过火格数 ↓ | 平均覆盖率 | 平均探索率 | 融合指标 |','|---|---:|---:|---:|---:|'])
        lines.extend(f"| {n} | {front40.display_cells(v['burn'])} | {v['coverage']:.2%} | {v['exploration']:.2%} | {v['fusion']:.2%} |" for n,v in zip(names,table))
        lines.append('')
    lines.extend([f"新增 40 个火场，验证器较同版纯 PPO 平均少烧 {stats['gain40']:.2f} 格。按种子 {stats['seed']['wins']} 胜、{stats['seed']['ties']} 平、{stats['seed']['losses']} 负。按局 {len(wins)} 胜、{stats['episode']['ties']} 平、{stats['episode']['losses']} 负。严格改善局平均少烧 {stats['improved_mean']:.2f} 格，单局最多 {stats['best']} 格。",'',
        '拟合时从同一初始状态逐步重放纯 PPO，在每局选定的晚期公开回令上试验退回本地 RL，并给每个种子的一条预定通信流补测一次较早回令，直到第 600 步。所有候选结果都进入逐局训练记录。仅将实测有益的指令指纹写入查找表，每局最多否决一次，未匹配则采纳。随后固定表，从初始状态重跑全部 120 局，校验过火、覆盖、探索及执行轨迹与对应对照或分叉逐步一致。','',
        '这 40 个种子同时参与规划复核与验证器拟合，结果度量样本内收益。累计表沿用原 60 个种子的历史结果与全部 RL、持续调用对照。合并保留原 60 个种子的有效指纹后，按到达顺序重放 300 局回令，逐条核对采纳与否决均与记录相符。新增 40 个种子的两个 PPO 组使用第三版火线规划，持续调用仍使用较早版本。因此，新增 40 个种子上估计验证器贡献应比较同版的两个 PPO 组。','',
        '[逐局结果](episodes_100.csv) · [逐种子](paired_seeds_100.csv) · [120 次配对复跑](paired_episodes_40.csv) · [全部训练候选](training_trials_40.csv) · [40 种子冻结查找表](tuned_receipts.json) · [100 种子合并查找表](combined_receipts_100.json)'])
    (TABLES/'README.md').write_text('\n'.join(lines)+'\n')
    print(stats,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--workers', type=int, default=12)
    opts = p.parse_args()
    init()
    with ProcessPoolExecutor(opts.workers) as pool:
        list(pool.map(probe, CASES))
    with ProcessPoolExecutor(opts.workers) as pool:
        list(pool.map(earlier, EARLY_CASES))
    select_and_fit()
    with ProcessPoolExecutor(opts.workers) as pool:
        list(pool.map(replay, CASES))
    (DESK/'COMPLETE').touch()
    publish()
