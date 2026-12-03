"""Prospective four-arm evaluation of the frozen fixed-50 receipt lookup."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from statistics import mean
import random
from . import fixed50, runtime
from .runtime import ROOT, read, atomic, digest
from .. import common, engine, report
from ...joint_control.return_gate import screen
from ...joint_control.fire_gate import planner
from ...mac_gate.latency import Latency, timing

SEEDS=random.Random(20261202).sample(range(21000000,22000000),10)
ARMS=('rl','always','ranked1','verified_lookup')
OUT=ROOT/'fresh10_after_fixed50'
TABLES=ROOT.parents[1]/'data/paper_experiments/fresh10'
MODEL=fixed50.OUT/'tuned_receipts.json'


def register():
    OUT.mkdir(exist_ok=True)
    spec=dict(seeds=SEEDS,seed_draw='random.Random(20261202).sample(range(21000000,22000000),10)',
              repeats=[0,1,2],band=-1,steps=600,arms=ARMS,gate=common.GATE_SHA,
              validator=digest(MODEL),planner='gpt-6.1-sol; same signed plan for each identical public request',
              fit_on_this_panel=False)
    assert not set(SEEDS)&set(common.SEEDS)
    spec['arms']=list(ARMS)
    p=OUT/'protocol.json'
    if p.exists():assert read(p)==spec
    else:atomic(p,spec)


def directory(s,r,arm):
    return OUT/f'stream_{r}'/'runs'/f'{s}_-1_{r}_{arm}'


def run(job):
    s,r,arm=job
    d=directory(s,r,arm)
    if (d/'checked.json').exists():return
    if arm in ('rl','always'):
        # Distinct destinations per stream ensure a physical run even for RL.
        screen.STORE=d.parents[1]
        d.parent.mkdir(parents=True,exist_ok=True)
        screen.obtain=runtime.obtain
        screen.play((s,-1,r,arm))
    else:
        runtime.configure()
        keys = set()
        if arm == 'verified_lookup':
            assert digest(MODEL)==read(OUT/'protocol.json')['validator']
            keys=set(read(MODEL)['keys'])
        current=None;used=False
        def remember(k):
            nonlocal current
            current=k
        def lookup(x):
            nonlocal used
            veto=not used and current in keys
            used|=veto
            return not veto,dict(receipt_fingerprint=current)
        engine.encode=fixed50.use_fingerprint(remember)
        policy=lookup if arm=='verified_lookup' else engine.accept_all
        engine.run(s,-1,r,policy,f'fresh10_{s}_{r}_{arm}',d)
    z=read(d/'result.json');steps=read(d/'steps.json')
    assert (z['seed'],z['band'],z['repeat'])==(s,-1,r)
    assert len(steps)==600 and z['burn']==steps[-1]['burned']
    assert all(abs(z[k]-mean(t[k] for t in steps))<1e-8 for k in ('coverage','exploration'))
    if arm in ('verified_lookup','ranked1'):assert z['gate_sha256']==common.GATE_SHA
    atomic(d/'checked.json',dict(steps=digest(d/'steps.json'),result=digest(d/'result.json')))


@lru_cache(maxsize=2048)
def signed_order(key):
    for store in (runtime.STORE, common.STATION, common.PREVIOUS):
        path = store / 'answers' / key
        if path.is_file():
            answer = read(path)
            observation = answer['observation']
            assert planner.key(observation) == answer['hash'] == key
            assert answer['author_model'] == 'gpt-6.1-sol'
            assert answer['shard'] == int(key[:8], 16) % 3
            assert planner.decode(observation, answer['raw'], answer['plan']['review']) == answer['plan']
            return answer
    raise FileNotFoundError(key)


def audit_gate_orders(folder, result):
    service = Latency(result['seed'] + 70000 + 1000003 * result['repeat'])
    log = read(folder / 'decisions.json')
    execution = read(folder / 'execution.json')
    assert log[0]['t'] == 0 and log[-1]['end'] == 600
    assert all(a['end'] == b['t'] for a, b in zip(log, log[1:]))
    total = adopted = rejected = 0
    for event in log:
        t = event['t']
        if event['gate'] == 0:
            assert event['end'] == min(600, t + 20)
            continue
        total += 1
        observation = signed_order(event['hash'])['observation']
        assert t == observation['t']
        sample = service.sample(observation, observation['delay_prediction'])
        assert sample == event['sample']
        window = timing(t, sample['delay'], sample['failure'])
        assert event['status'] == window['status'] and event['wait'] == window['wait']
        waiting = [segment for segment in execution if segment['phase'] == 'waiting'
                   and t <= segment['t'] < t + window['wait']]
        assert sum(segment['duration'] for segment in waiting) == window['wait']
        source = 'hold_existing' if event['gate'] == 1 else 'local_rl'
        assert all(segment['source'] == source for segment in waiting)
        if window['accepted']:
            assert event['arrival'] == t + sample['delay'] and event['elapsed'] == sample['delay']
            adopted += event['accept']
            rejected += 1 - event['accept']
        else:
            assert 'accept' not in event
    assert (total, adopted, rejected) == (result['requests'], result['adopted'], result['rejected'])


def publish():
    TABLES.mkdir(exist_ok=True)
    rows=[];seed_rows=[];metrics=('burn','coverage','exploration','fusion','requests','adopted','rejected')
    keys=set(read(MODEL)['keys'])
    for s in SEEDS:
        for r in range(3):
            per={}
            for arm in ARMS:
                d=directory(s,r,arm);z=read(d/'result.json');audit=read(d/'checked.json')
                assert digest(d/'steps.json')==audit['steps'] and digest(d/'result.json')==audit['result']
                if arm in ('rl', 'always'):
                    report.audit(d, s, -1, r, arm, {}, order_lookup=signed_order)
                else:
                    audit_gate_orders(d, z)
                per[arm]=z
                rows.append(dict(seed=s,repeat=r,arm=arm,band=-1,
                                 **{k:z[k] for k in ('burn','coverage','exploration','requests','adopted')},
                                 rejected=z['rejected'] if arm in ('verified_lookup','ranked1') else 0,
                                 fusion=(z['coverage']+z['exploration'])/2,source=str(d.relative_to(ROOT.parents[1]))))
            assert len({z['initial'] for z in per.values()})==1
            d=directory(s,r,'verified_lookup')
            decisions=read(d/'decisions.json');used=False
            for ev in decisions:
                if 'accept' in ev:
                    reject=not used and ev['receipt_fingerprint'] in keys
                    assert ev['accept']==int(not reject)
                    used|=reject
            assert int(used)==per['verified_lookup']['rejected']
            if not used:assert digest(d/'steps.json')==digest(directory(s,r,'ranked1')/'steps.json')
        burned = {arm:mean(z['burn'] for z in rows if z['seed']==s and z['arm']==arm) for arm in ARMS}
        seed_rows.append(dict(seed=s, **burned,
                              saved_ppo_vs_always=burned['always']-burned['ranked1'],
                              saved_verifier_vs_ppo=burned['ranked1']-burned['verified_lookup']))
    overall=[dict(arm=arm,episodes=30,**{k:mean(z[k] for z in rows if z['arm']==arm) for k in metrics}) for arm in ARMS]
    report.write_csv(TABLES/'four_methods.csv',overall)
    report.write_csv(TABLES/'episodes.csv',rows);report.write_csv(TABLES/'paired_seeds.csv',seed_rows)
    atomic(TABLES/'protocol.json',read(OUT/'protocol.json'))
    lines=['# 十个新种子上的独立复验','','每个种子使用三个自然时延通信流，每局 600 步。固定查表验证器仅使用之前 50 个种子拟合的公开回令指纹。每组 30 局，火场等权。','',
           '| 方法 | 平均过火格数 | 平均覆盖率 | 平均探索率 | 融合指标 | 每局请求 | 每局否决 |','|---|---:|---:|---:|---:|---:|---:|']
    for label,z in zip(('纯 RL','持续调用大模型（等待时沿用旧规划）','PPO 门控','PPO 门控＋冻结查表验证器'),overall):
        lines.append(f"| {label} | {z['burn']:.2f} | {z['coverage']:.2%} | {z['exploration']:.2%} | {z['fusion']:.2%} | {z['requests']:.2f} | {z['rejected']:.2f} |")
    lines += ['', '融合指标为平均覆盖率与平均探索率的等权均值。每局请求数包含未成功送达的请求。持续调用组每逢可请求的决策点就发起请求，等待期沿用可用的旧规划；没有可沿用的规划时执行本地 RL。']
    validator = [z for z in rows if z['arm'] == 'verified_lookup']
    rejected = sum(z['rejected'] for z in validator)
    received = rejected + sum(z['adopted'] for z in validator)
    lines += ['', f'冻结验证器在 {received} 条成功回令中否决 {rejected} 条。']
    for metric, label in [('saved_ppo_vs_always','PPO 相对持续调用'),('saved_verifier_vs_ppo','查表验证器相对纯 PPO')]:
        savings = [row[metric] for row in seed_rows]
        wins = sum(v > 0 for v in savings)
        losses = sum(v < 0 for v in savings)
        lines.append(f'{label}按种子统计为 {wins} 胜、{len(savings)-wins-losses} 平、{losses} 负，平均过火差（对照减本组）为 {mean(savings):.2f} 格。')
    lines += ['', '逐局数据与原始轨迹路径见 [episodes.csv](episodes.csv)，逐种子的配对过火格数见 [paired_seeds.csv](paired_seeds.csv)。']
    (TABLES/'README.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':
    register()
    # Distribute simultaneous requests across wildfires to keep the planning stations fed.
    jobs=[(s,r,arm) for r in range(3) for arm in ARMS for s in SEEDS]
    with ProcessPoolExecutor(12) as pool:list(pool.map(run,jobs))
    publish()
