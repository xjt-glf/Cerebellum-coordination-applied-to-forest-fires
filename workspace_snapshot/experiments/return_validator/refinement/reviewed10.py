"""Repeat the ten-world panel, changing only the common LLM planning desk."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from math import dist
from statistics import mean

from . import fresh10, review_station as desk
from .runtime import atomic, read, digest
from ...joint_control.fire_gate import planner

TABLES = fresh10.TABLES.parent/'fresh10_reviewed'
ORIGINAL = fresh10.OUT
ORIGINAL_ORDER = fresh10.signed_order


@lru_cache(maxsize=2048)
def signed(key):
    item = read(desk.DESK/'answers'/key)
    draft = read(desk.DESK/'drafts'/key)
    assert read(desk.DESK/'requests'/key) == item['observation']
    assert item['hash'] == planner.key(item['observation']) == key == draft['hash']
    assert item['reviewer'] != item['drafter'] == draft['actor']
    assert item['draft'] == draft['raw'] and item['reason'].strip()
    assert item['plan'] == planner.decode(item['observation'],item['raw'],desk.REVIEW_FIELD)
    return item


def configure():
    fresh10.OUT = desk.ROOT
    fresh10.TABLES = TABLES
    fresh10.runtime.obtain = desk.obtain
    fresh10.signed_order = signed


def register():
    desk.init()
    source = read(ORIGINAL/'protocol.json')
    spec = dict(source, planner='Two-stage public-order desk. GPT-6.1 Sol drafts; independent GPT-6.1 Sol or lead Codex reviews.',
                planner_guide=desk.GUIDE, reference='fresh10_after_fixed50',
                design='Paired development replay on all ten previous worlds. Original results used to improve the planner.',
                fit_on_this_panel=False, planner_tuned_on_this_panel=True)
    path = desk.ROOT/'protocol.json'
    if path.exists():
        assert read(path) == spec
    else:
        atomic(path,spec)


def run(job):
    configure()
    fresh10.run(job)


def review_indicators(directory, lookup, seeds):
    indicators = Counter()
    sector = {'west':3,'east':4,'south':5,'north':6}
    for seed in seeds:
        for repeat in range(3):
            log = read(directory/f'stream_{repeat}/runs/{seed}_-1_{repeat}_ranked1/decisions.json')
            for event in log:
                if event.get('accept') != 1:
                    continue
                record = lookup(event['hash'])
                obs, plan = record['observation'],record['plan']
                fronts = obs['F']
                indicators['deliveries'] += 1
                if not fronts:
                    indicators['no_observed_fire'] += 1
                    indicators['three_plus_relays_no_fire'] += sum(u['task']=='relay' for u in plan['uavs']) >= 3
                for uav in plan['uavs']:
                    if fronts and uav['task']=='explore':
                        indicators['scout_orders_with_fire'] += 1
                        indicators['scout_within_8_of_centroid'] += min(dist(uav['target'],f[:2]) for f in fronts) < 8
                for order in plan['people']:
                    if order['task'] != 'contain':
                        continue
                    index = sector.get(order['approach_sector'])
                    if index is None:
                        continue
                    front = min(fronts,key=lambda f:dist(f[:2],order['target']))
                    if front[index] is None:
                        continue
                    for pid in order['person_ids']:
                        xy = obs['P'][pid-1][1:3]
                        indicators['directional_person_orders_evaluable'] += 1
                        nearest = min(dist(xy,edge) for edge in front[3:] if edge is not None)
                        indicators['chosen_edge_over_8_extra'] += dist(xy,front[index])-nearest > 8
    return indicators


def publish_diagnostics():
    seeds = fresh10.SEEDS
    def burn(directory, seed, repeat, arm):
        return read(directory/f'stream_{repeat}/runs/{seed}_-1_{repeat}_{arm}/result.json')['burn']
    paired = []
    for s in seeds:
        result = dict(seed=s)
        for name, path in [('previous',ORIGINAL),('reviewed',desk.ROOT)]:
            for arm in fresh10.ARMS:
                result[name+'_'+arm] = mean(burn(path,s,r,arm) for r in range(3))
        result['ppo_saved_vs_rl'] = result['reviewed_rl']-result['reviewed_ranked1']
        result['ppo_saved_vs_previous'] = result['previous_ranked1']-result['reviewed_ranked1']
        paired.append(result)
    fresh10.report.write_csv(TABLES/'previous_vs_reviewed.csv',paired)
    failures = [p['seed'] for p in paired if p['previous_ranked1'] > p['previous_rl']]
    indicators = []
    for name, path, orders in [('previous',ORIGINAL,ORIGINAL_ORDER),('reviewed',desk.ROOT,signed)]:
        for population, subset in [('all_ten',seeds),('previous_seven_losses',failures)]:
            indicators.append(dict(panel=name,population=population,**review_indicators(path,orders,subset)))
    columns = list(dict.fromkeys(k for row in indicators for k in row))
    fresh10.report.write_csv(TABLES/'order_audit.csv',[{k:row.get(k,0) for k in columns} for row in indicators])
    return paired


def report():
    configure()
    fresh10.publish()
    checked = Counter()
    calls = Counter()
    adoptions = Counter()
    for seed in fresh10.SEEDS:
        for repeat in range(3):
            for arm in fresh10.ARMS:
                dest = fresh10.directory(seed,repeat,arm)
                if arm == 'rl':
                    old = ORIGINAL/dest.relative_to(desk.ROOT)
                    assert digest(old/'steps.json') == digest(dest/'steps.json')
                log = read(dest/('requests.json' if arm in ('always','rl') else 'decisions.json'))
                for event in log:
                    if 'hash' in event:
                        calls[event['hash'],arm] += 1
                        if event['status'] == 'success' and event.get('accept',1):
                            adoptions[event['hash'],arm] += 1
    used = {key for key,_ in calls}
    assert used == desk.names(desk.DESK/'answers') == desk.names(desk.DESK/'requests') == desk.names(desk.DESK/'drafts')
    orders = []
    for key in sorted(used):
        order = signed(key)
        checked[order['reviewer']] += 1
        checked['changed'] += order['raw'] != order['draft']
        orders.append(dict(request_hash=key,t=order['observation']['t'],draft=order['draft'],
                           final=order['raw'],changed=int(order['raw']!=order['draft']),
                           drafter=order['drafter'],reviewer=order['reviewer'],reason=order['reason'],
                           **{arm+'_requests':calls[key,arm] for arm in fresh10.ARMS[1:]},
                           **{arm+'_adopted':adoptions[key,arm] for arm in fresh10.ARMS[1:]}))
    fresh10.report.write_csv(TABLES/'reviewed_orders.csv',orders)
    atomic(TABLES/'review_counts.json',dict(unique=len(used),**checked))
    path = TABLES/'README.md'
    text = path.read_text().replace('十个新种子上的独立复验','复核规划指令后的配对复测')
    text = text.replace('每个种子使用三个自然时延通信流','此轮根据上一轮结果修改了规划指引，并在同一批 10 个开发种子上复测。每个种子使用三个自然时延通信流')
    lines = [text, f'本轮共 {len(used)} 个不同的请求时快照，每份指令由一名规划员起草，再经另一名复核者签发。复核改动 {checked["changed"]} 份草案。相同公开快照共享最终指令。']
    pairs = publish_diagnostics()
    wins = sum(row['ppo_saved_vs_rl']>0 for row in pairs)
    ties = sum(row['ppo_saved_vs_rl']==0 for row in pairs)
    lines += ['',f'按每个种子的三条通信流平均，PPO 相对纯 RL 为 {wins} 胜、{ties} 平、{len(pairs)-wins-ties} 负。正数表示少烧，平均差为 {mean(r["ppo_saved_vs_rl"] for r in pairs):.2f} 格。',
              '上一轮与本轮的逐种子对照见 [previous_vs_reviewed.csv](previous_vs_reviewed.csv)，请求时的指令审计计数见 [order_audit.csv](order_audit.csv)。',
              '可直接使用的[规划与复核指引](规划与复核说明.md)包含两条已采纳指令的修改实例。全部[逐条指令记录](reviewed_orders.csv)保留公开请求指纹、草案、最终签发指令、复核人及各组采纳次数。']
    path.write_text('\n'.join(lines)+'\n')
    (desk.DESK/'COMPLETE').touch()
    print(lines[-1], flush=True)


if __name__ == '__main__':
    register()
    jobs = [(s,r,arm) for r in range(3) for arm in fresh10.ARMS for s in fresh10.SEEDS]
    with ProcessPoolExecutor(16) as pool:
        for _ in pool.map(run,jobs):
            pass
    report()
