"""Describe how often the verifier acts and the terminal consequences when it does."""
from statistics import mean,median
from .runtime import ROOT,read,atomic
from .. import report
from . import primary


def paired_run(base,candidate):
    a=read(base/'result.json');v=read(candidate/'result.json')
    assert (a['seed'],a['band'],a['repeat'],a['initial'])==(v['seed'],v['band'],v['repeat'],v['initial'])
    gain=a['burn']-v['burn'];n=v['rejected']
    assert n in (0,1) and (n or gain==0)
    rows=[q for q in read(candidate/'decisions.json') if q.get('accept')==0]
    assert len(rows)==n
    event=rows[0] if rows else {}
    return dict(seed=v['seed'],band=v['band'],repeat=v['repeat'],burn_ppo=a['burn'],burn_with_verifier=v['burn'],
                saved=gain,veto=n,successful_deliveries=v['adopted']+n,base_successful_deliveries=a['adopted'],
                request=event.get('t'),arrival=event.get('arrival'),actual_delay=event.get('elapsed'))


def metrics(rows):
    total=len(rows);fired=[x for x in rows if x['veto']]
    wins=[x for x in fired if x['saved']>0];losses=[x for x in fired if x['saved']<0]
    changed=len(wins)+len(losses);no_effect=len(fired)-changed
    delivered=sum(x['successful_deliveries'] for x in rows)
    def div(x,n):return x/n if n else None
    def case(x):return {k:x[k] for k in ('seed','band','repeat','request','arrival','actual_delay','burn_ppo','burn_with_verifier','saved')}
    return dict(episodes=total,successful_returns=delivered,vetoes=len(fired),veto_rate_per_delivery=div(len(fired),delivered),
        veto_episode_rate=div(len(fired),total),no_veto_episodes=total-len(fired),beneficial_veto=len(wins),
        neutral_veto=no_effect,harmful_veto=len(losses),strict_benefit_per_veto=div(len(wins),len(fired)),
        benefit_given_changed=div(len(wins),changed),mean_saved_in_wins=mean(x['saved'] for x in wins) if wins else None,
        median_saved_in_wins=median(x['saved'] for x in wins) if wins else None,
        largest_save=case(max(wins,key=lambda x:x['saved'])) if wins else None,
        largest_harm=case(min(losses,key=lambda x:x['saved'])) if losses else None,
        mean_saved_per_veto=mean(x['saved'] for x in fired) if fired else None,
        mean_saved_over_all=mean(x['saved'] for x in rows) if rows else None)


def text_line(m):
    def fmt(x,pattern):return format(x,pattern) if x is not None else '无样本'
    peak=m['largest_save'];loss=m['largest_harm']
    if not m['vetoes']:return f"{m['successful_returns']} 条成功回令全部采纳，逐局与冻结 PPO 打平。此面板没有出手有效率或胜局幅度样本。"
    win_part=(f"胜局平均少烧 {m['mean_saved_in_wins']:.2f} 格，最大少烧 {peak['saved']} 格。" if peak else "该面板没有严格胜局。")
    return (f"{m['successful_returns']} 条成功回令中拒绝 {m['vetoes']} 条（{fmt(m['veto_rate_per_delivery'],'.1%')}）。"
            f"出手后 {m['beneficial_veto']} 胜、{m['neutral_veto']} 平、{m['harmful_veto']} 负，严格有效率 {fmt(m['strict_benefit_per_veto'],'.1%')}。"
            f"{win_part}"
            f"最大一次多烧 {-loss['saved'] if loss else 0} 格。")


def small_report():
    d=primary.OUT/'interventions';d.mkdir(exist_ok=True)
    names=[('pilot','原四种子回归'),('v6_regression','旧八种子回归'),('independent_v7','第七版八种子校准'),
           ('confirmation','四种子双随机流确认')]
    md=['# 稀疏否决的效果','',
        '主表采用完整的逐局配对。一次指同一场景、同一延迟档和同一通信随机流运行 600 步。每局最多否决一条回令，少烧数等于纯 PPO 的终局过火格数减去加校验器的格数。出手有效率以全部实际否决为分母。','',
        '| 面板 | 局数 | 成功回令 | 否决数 | 出手后胜 / 平 / 负 | 出手有效率 | 胜局平均少烧 | 胜局中位少烧 | 最大少烧 | 最大多烧 |',
        '|---|---:|---:|---:|---|---:|---:|---:|---:|---:|']
    allstats={}
    for panel,label in names:
        folder=ROOT/panel
        if not (folder/f'{primary.V}.json').exists():continue
        cases=[]
        for f in sorted(folder.glob(f'*_{primary.V}/validated.json')):
            root=f.parent
            cases.append(paired_run(folder/(root.name[:-len(primary.V)]+'accept'),root))
        a=metrics(cases);allstats[panel]=a
        report.write_csv(d/f'{panel}_paired_episodes.csv',cases)
        def show(v,ft='.1f'):return format(v,ft) if v is not None else '—'
        b=a['largest_save'];h=a['largest_harm']
        md.append(f"| {label} | {a['episodes']} | {a['successful_returns']} | {a['vetoes']} | {a['beneficial_veto']} / {a['neutral_veto']} / {a['harmful_veto']} | {show(a['strict_benefit_per_veto'],'.1%')} | {show(a['mean_saved_in_wins'])} | {show(a['median_saved_in_wins'])} | {b['saved'] if b else '—'} | {-h['saved'] if h else 0} |")
    md+=['','95% 不劣率按种子和时延配对统计，先平均该配对的各次通信重复。这里的有效率和极值按单局统计。回归、校准和独立确认分别列示。每个面板保留全部未出手、打平和多烧的局。']
    atomic(d/'metrics.json',allstats);(d/'RESULTS.md').write_text('\n'.join(md)+'\n')


if __name__=='__main__':small_report()
