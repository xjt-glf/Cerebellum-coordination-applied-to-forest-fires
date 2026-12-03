"""Export existing experiments without running simulations."""
from pathlib import Path
from statistics import mean
from collections import defaultdict
import gzip
import json
import shutil

from workspace_snapshot.experiments.return_validator import common, report
from workspace_snapshot.experiments.joint_control.fire_gate import planner
from workspace_snapshot.experiments.mac_gate.latency import Latency, timing

OUT=Path(__file__).resolve().parent
REPO=OUT.parents[1]
OLD=common.ROOT
ROOT=OLD.parent/'return_validator_refinement_20261127'
read=common.read
write=report.write_csv


def row(p,arm,panel,band):
    v=read(p/'result.json')
    steps=read(p/'steps.json')
    assert len(steps)==600 and steps[-1]['burned']==v['burn']
    assert all(abs(v[k]-mean(x[k] for x in steps))<1e-8 for k in ('coverage','exploration'))
    return dict(panel=panel,arm=arm,seed=v['seed'],band=band,repeat=v['repeat'],initial=v['initial'],
                burn=v['burn'],coverage=v['coverage'],exploration=v['exploration'],
                fusion=(v['coverage']+v['exploration'])/2,requests=v['requests'],
                adopted=v['adopted'],rejected=v.get('rejected',0),source=str(p.relative_to(REPO)))


def aggregate(rows,keys):
    groups=defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return [dict(zip(keys,group),episodes=len(rs),seeds=len({r['seed'] for r in rs}),
                 **{k:mean(r[k] for r in rs) for k in report.KEYS}) for group,rs in groups.items()]


def write_four_arms(directory,rows,pairs):
    assert len(rows)==600 and len(pairs)==50
    directory.mkdir(exist_ok=True)
    summary=aggregate(rows,['panel','arm'])
    assert all(r['episodes']==150 and r['seeds']==50 for r in summary) and len(summary)==4
    write(directory/'main_summary.csv',summary)
    write(directory/'main_episodes.csv',rows)
    write(directory/'main_paired_seeds.csv',pairs)
    with gzip.open(directory/'main_steps.jsonl.gz','wt',encoding='utf-8') as h:
        for r in rows:
            item={k:r[k] for k in ('seed','band','repeat','arm')}
            item['steps']=read(REPO/r['source']/'steps.json')
            h.write(json.dumps(item,separators=(',',':'))+chr(10))
    return summary


def audit_return_log(episode,veto_keys):
    folder=episode/'verified'
    result=read(folder/'result.json')
    log=read(folder/'decisions.json')
    phases=read(folder/'execution.json')
    assert log[0]['t']==0 and log[-1]['end']==600
    assert all(a['end']==b['t'] for a,b in zip(log,log[1:]))
    svc=Latency(result['seed']+70000+1000003*result['repeat'])
    rejected=adopted=total=0
    for ev in log:
        if not ev['gate']:
            continue
        total+=1
        h=ev['hash']
        signed=next(store/'answers'/h for store in (common.STATION,common.PREVIOUS,ROOT/'sol')
                    if (store/'answers'/h).is_file())
        ans=read(signed)
        assert ans['author_model']=='gpt-6.1-sol' and planner.key(ans['observation'])==ans['hash']==h
        assert planner.decode(ans['observation'],ans['raw'],ans['plan']['review'])==ans['plan']
        sample=svc.sample(ans['observation'],ans['observation']['delay_prediction'])
        assert sample==ev['sample']
        window=timing(ev['t'],sample['delay'],sample['failure'])
        assert window['status']==ev['status'] and window['wait']==ev['wait']
        if not window['accepted']:
            assert 'accept' not in ev
            continue
        assert ev['elapsed']==sample['delay'] and ev['arrival']==ev['t']+ev['elapsed']
        veto=(rejected==0 and ev['receipt_fingerprint'] in veto_keys)
        assert ev['accept']==int(not veto)
        if veto:
            segment=[s for s in phases if s['phase']=='rejected' and s['t']==ev['arrival']]
            assert len(segment)==1 and segment[0]['source']=='local_rl' and segment[0]['duration']==window['formal_steps']
            rejected+=1
        else:
            adopted+=1
    assert (total,adopted,rejected)==(result['requests'],result['adopted'],result['rejected'])


def export_fixed50(old_rows):
    from workspace_snapshot.experiments.return_validator.refinement import fixed50
    root=fixed50.OUT
    stats=read(root/'summary.json')
    checkpoint=common.digest(root/'tuned_receipts.json')
    assert stats['seeds']==50 and stats['episodes']==150 and stats['in_sample']

    veto_keys=set(read(root/'tuned_receipts.json')['keys'])
    rows=[]; pairs=[]
    by_case={(r['seed'],r['repeat'],r['arm']):r for r in old_rows}
    for seed in common.SEEDS:
        streams=[]
        for rep in common.REPEATS:
            originals=[dict(by_case[seed,rep,arm],panel='natural_50x3_in_sample') for arm in report.CODES[:3]]
            ppo=originals[-1]
            episode=fixed50.folder(seed,rep)
            verified=row(episode/'verified','verified_in_sample','natural_50x3_in_sample',-1)
            run=read(episode/'verified/result.json')
            check=read(episode/'validation.json')
            audit_return_log(episode,veto_keys)
            assert (verified['seed'],verified['band'],verified['repeat'])==(seed,-1,rep)
            assert check['checkpoint']==checkpoint and run['gate_sha256']==common.GATE_SHA
            assert len({x['initial'] for x in [*originals,verified]})==1
            assert (ppo['burn'],verified['burn'],verified['rejected'])==(check['ppo'],check['verified'],check['vetoes'])
            if not verified['rejected']:
                assert common.digest(episode/'verified/steps.json')==common.digest(REPO/ppo['source']/'steps.json')
            rows.extend([*originals,verified]);streams.append((ppo,verified))
        each={arm:mean(by_case[seed,r,arm]['burn'] for r in common.REPEATS) for arm in report.CODES[:3]}
        pairs.append(dict(seed=seed,band=-1,**each,verified_in_sample=mean(v['burn'] for _,v in streams),
                     delta_versus_ppo=mean(v['burn']-a['burn'] for a,v in streams),
                     baseline_deliveries_total=sum(a['adopted'] for a,_ in streams),
                     candidate_rejections_total=sum(v['rejected'] for _,v in streams),
                     rejected=mean(v['rejected'] for _,v in streams)))
    summary=write_four_arms(OUT,rows,pairs)
    assert abs(stats['saved']+mean(z['delta_versus_ppo'] for z in pairs))<1e-9
    assert abs(stats['verified_burn']-summary[3]['burn'])<1e-9
    trials=[]
    for s in common.SEEDS:
        for r in common.REPEATS:
            job=read(fixed50.folder(s,r)/'trial.json')
            candidate=job['candidate'] or {}
            trials.append(dict(seed=s,repeat=r,baseline=job['burn'],one_veto=job.get('rejected_burn'),
                               saved=job.get('saved'),arrival=candidate.get('arrival'),delay=candidate.get('delay'),
                               fingerprint=candidate.get('key')))
    write(OUT/'in_sample_all_trials.csv',trials)
    for name in ('paired_episodes.csv','paired_seeds.csv','summary.json','tuned_receipts.json'):
        shutil.copy2(root/name,OUT/('in_sample_'+name))
    return summary,pairs,stats


def main():
    ck={'verifier_sha256':common.digest(OLD/'models/matched_ppo2.pt')}
    old_rows,old_pairs,_,_=report.profile(-1,ck)
    old_rows=[dict(panel='natural_50x3',**r) for r in old_rows]
    write_four_arms(OUT/'historical_matched_ppo2',old_rows,old_pairs)
    summary,pairs,stats=export_fixed50(old_rows)
    availability=[];partial=[]
    for b in range(5):
        counts=dict(band=b,expected_per_arm=150)
        for arm in report.CODES:
            n=0
            for s in common.SEEDS:
                for rep in range(3):
                    p=OLD/'formal'/f'{s}_{b}_{rep}' if arm=='verified' else common.baseline(s,b,rep,arm)
                    if (p/'result.json').exists():
                        partial.append(row(p,arm,'fixed_band_partial',b));n+=1
            counts[arm]=n
        availability.append(counts)
    write(OUT/'fixed_band_availability.csv',availability)
    write(OUT/'fixed_band_available_episodes.csv',partial)
    details=[];paired=[];inventory=[]
    for d in sorted(ROOT.iterdir()):
        groups=defaultdict(dict)
        for f in d.glob('*/validated.json'):
            s,b,r,arm=f.parent.name.split('_',3)
            groups[s,b,r][arm]=f.parent
        for arm in sorted({a for g in groups.values() for a in g if a!='accept'}):
            matched=sorted(k for k,g in groups.items() if 'accept' in g and arm in g)
            inventory.append(dict(panel=d.name,verifier=arm,controls=sum('accept' in g for g in groups.values()),
                                  candidates=sum(arm in g for g in groups.values()),matched=len(matched)))
            for key in matched:
                g=groups[key];b=int(key[1])
                a,c=(row(g[k],k,d.name,b) for k in ('accept',arm))
                assert a['initial']==c['initial']
                details.extend(dict(verifier=arm,**x) for x in (a,c))
                paired.append(dict(panel=d.name,verifier=arm,seed=a['seed'],band=b,repeat=a['repeat'],
                                   ppo=a['burn'],verified=c['burn'],extra_burn=c['burn']-a['burn'],rejected=c['rejected']))
    write(OUT/'small_panel_inventory.csv',inventory)
    write(OUT/'small_panel_episodes.csv',details)
    write(OUT/'small_panel_pairs.csv',paired)
    write(OUT/'small_panel_means.csv',aggregate(details,['panel','verifier','arm']))
    comparisons=[]
    groups=defaultdict(list)
    for r in paired:
        for band in (r['band'],'all'):
            groups[r['panel'],r['verifier'],band].append(r)
    for (panel,verifier,band),rr in groups.items():
        seed_profiles=defaultdict(list)
        for r in rr:
            seed_profiles[r['seed'],r['band']].append(r['extra_burn'])
        delta=[mean(values) for values in seed_profiles.values()]
        comparisons.append(dict(panel=panel,verifier=verifier,band=band,episodes=len(rr),pairs=len(delta),
                                wins=sum(x<0 for x in delta),ties=delta.count(0),losses=sum(x>0 for x in delta),
                                nonworse_rate=sum(x<=0 for x in delta)/len(delta),
                                mean_extra_burn=mean(delta)))
    write(OUT/'small_panel_comparisons.csv',comparisons)
    for name in ('paused_trial_results.csv','PAUSE_STATUS.json','METHOD.md'):
        shutil.copy2(ROOT/'fixed50_v7_tuned'/name,OUT/('in_sample_'+name))
    for name in ('four_arms.csv','seed_metrics.csv','primary.json','overview.json'):
        shutil.copy2(OLD.parent/'return_gate_20261118/sol/sealed'/name,OUT/('prior_gate_'+name))
    md=['# 论文实验数据','',
        '主表包含全部 50 个固定种子。每种子 3 条配对通信随机流，自然时延，每局 600 步。先对同一种子的 3 局取均值，再对种子等权平均。主表三个对照使用原始审计轨迹，样本内验证器组逐局从头复跑并核对到第 600 步。','',
        '| 方法 | 终局过火格数 ↓ | 平均覆盖率 ↑ | 平均探索率 ↑ | 融合指标 ↑ | 每局平均请求 | 每局平均否决 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for label,r in zip((*report.LABELS[:3],'冻结 PPO 门控＋样本内查表验证器'),summary):
        md.append(f"| {label} | {r['burn']:.2f} | {r['coverage']:.2%} | {r['exploration']:.2%} | {r['fusion']:.2%} | {r['requests']:.2f} | {r['rejected']:.2f} |")
    md.extend(['',f"主表的第四组在这 50 个种子的同三条通信流上，依据终局分叉收益选择要否决的公开回令指纹，每局最多否决一次。拟合和评估使用同一组轨迹。按种子为 {stats['wins']} 胜、{stats['ties']} 平、{stats['losses']} 负；相对冻结 PPO 平均少烧 {stats['saved']:.2f} 格。此结果描述固定面板的回放收益。融合指标为覆盖率与探索率的等权均值。",'',
      '## 数据文件','',
      '- [10 个新种子的四组复验](fresh10/README.md)包含冻结模型在新火场的结果，每个种子使用 3 条通信流。',
      '- [复核规划指令后的四组对比](fresh10_reviewed/README.md)在同一批 10 个种子上检验修改后的大脑指令，附逐条初稿、终稿和改派实例。',
      '- [100 个种子的扩展实验](hundred_natural/)收录原 50 个、后续复核的 10 个及新增 40 个火场。该实验的查表验证器在固定的 100 个种子上拟合。',
      '- [新增 40 个火场的逐条指令复核](new40_planner_revision_v2/README.md)保留原 PPO 对照、修订后的配对复跑、人员执行记录和逐条审阅理由。',
      '- [新增 40 个火场的火线复核总表](new40_planner_revision_v3/README.md)并列纯 RL 以及原版、首轮复核和火线复核三个纯 PPO 版本，附逐火场与逐通信流差值。',
      '- [2026-12-03 论文冻结数据包](archives/2026-12-03_100seeds_paper.zip)保存 100 个种子的四组总表、1,200 局原始轨迹、样本内验证器和全部训练候选记录。',
      '- [火线复核后的验证器与最新 100 种子总表](front40_validator_v1/README.md)收录新增 40 个种子的样本内训练分叉、冻结配对复跑及四种方法的累计对比。',
      '- main_summary、main_paired_seeds、main_episodes 和 main_steps 分别保存总体、逐种子、逐局和逐步数据。逐局表的 source 指向原始轨迹和指令日志。',
      '- fixed_band 文件保存五档当前实际覆盖量和已完成逐局数据。纯 RL 与通信无关，五档引用同一轨迹。其它组部分缺失。',
      '- small_panel 文件保存各版配对预实验、覆盖量和均值。independent_v7 为八种子校准，confirmation 为四种子独立确认。旧面板重放与新种子验证按 panel 栏区分。不同面板和版本可复用同一轨迹，不能直接合并样本量。',
      '- in_sample_all_trials.csv 包括全部候选及其原始收益。in_sample_paired_episodes.csv 和 in_sample_paired_seeds.csv 是最终配对复跑。带 paused 或 PAUSE_STATUS 的文件仅记录上次暂停时的中间进度。',
      '- historical_matched_ppo2 保存原四组总体、逐种子、逐局和逐步表。旧版验证器终局过火 519.25 格，独立于本次固定样本调优报告。',
      '- prior_gate 文件是更早的门控对照原表，按原实验口径使用。','',
      '在仓库根目录运行 PYTHONPATH=. RETURN_GATE_PLANNER=sol .venv/bin/python data/paper_experiments/build.py 可再生成。'])
    (OUT/'README.md').write_text('\n'.join(md)+'\n')
    print('\n'.join(md[:13]))


if __name__=='__main__':
    main()
