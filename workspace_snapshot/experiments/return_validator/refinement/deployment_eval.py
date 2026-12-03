"""Freeze the selective crew-deployment policy and score its small paired verification panel."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from . import deployment_value as model, geometry, unseen_opening, repeated_plan, precision_cases
from . import small, primary, rare_events, precision_eval, precision_option
from .runtime import ROOT, read, atomic, digest
from .. import engine, common, report

OUT = model.STORE
PANEL = 'selective_v10_fresh'
REG = OUT/'registration.json'
CK = ROOT/'models'/f'{model.VERSION}.npz'


def register():
    OUT.mkdir(exist_ok=True)
    spec=dict(wildfires=list(model.FRESH), profiles=list(small.PROFILES), repeats=[0,1], steps=600,
              candidates=[model.VERSION], baseline='frozen PPO, adopts each successful return',
              planned_before_opening=True, seeds_never_replaced=True, maximum_vetoes_per_episode=1,
              preferred_signal='Count interventions among deliveries, strict wins among ALL interventions, mean and median benefit among winning episodes, maximum saving and maximum harm.',
              secondary_safety='Nonworse in at least 95% of seed by profile averages over the two streams; lower overall mean terminal burn.',
              stability_before_scaling='Also require strictly beneficial interventions in at least two distinct fresh wildfire worlds and more beneficial than harmful veto episodes. One new win cannot establish cross-world stability.',
              baseline_gate=common.GATE_SHA,formal_worlds=list(common.SEEDS),
              training_cases='Original matched wildfire training blocks + 24 new disjoint training worlds. The 184273xx ten withheld mission decisions are diagnostic only.',
              training_criterion='A new option must have grouped out-of-fold support in >=3 consistently beneficial worlds, a world-balanced strict help fraction >=.75 and a minimum world mean gain >= -25.',
              policy_fit='Select the smallest supported positive value margin that maximizes world-balanced out-of-fold correctness after penalizing losses and sparse support. Compare estimated conditional terminal reward and loss to local outcomes in four different training worlds.')
    if REG.exists():
        assert spec==read(REG)
    else:
        atomic(REG,spec)


def freeze():
    register()
    meta=read(CK.with_suffix('.json'))
    assert meta['sha256']==digest(CK)
    modules=(model,model.air_contrast,geometry,unseen_opening,repeated_plan,precision_cases,precision_option,
             precision_option.value,precision_option.arrival_shift,engine,small)
    repo=ROOT.parents[1]
    files=[Path(m.__file__) for m in modules]+[CK,model.PARENT,precision_option.PARENT]
    doc=dict(candidate=model.VERSION,checkpoint=digest(CK),registration=digest(REG),gate=common.GATE_SHA,
             dependencies={str(f.relative_to(repo)):digest(f) for f in files},registration_file=str(REG))
    manifest=OUT/'frozen.json'
    if manifest.exists():
        assert doc==read(manifest)
    else:
        atomic(manifest,doc)
    return meta['has_new_option']


def stats(panel,seeds,repeats,*,version=model.VERSION,out=OUT,checkpoint=CK):
    small.PANELS[panel]=(seeds,repeats)
    try:
        summary=small.score(panel,version)
    finally:
        del small.PANELS[panel]
    details=summary['details']
    burns=primary.evaluate_summary(summary)
    rows=[]
    for s in seeds:
        for b in small.PROFILES:
            for r in repeats:
                folder=ROOT/panel
                entry=rare_events.paired_run(folder/f'{s}_{b}_{r}_accept',folder/f'{s}_{b}_{r}_{version}')
                decisions=read(folder/f'{s}_{b}_{r}_{version}/decisions.json')
                event=next((z for z in decisions if z.get('accept')==0),{})
                entry['trigger']=event.get('source')
                rows.append(entry)
    m=rare_events.metrics(rows)
    beneficial_worlds={r['seed'] for r in rows if r['saved']>0}
    passed=burns['passed'] and len(beneficial_worlds)>=2 and m['beneficial_veto']>m['harmful_veto']
    by_band=[dict(band=b,primary=primary.measure(z['delta'] for z in details if z['band']==b),
                  interventions=rare_events.metrics([z for z in rows if z['band']==b])) for b in small.PROFILES]
    result=dict(checkpoint=digest(checkpoint),gate=common.GATE_SHA,primary=burns,interventions=m,profiles=by_band,
                largest_save=m['largest_save'],largest_harm=m['largest_harm'],beneficial_worlds=sorted(beneficial_worlds),
                stable=passed)
    report.write_csv(out/f'{panel}_episodes.csv',rows)
    report.write_csv(out/f'{panel}_seed_pairs.csv',details)
    atomic(out/f'{panel}.json',result)
    labels=['自然','0–9','10–19','20–29','30–39','40–50']
    lines=['# 选择性否决的独立小样本验证','',
           f"每局 600 步。{len(seeds)} 个场景分别覆盖自然延迟和五个固定档，每档每个种子使用 {len(repeats)} 条配对随机流。冻结 PPO 和两组的大模型规划流程一致。否决后使用本地 RL 20 步或运行至本局结束。",'',
           rare_events.text_line(m),'',f"以每个种子和延迟档为单位，对重复流取均值。不劣 {burns['nonworse']}/{burns['pairs']}，严格胜/平/负为 {burns['wins']}/{burns['ties']}/{burns['losses']}，每对平均少烧 {-burns['mean_delta']:.2f} 格。",'',
           '| 时延 | 不劣配对 | 否决数 / 成功回令 | 出手后胜 / 平 / 负 | 胜局平均少烧 | 最大少烧 | 最大多烧 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for label,z in zip(labels,by_band):
        q=z['interventions'];p=z['primary']; avg=q['mean_saved_in_wins']
        lines.append(f"| {label} | {p['nonworse']}/{p['pairs']} | {q['vetoes']}/{q['successful_returns']} | {q['beneficial_veto']}/{q['neutral_veto']}/{q['harmful_veto']} | {avg if avg is not None else '—'} | {(q['largest_save'] or {}).get('saved','—')} | {-q['largest_harm']['saved'] if q['largest_harm'] else 0} |")
    (out/f'{panel}.md').write_text('\n'.join(lines)+'\n')
    print(panel, burns, rare_events.text_line(m), 'stable=',passed,flush=True)
    return result


def run():
    if not freeze():
        print('No new option passed grouped development evidence. Saved trained weights; no duplicate independent experiment.',flush=True)
        return
    tasks=[(PANEL,s,b,r,a) for s in model.FRESH for b in small.PROFILES for r in (0,1) for a in ('accept',model.VERSION)]
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(small.rollout,tasks))
    stats(PANEL,model.FRESH,(0,1))


if __name__=='__main__':
    if sys.argv[1]=='register':
        register()
    else:
        run()
