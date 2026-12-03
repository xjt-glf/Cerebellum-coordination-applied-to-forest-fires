"""Report the complete five-seed comparison without selecting favorable scenes."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .followup import ROOT,ORIGINAL,CHECKPOINT,SEEDS,MODES

LABEL={'accept_all':'PPO gate / accept all','validator':'PPO gate + trained verifier','assistant':'PPO gate + assistant verifier'}
COLOR={'accept_all':'#7A8796','validator':'#247BA0','assistant':'#D57A32'}

def main():
    assert json.loads((ROOT/'status.json').read_text())['phase']=='complete'
    rows=[json.loads(s) for s in (ROOT/'private/metrics.jsonl').read_text().splitlines()]
    assert len(rows)==15 and {(r['seed'],r['mode']) for r in rows}=={(s,m) for s in SEEDS for m in MODES}
    rows.sort(key=lambda r:(r['seed'],MODES.index(r['mode'])))
    out=ROOT/'analysis';out.mkdir(exist_ok=True)
    cols=['seed','mode','burned_cells','mean_exploration','cov_mean','fusion','requests','adopted','rejected','depleted','task_return']
    with (out/'all_runs.csv').open('w') as h:
        w=csv.DictWriter(h,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(rows)
    means={m:{k:float(np.mean([r[k] for r in rows if r['mode']==m])) for k in cols[2:]} for m in MODES}
    paired=[]
    for s in SEEDS:
        r={r['mode']:r for r in rows if r['seed']==s};b=r['accept_all']['burned_cells'];v=r['validator']['burned_cells'];a=r['assistant']['burned_cells']
        paired.append(dict(seed=s,accept_all=b,validator=v,assistant=a,trained_reduction=b-v,assistant_reduction=b-a,strict_target_order=a<v<b))
    (out/'summary.json').write_text(json.dumps(dict(means=means,paired=paired),indent=2))
    old=json.loads((ROOT/'previous_exclusion.json').read_text())
    b=means['accept_all']['burned_cells'];v=means['validator']['burned_cells'];a=means['assistant']['burned_cells']
    strict=a<v<b
    text=['# 指令验证器：五个新种子的三组对照','',
        f'五个预先固定的新种子全部完成，每组 600 步。平均累计过火：原 PPO 全采纳 {b:.2f}，训练验证器 {v:.2f}，会话助理验证器 {a:.2f}。', '',
        f'“助理验证器 < 训练验证器 < 原 PPO”的均值严格排序：**{"达到" if strict else "未达到"}**。逐场达到该严格排序的数量：{sum(p["strict_target_order"] for p in paired)}/5。', '',
        f'相对原 PPO，训练验证器平均过火变化 {v-b:+.2f} 格（{100*(v-b)/b:+.2f}%），助理验证器变化 {a-b:+.2f} 格（{100*(a-b)/b:+.2f}%）。负数表示减少，正数表示增加。', '',
        '## 逐场过火格子','', '| 种子 | 原 PPO | 训练验证器 | 助理验证器 | 达到严格排序 |', '|---|---:|---:|---:|---|']
    for p in paired:text += [f"| {p['seed']} | {p['accept_all']} | {p['validator']} | {p['assistant']} | {'是' if p['strict_target_order'] else '否'} |"]
    text += [f'| **平均** | **{b:.2f}** | **{v:.2f}** | **{a:.2f}** | **{"是" if strict else "否"}** |','',
        '## 全部指标','', '| 种子 | 组别 | 过火 ↓ | 探索 % | 覆盖 % | 融合 % | 请求 | 采纳 | 拒绝 | 耗尽 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        text += [f"| {r['seed']} | {LABEL[r['mode']]} | {r['burned_cells']} | {r['mean_exploration']*100:.2f} | {r['cov_mean']*100:.2f} | {r['fusion']*100:.2f} | {r['requests']} | {r['adopted']} | {r['rejected']} | {r['depleted']} |"]
    for m,z in means.items():
        text += [f"| **均值** | **{LABEL[m]}** | **{z['burned_cells']:.2f}** | {z['mean_exploration']*100:.2f} | {z['cov_mean']*100:.2f} | {z['fusion']*100:.2f} | {z['requests']:.2f} | {z['adopted']:.2f} | {z['rejected']:.2f} | {z['depleted']:.2f} |"]
    text += ['', f'![All five scenes]({out / "five_seed_curves.png"})', '', '## 拒绝行为与结论强度', '']
    behavior = {}
    for mode in ['validator', 'assistant']:
        selected = [r for r in rows if r['mode'] == mode]
        compared = [p['accept_all']-p[mode] for p in paired]
        arrivals = []
        for r in selected:
            arrivals += json.loads((ROOT/'private'/r['key']/'validator_transitions.json').read_text())
        n_rejected = sum(z['action'] == 0 for z in arrivals)
        behavior[mode] = dict(successful_arrivals=len(arrivals), rejections=n_rejected,
            wins=sum(x>0 for x in compared), ties=sum(x==0 for x in compared), losses=sum(x<0 for x in compared))
        z=behavior[mode]
        text += [f"- {LABEL[mode]}：{z['successful_arrivals']} 次成功返回中拒绝 {z['rejections']} 次；相对原 PPO，过火格子 {z['wins']} 胜 / {z['ties']} 平 / {z['losses']} 负。"]
    text += ['',
        '训练验证器的五场净收益全部来自 19023041：少烧 29 格，其余四场与全采纳完全相同。该场只拒绝一次，在请求 t=48、返回 t=57、实际时延 9 步时拒绝；采纳概率为 0.4526。这说明收益并非来自简单地“长延迟全部拒绝”，也说明目前改善过于集中，不能宣称稳定泛化。', '',
        '助理验证器并非性能上界：19023003 多烧 29 格，19023089 少烧 9 格，另外三场过火持平。第一场唯一一次拒绝发生于 t=186，理由是新火情出现、旧探索目标已完成；累计过火第一次分离在 t=241。拒绝后后续状态、请求和规划也会改变，不能把最终 29 格解释为这一次拒绝的独立即时效应。第五场第一次拒绝为 t=313，过火第一次分离为 t=421，同样属于整条闭环的差异。', '',
        '人工判断重视充电完成、观测过时和目标重复，但这些局部理由不保证长期火损更小。整份采纳/拒绝还会把有用的人员指令与过时的 UAV 指令绑定在一起。训练验证器的平均探索率和覆盖率均低于原 PPO，助理的覆盖率也下降；因此本轮不能写成三个指标同时改善，或人工教师必然优于训练模型。', '',
        '本轮只评测，不修改模型或追加挑选种子。后续若继续研究，应单独验证整单拒绝的动作粒度，以及更长时域、固定后续策略的到达状态反事实价值；本轮人工拒绝不能直接当作正确的监督标签。', '',
        '## 旧结果排除说明','',
        f"旧测试种子 19022001 按用户请求从旧主汇总排除。该操作发生于观察结果之后，尚未确认数值错误；原始数据和原报告保留。旧剩余两场平均过火 488.50→478.00，改善 {old['retained_improvement_pct']:.2f}%。新主结论仅依据上面五个新种子，不混入事后选择的旧样本。",'',
        '## 方法与解释边界','',
        '原请求 PPO 和训练验证器全程冻结。三组使用同一环境版本、合成可变延迟、等待期 RL 和到达后的 20 步执行窗口；拒绝保留有效人员任务。助理只能整份采纳或拒绝，不能改写计划或查看未来分叉收益，界面不显示训练验证器概率。相同完整公开快照哈希复用同一份手写计划，事件按最早未解决物理时刻展示。', '',
        '助理同时承担规划与验证，未独立盲化；低层既有特权输入和动作相关随机消耗仍保留。因此结果属于这批场景与该会话规划者的闭环比较。五个种子、一个冻结训练初始化不足以证明稳定泛化或排序保证；采纳概率尚未校准为正确率。过火改善、覆盖变化及探索变化应同时报告，不能只选择有利指标。','']
    if (ROOT/'audit.json').exists():
        audit=json.loads((ROOT/'audit.json').read_text());text += ['## 审计','',f"状态：{audit['status']}。{audit['episodes']} 条轨迹、{audit['physical_steps']} 个物理步；{audit['replayed']} 条轨迹从归档计划及人工验证回答逐步重放一致。两套模型参数哈希未改变，所有预定种子均纳入。",'']
    (out/'report.md').write_text('\n'.join(text))
    (out/'summary.json').write_text(json.dumps(dict(means=means,paired=paired,behavior=behavior,
        strict_mean_order=strict,all_predeclared_seeds_included=True),indent=2))
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(5,3,figsize=(15,16.5))
    for i,s in enumerate(SEEDS):
        for m in MODES:
            r=next(r for r in rows if r['seed']==s and r['mode']==m)
            ss=json.loads((ROOT/'private'/r['key']/'eval_steps.json').read_text());t=np.array([z['t'] for z in ss])
            ys=[[z['burned'] for z in ss],np.cumsum([z['exploration'] for z in ss])/t*100,np.cumsum([z['coverage'] for z in ss])/t*100]
            for ax,y in zip(axes[i],ys):
                ax.plot(t,y,color=COLOR[m],ls={'accept_all':'--','validator':'-','assistant':':'}[m],
                        lw={'accept_all':3,'validator':1.8,'assistant':2.2}[m],label=LABEL[m])
        for j,ax in enumerate(axes[i]):
            ax.set_xlim(0,600);ax.set_xlabel('Physical simulation step');ax.set_ylabel(f'Seed {s}');ax.grid(alpha=.18)
            if j:ax.set_ylim(0,102)
            else:ax.set_ylim(bottom=0)
    for ax,title in zip(axes[0],['Cumulative burned cells','Time-mean exploration (%)','Time-mean coverage (%)']):ax.set_title(title,fontweight='bold')
    h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',bbox_to_anchor=(.5,.973),ncol=3,frameon=False)
    fig.suptitle('Delayed command validation / five unseen seeds',fontsize=17,fontweight='bold',y=.995)
    fig.subplots_adjust(top=.93,bottom=.07,hspace=.45,wspace=.24)
    fig.text(.125,.018,'All predeclared seeds; one 600-step trajectory per arm and seed. No smoothing; overlapping curves indicate equal trajectories.\nFrozen request gate and trained verifier. Assistant plans use public snapshots; assistant verification sees only information available at arrival.',fontsize=9)
    for ext in ['png','pdf','svg']:fig.savefig(out/f'five_seed_curves.{ext}',dpi=200)
    plt.close(fig)
    files=[ROOT/p for p in ['config.json','PROTOCOL.md','previous_exclusion.json','public_prompts.jsonl','responses.jsonl',
                           'public_verifications.jsonl','verification_responses.jsonl','private/metrics.jsonl']]
    files += [CHECKPOINT]+list(Path(__file__).parent.glob('*.py'))
    (out/'manifest.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
    print(json.dumps(dict(report=str(out/'report.md'),means=means,strict_target_order=strict),ensure_ascii=False))

if __name__=='__main__':main()
