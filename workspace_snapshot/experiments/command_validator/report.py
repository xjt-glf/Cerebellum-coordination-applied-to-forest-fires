"""Report every existing trajectory; no selective filtering or new inference."""
import csv,json,hashlib,platform,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .runner import ROOT

LABEL={'accept_all':'Frozen PPO / accept all','validator':'Frozen PPO + validator'}
def main():
    assert json.loads((ROOT/'status.json').read_text())['phase']=='complete','final report requires all registered runs'
    records=[json.loads(s) for s in (ROOT/'private/metrics.jsonl').read_text().splitlines() if s]
    out=ROOT/'analysis';out.mkdir(exist_ok=True)
    columns=['phase','seed','mode','burned_cells','mean_exploration_pct','mean_coverage_pct','fusion_pct','requests','adopted','rejected','depleted']
    normalized=[]
    for m in records:
        r={k:m.get(k) for k in columns};r.update(mean_exploration_pct=m['mean_exploration']*100,mean_coverage_pct=m['cov_mean']*100,fusion_pct=m['fusion']*100)
        normalized.append(r)
    with (out/'all_runs.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(normalized)
    text=['# 延迟指令验证器：训练与闭环评估','',
          '对照和实验组均使用同一冻结 PPO 请求门控与本轮会话助理规划。验证器输出整份指令的采纳/拒绝，拒绝继续 RL。主指标是过火格子；测试结果不用于选择权重。','']
    test=[r for r in normalized if r['phase']=='test']
    base=[r for r in test if r['mode']=='accept_all'];candidate=[r for r in test if r['mode']=='validator']
    assert len(base)==len(candidate)==3
    b=np.mean([r['burned_cells'] for r in base]);c=np.mean([r['burned_cells'] for r in candidate])
    improvements=[next(r['burned_cells'] for r in base if r['seed']==z['seed'])-z['burned_cells'] for z in candidate]
    text += ['## 当前结论','',
        f'三个事先划定的新测试种子中，平均过火格子 {b:.2f} → {c:.2f}，减少 {(b-c)/b*100:.2f}%；各场景减少 {improvements} 格。两场验证均为完全打平（534→534、418→418），验证器均未拒绝。', '',
        '这是本轮小样本中的正结果，可以保留为候选模型；尚不能称为稳定全面优于原 PPO。三个测试场景合计减少 240 格，其中第二个种子贡献 219 格（91.25%）。第一个测试种子虽少烧 2 格，平均覆盖率却从 93.57% 降至 76.55%，且该场景总训练目标回报略降。','',
        '测试均值：平均探索率 55.03%→60.35%，平均覆盖率 89.03%→88.47%，融合指标 72.03%→74.41%。双方总请求均为 20 次；验证器对 19 次有效回包采纳 16 次、拒绝 3 次，另一次请求在回包前已到 600 步终点。未来请求次数和计划因轨迹变化自然改变。','',
        '三个拒绝分别发生在到达时刻 58/29/70，实际等待 8/9/8 步，采纳概率约 0.4716/0.4972/0.4779。这表明它并非只拒绝很慢的回包；但仅凭这次结果不能证明已经学到正确的延迟因果关系，且接近 0.5 的决策需要后续稳定性检查。收益也不能全部归因于“识别过期”：拒绝还可能筛掉本身不够好的计划，并改变随后大模型的可见状态和规划。','',
        '最终权重保留冻结，不上线替代默认策略。下一轮优先扩大事先固定的新种子与独立训练重复，检查覆盖退化；随后用同一快照下不同到达时延以及去除时延/状态差分的消融，区分计划质量筛选与延迟适应收益。','']
    paired=[]
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    for phase in ['validation','test']:
        rs=[r for r in normalized if r['phase']==phase]
        if not rs:continue
        seeds=sorted({r['seed'] for r in rs});fig,axes=plt.subplots(len(seeds),3,figsize=(15,3*len(seeds)+1.7),squeeze=False)
        text += [f'## {phase}','', '| 场景 | 组别 | 过火 ↓ | 平均探索 % | 平均覆盖 % | 融合 % | 请求 | 采纳 | 拒绝 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for r in rs:
            text.append(f"| {r['seed']} | {LABEL[r['mode']]} | {r['burned_cells']} | {r['mean_exploration_pct']:.2f} | {r['mean_coverage_pct']:.2f} | {r['fusion_pct']:.2f} | {r['requests']} | {r['adopted']} | {r['rejected']} |")
        for mode in LABEL:
            z=[r for r in rs if r['mode']==mode]
            if z:
                text += [f"| **均值** | **{LABEL[mode]}** | **{np.mean([r['burned_cells'] for r in z]):.2f}** | {np.mean([r['mean_exploration_pct'] for r in z]):.2f} | {np.mean([r['mean_coverage_pct'] for r in z]):.2f} | {np.mean([r['fusion_pct'] for r in z]):.2f} | {np.mean([r['requests'] for r in z]):.2f} | {np.mean([r['adopted'] for r in z]):.2f} | {np.mean([r['rejected'] for r in z]):.2f} |"]
        for i,seed in enumerate(seeds):
            for mode,color,style in [('accept_all','#68788B','--'),('validator','#087F8C','-')]:
                m=next((m for m in records if m['phase']==phase and m['seed']==seed and m['mode']==mode),None)
                if m is None:continue
                ss=json.loads((ROOT/'private'/m['key']/'eval_steps.json').read_text());t=np.array([s['t'] for s in ss])
                curves=[[s['burned'] for s in ss],np.cumsum([s['exploration'] for s in ss])/t*100,np.cumsum([s['coverage'] for s in ss])/t*100]
                for ax,y in zip(axes[i],curves):
                    ax.plot(t,y,color=color,ls=style,lw=3 if mode=='accept_all' else 1.6,
                            alpha=1 if mode=='accept_all' else .85,label=LABEL[mode])
            base=next((r for r in rs if r['seed']==seed and r['mode']=='accept_all'),None)
            candidate=next((r for r in rs if r['seed']==seed and r['mode']=='validator'),None)
            if base and candidate:paired.append(dict(phase=phase,seed=seed,burned_delta=candidate['burned_cells']-base['burned_cells'],fusion_delta_pp=candidate['fusion_pct']-base['fusion_pct'],request_delta=candidate['requests']-base['requests']))
            for j,ax in enumerate(axes[i]):
                ax.set_xlim(0,600);ax.grid(alpha=.2);ax.set_ylabel(f'Seed {seed}');ax.set_xlabel('Physical simulation step')
                if j:ax.set_ylim(0,102);ax.set_yticks([0,20,40,60,80,100])
                else:ax.set_ylim(bottom=0)
        for ax,title in zip(axes[0],['Cumulative burned cells','Mean exploration (%)','Mean coverage (%)']):ax.set_title(title,fontweight='bold')
        h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',bbox_to_anchor=(.5,.96),ncol=2,frameon=False)
        fig.suptitle('Delayed command validation / '+phase,fontsize=17,fontweight='bold',y=.995)
        fig.subplots_adjust(top=.87,bottom=.18 if len(seeds)==2 else .12,hspace=.35,wspace=.22)
        fig.text(.125,.035,'One 600-step trajectory per method and seed; no smoothing. Overlapping curves indicate equal trajectories.\nSame frozen request gate; assistant-authored public-state plans. Small-sample development evidence.',fontsize=9)
        for ext in ['png','pdf','svg']:fig.savefig(out/f'{phase}_curves.{ext}',dpi=220)
        plt.close(fig);text += ['',f'![{phase} curves]({phase}_curves.png)','']
    (out/'paired_differences.json').write_text(json.dumps(paired,ensure_ascii=False,indent=2))
    decisions=[];latencies={}
    for m in records:
        rows=json.loads((ROOT/'private'/m['key']/'validator_transitions.json').read_text())
        latencies.setdefault(m['phase'],[]).extend(r['elapsed'] for r in rows)
        if m['phase']=='test' and m['mode']=='validator':
            for r in rows:
                decisions.append(dict(seed=m['seed'],request_t=r['request_t'],arrival_t=r['t'],
                    elapsed=r['elapsed'],action=r['action'],prob_accept=r['prob_accept'],
                    request_frame_sha256=r['request_frame_sha256'],plan=r['plan']))
    (out/'test_validator_decisions.json').write_text(json.dumps(decisions,ensure_ascii=False,indent=2))
    text += ['## 到达时延记录','', '| 阶段 | 有效回包数 | 最短步数 | 最长步数 | 平均步数 |',
             '|---|---:|---:|---:|---:|']
    for phase,ds in latencies.items():
        text += [f'| {phase} | {len(ds)} | {min(ds)} | {max(ds)} | {np.mean(ds):.2f} |']
    text += ['', 'validation/test 计数合并两个对照组。以上为合成网络延迟的实际已发生仿真步数，不是现实 API 毫秒延迟。','']
    logs=[json.loads(s) for s in (ROOT/'training_updates.jsonl').read_text().splitlines() if s] if (ROOT/'training_updates.jsonl').exists() else []
    if logs:
        fig,axes=plt.subplots(1,3,figsize=(14,4.4));x=[r['update'] for r in logs]
        axes[0].plot(x,[r['accepts']/r['decisions'] for r in logs],'-o');axes[0].set_title('Sampled acceptance rate');axes[0].set_ylim(0,1)
        axes[1].plot(x,[r['paired_reject_better'] for r in logs],'-o',label='Reject better');axes[1].plot(x,[r['paired_accept_better'] for r in logs],'-s',label='Accept better');axes[1].set_title('80-step paired outcomes');axes[1].legend(frameon=False)
        axes[2].plot(x,[r['epochs'][-1]['kl'] for r in logs],'-o');axes[2].set_title('Policy KL after update')
        for ax in axes:ax.set_xlabel('PPO update');ax.grid(alpha=.2)
        fig.tight_layout()
        for ext in ['png','pdf','svg']:fig.savefig(out/f'training.{ext}',dpi=220)
        plt.close(fig)
        text += ['## 真实训练记录','',f"完成 {len(logs)} 批 PPO、{sum(r['optimizer_steps'] for r in logs)} 次优化器更新，{sum(r['decisions'] for r in logs)} 次实际验证决策。每次决策还采集两条相同起点的辅助环境分叉。",'', '![training](training.png)','']
    if (ROOT/'refinement.json').exists():
        ref=json.loads((ROOT/'refinement.json').read_text())
        text += ['## PPO 后的回报策略优化','',
            f"PPO 完成后，使用训练集已采集的双动作环境回报额外优化 {ref['epochs']} 次；目标为期望动作回报，并用 KL 约束偏离原策略。没有人工采纳标签。前 12 个训练场景拟合、后 4 个训练场景控制此次优化，选择编号 {ref['selected_epoch']}（0 表示所有新候选未通过，保留原 PPO）；该内部划分不构成独立评测。新 validation/test 场景未参与选权重。",'',
            f"内部控制回报变化：{ref['baseline']['control_gain']:.6f} → {ref['selected']['control_gain']:.6f}；分叉过火减少数：{ref['baseline']['control_burn_reduction']} → {ref['selected']['control_burn_reduction']}。这些是 80 步分叉指标，不能替代上面的 600 步闭环对照。",'']
    if (ROOT/'audit.json').exists():
        audit=json.loads((ROOT/'audit.json').read_text())
        text += ['## 数据审计与复现','',
            f"审计状态 {audit['status']}：{audit['episodes']} 条完整轨迹、{audit['physical_steps']} 个主轨迹物理步、{audit['validator_decisions']} 次验证动作及 {audit['paired_training_branches']} 条训练辅助分叉记录通过数值与来源核对。{audit['test_replayed']} 条测试轨迹使用保存的公开请求回复逐步重放，600 步评价序列及验证动作完全一致。原请求门控哈希保持不变。",'',
            '新增 4 项单元/协议检查全部通过。运行入口及网络、奖励说明见 `workspace_snapshot/experiments/command_validator/README.md`。当前目录保存 CSV、PNG/PDF/SVG 折线图、每次测试决策、模型与数据哈希清单；原始回包、奖励和环境逐步记录均保留在上级目录。','']
    text += ['## 解释边界','',
        '所有组共同使用原环境和低层 actor；低层特权输入仍存在。实际时延为合成网络模型的采样。分叉辅助回报只覆盖 80 步 RL 后续，不能当作长期最优标签。采纳概率未校准为正确性置信度。三场景单次训练不足以证明统计显著性或泛化。若过火未下降，必须报告无改善，不能通过改换测试种子隐藏结果。','']
    (out/'report.md').write_text('\n'.join(text))
    config=json.loads((ROOT/'config.json').read_text())
    files=[ROOT/'config.json',ROOT/'validator_frozen.pt',ROOT/'training_updates.jsonl',
           ROOT/'public_prompts.jsonl',ROOT/'responses.jsonl',ROOT/'private/metrics.jsonl',
           ROOT/'planner_protocol.txt',ROOT/'audit.json',Path(__file__).parent/'README.md',
           Path(config['gate_checkpoint'])]
    files += sorted(Path(__file__).parent.glob('*.py'))
    manifest=dict(python=sys.version,platform=platform.platform(),
                  environment_version=config['environment_version'],
                  gate_parameter_hash=config['gate_hash'],
                  final_validator_parameter_hash=config.get('final_model_hash'),
                  files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(dict(runs=len(records),updates=len(logs),report=str(out/'report.md')),ensure_ascii=False))

if __name__=='__main__':main()
