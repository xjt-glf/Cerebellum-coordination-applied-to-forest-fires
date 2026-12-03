"""All-seed tables and scientific line figures, with no outcome filtering."""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .baseline_suite import ROOT, SEEDS, MODES, jsonl

LABELS = dict(rl='RL',h3='H3',llm_old='Always LLM / keep old',gate_validator='PPO gate + verifier')
COLORS = ['#4878b6','#e49c39','#8764a6','#2a9179']
STYLES = ['--',':','-.','-']


def csv_out(path, rows):
    with path.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    audit = json.loads((ROOT/'audit.json').read_text()); assert audit['passed']
    out = ROOT/'analysis'; out.mkdir(exist_ok=True)
    rows = jsonl(ROOT/'private/metrics.jsonl')
    by = {(r['seed'],r['mode']):r for r in rows}
    assert len(by)==len(rows)==40
    fields = ['seed','mode','burned_cells','mean_exploration','cov_mean','fusion','requests',
              'adopted','rejected','task_return']
    csv_out(out/'all_results.csv',[{k:by[s,m][k] for k in fields} for s in SEEDS for m in MODES])
    request_rows = []
    for s in SEEDS:
        assert len({by[s,m]['initial_burn'] for m in MODES}) == 1
        for m in MODES:
            requests = json.loads((ROOT/'private'/by[s,m]['key']/'requests.json').read_text())
            assert len(requests) == by[s,m]['requests']
            for q in requests:
                request_rows.append(dict(seed=s,mode=m,ticket=q['ticket'],snapshot_t=q['snapshot_t'],
                    predicted_mean=q['prediction']['mean'],predicted_p90=q['prediction']['p90'],
                    sampled_delay=q['private_sample']['delay'],actual_wait=q['wait'],
                    status=q['status'],valid_return=q['accepted'],
                    validator_action=q.get('validator_action',''),
                    adopted=q.get('adopted',q['accepted'])))
    csv_out(out/'request_details.csv',request_rows)
    comparisons = []
    for s in SEEDS:
        b = {m:by[s,m]['burned_cells'] for m in MODES}
        comparisons.append(dict(seed=s,**b,
            delta_vs_rl=b['gate_validator']-b['rl'],delta_vs_h3=b['gate_validator']-b['h3'],
            delta_vs_always_llm=b['gate_validator']-b['llm_old'],
            strict_win_all=all(b['gate_validator']<b[m] for m in MODES[:-1])))
    csv_out(out/'per_seed_comparison.csv',comparisons)
    stats = []
    for m in MODES:
        r = dict(mode=m,n=10)
        for k in fields[2:]:
            values = [by[s,m][k] for s in SEEDS]
            r[k+'_mean']=float(np.mean(values)); r[k+'_sd']=float(np.std(values,ddof=1))
        stats.append(r)
    csv_out(out/'summary.csv',stats)
    rng = np.random.default_rng(20261116)
    samples = rng.integers(0,10,size=(20000,10))
    paired = []
    for m in MODES[:-1]:
        delta=np.array([by[s,'gate_validator']['burned_cells']-by[s,m]['burned_cells'] for s in SEEDS])
        lo,hi=np.quantile(delta[samples].mean(1),[.025,.975])
        paired.append(dict(baseline=m,n=10,mean_delta=float(delta.mean()),median_delta=float(np.median(delta)),
            bootstrap95_low=float(lo),bootstrap95_high=float(hi),wins=int((delta<0).sum()),
            ties=int((delta==0).sum()),losses=int((delta>0).sum())))
    csv_out(out/'paired_differences.csv',paired)
    winners=[r['seed'] for r in comparisons if r['strict_win_all']]
    (out/'successful_cases.json').write_text(json.dumps(dict(
        definition='Post-hoc descriptive cases only; all 10 seeds remain in main analysis',
        denominator=10,seeds=winners,success_rate=len(winners)/10),indent=2))
    curves={}
    long=[]
    for s in SEEDS:
        for m in MODES:
            steps=json.loads((ROOT/'private'/by[s,m]['key']/'eval_steps.json').read_text())
            assert len(steps)==600
            arr=np.array([[v['burned'],v['exploration']*100,v['coverage']*100] for v in steps])
            arr[:,1:]=np.cumsum(arr[:,1:],axis=0)/np.arange(1,601)[:,None]
            curves[s,m]=arr
            for i,v in enumerate(arr):
                long.append(dict(seed=s,mode=m,step=i+1,burned_cells=int(v[0]),
                    mean_exploration_pct=float(v[1]),mean_coverage_pct=float(v[2])))
    csv_out(out/'curves.csv',long)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
        'axes.spines.right':False,'axes.titleweight':'bold','savefig.dpi':180})
    titles=['Burned cells','Cumulative mean exploration (%)','Cumulative mean coverage (%)']
    x=np.arange(1,601)
    for page in range(2):
        fig,axes=plt.subplots(5,3,figsize=(16,17),sharex=True)
        for ri,s in enumerate(SEEDS[page*5:(page+1)*5]):
            for col in range(3):
                ax=axes[ri,col]
                for j,m in enumerate(MODES):
                    ax.plot(x,curves[s,m][:,col],color=COLORS[j],ls=STYLES[j],lw=1.7,label=LABELS[m])
                ax.grid(alpha=.18); ax.set_xlim(0,600)
                if col: ax.set_ylim(0,100)
                else: ax.set_ylim(bottom=0)
                if ri==0: ax.set_title(titles[col],pad=12)
                if col==0: ax.set_ylabel(f'Seed {s}\nCells')
                if ri==4: ax.set_xlabel('Physical step')
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',ncol=4,bbox_to_anchor=(.5,.965),frameon=False)
        fig.suptitle(f'Four-arm evaluation · predeclared seeds {page*5+1}–{page*5+5} of 10',y=.993,fontsize=18)
        fig.text(.5,.012,'All runs retained · 600 physical steps · rates are means over steps 1…t · lower burned cells is better',ha='center',fontsize=10)
        fig.tight_layout(rect=(0,.025,1,.945))
        for ext in ['png','pdf']:
            fig.savefig(out/f'curves_seeds_{page*5+1:02d}_{page*5+5:02d}.{ext}')
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(16,4.6))
    for col,ax in enumerate(axes):
        for j,m in enumerate(MODES):
            a=np.stack([curves[s,m][:,col] for s in SEEDS])
            mean=a.mean(0); se=a.std(0,ddof=1)/math.sqrt(10)
            ax.plot(x,mean,color=COLORS[j],ls=STYLES[j],label=LABELS[m],lw=2)
            ax.fill_between(x,mean-se,mean+se,color=COLORS[j],alpha=.10,linewidth=0)
        ax.set_title(titles[col]); ax.set_xlabel('Physical step');ax.grid(alpha=.18);ax.set_xlim(0,600)
        if col:ax.set_ylim(0,100)
        else:ax.set_ylim(bottom=0)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=4,bbox_to_anchor=(.5,.95),frameon=False)
    fig.suptitle('All 10 seeds · mean trajectory ± one standard error',y=1.02,fontsize=16)
    fig.tight_layout(rect=(0,0,1,.89))
    for ext in ['png','pdf']:fig.savefig(out/f'mean_curves.{ext}',bbox_inches='tight')
    plt.close(fig)
    lines=['# 四组基线与门控＋验证器：预先固定的十种子实验','',
        f'共 10 个新种子、40 条轨迹，每条 600 步。全部保留。门控＋验证器严格少于其他三组的种子为 **{len(winners)}/10**。',
        '','以下是完整过火格子结果；成功案例仅是这批结果的描述性子集，不用于替代主表。','',
        '| Seed | RL | H3 | Always LLM / keep old | PPO gate + verifier | Strict win |',
        '|---|---:|---:|---:|---:|:---:|']
    for r in comparisons:
        lines.append('| '+ ' | '.join([str(r['seed'])]+[str(r[m]) for m in MODES]+['Yes' if r['strict_win_all'] else 'No'])+' |')
    lines+=['','| Group | Burned cells | Mean exploration | Mean coverage | Fusion | Requests |',
            '|---|---:|---:|---:|---:|---:|']
    for r in stats:
        lines.append(f"| {LABELS[r['mode']]} | {r['burned_cells_mean']:.1f} | {100*r['mean_exploration_mean']:.2f}% | {100*r['cov_mean_mean']:.2f}% | {100*r['fusion_mean']:.2f}% | {r['requests_mean']:.1f} |")
    lines+=['','| Comparator | Paired burned-cell difference (ours − baseline) | Descriptive bootstrap 95% CI | Wins/ties/losses |',
            '|---|---:|---:|:---:|']
    for r in paired:
        lines.append(f"| {LABELS[r['baseline']]} | {r['mean_delta']:+.1f} | [{r['bootstrap95_low']:+.1f}, {r['bootstrap95_high']:+.1f}] | {r['wins']}/{r['ties']}/{r['losses']} |")
    lines+=['','负差值表示我们的方法过火更少。区间采用种子内配对、20,000 次重采样；样本只有十个，不代表跨环境普遍优势。',
        '','![Mean trajectories](mean_curves.png)','',
        '## 结果解读','',
        '本轮未达到十个种子都同时优于三条基线的预期。对纯 RL 为 10 胜，对 H3 为 9 胜 1 负，对持续请求大模型为 2 胜 8 负。',
        '平均过火格子：我们的方法 529.5，纯 RL 572.5，H3 578.3，持续请求大模型 496.3。相对前两者分别减少 7.51% 和 8.44%，相对持续请求大模型增加 6.69%。',
        '平均请求次数从持续请求组的 18.8 次降为 5.5 次，减少 70.74%。这批结果体现了效果与请求成本的权衡，不能表述为过火指标全面胜出。',
        '严格同时胜出的两个描述性案例是 19030002 和 19030005；后者仅比 H3 少烧 1 格，不能据此声称稳健优势。完整十种子主表保留不变。',
        '验证器在 53 个有效返回中采纳 51 次、拒绝 2 次。本轮没有“纯 PPO 门控、无验证器”消融组，不能单独识别验证器的因果增益。',
        '','上述是本批冻结模型和人工在线规划条件下的描述性结论；不能外推到其他大模型、真实 API 时延或全部场景。',
        '',
        '## 协议与范围','',
        '- 种子 19030000–19030009 在任何本轮仿真运行前固定，没有按结果替换种子。',
        '- 四组使用同一冻结环境、低层 actor、任务分配 RL、初始种子和可变延迟模型，均完整运行 600 步。',
        '- 持续请求组：保留有效旧任务；首次等待及已完成/失效任务使用 RL 兜底。返回合法指令执行 20 步后立即再请求。',
        '- 我们的方法：原冻结 PPO 门控选择本地 RL 或请求；等待时用 RL；原冻结验证器整包采纳/拒绝返回指令。未重新训练或调阈值。',
        '- 两个大模型组均由同一助手阅读请求时公开快照、提供完整无人机和人员计划。显示最早未处理时刻；同公开哈希复用同计划。',
        '- 延迟来自冻结的合成距离/队列/服务状态模型，不是真实大模型 API 的计时测量；助手写计划的墙钟耗时不作为仿真延迟。真实 API 部署效果仍需另行验证。',
        '- 过火格子为第 600 步环境累计过火计数；探索率与覆盖率为 600 个物理步的算术平均；融合指标 = 0.5×平均探索率 + 0.5×平均覆盖率。',
        '- 旧计划组的 RL 兜底规则沿用既有协议；探索/巡火别名保持不变。',
        '- 限制：门控在周期边界而非每物理步动作；单个训练初始化、单个助手参与实现和规划；旧低层 actor 的真值衍生输入未改变；共同初始 RNG 并非动作无关的外生随机事件带。不能声称整条系统完全无真值输入。',
        '','## 可复核产物','',
        '- `../config.json`：事前种子、协议、冻结权重哈希。',
        '- `../public_prompts.jsonl` 与 `../responses.jsonl`：公开请求快照、明确人工计划及哈希。',
        '- `../private/metrics.jsonl`、各轨迹 `eval_steps.json`：原始终值和逐步记录；`curves.csv` 为图表实际输入。',
        '- `all_results.csv`、`per_seed_comparison.csv`、`summary.csv`、`paired_differences.csv`：完整表格。',
        '- `request_details.csv`：全部 243 次请求的预测时延、抽样时延、实际等待、有效返回与采纳记录；仅在所有规划结束后导出。',
        '- `successful_cases.json`：标明分母为 10 的描述性成功案例，未剔除其他种子。',
        f"- `../audit.json`：{audit['replayed']} 条完整确定性重放，{audit['physical_steps']} 个物理步完全匹配；独立重算平均指标，权重未变化。",
        '- `../policy_source_manifest.json`：既有门控、验证器和时序实现的代码哈希；最终审计验证这些文件未改变。',
        '','## 复现','',
        '```bash',
        '.venv/bin/python -m workspace_snapshot.experiments.command_validator.baseline_suite --replay',
        '.venv/bin/python -m workspace_snapshot.experiments.command_validator.report_baseline_suite',
        '```','']
    (out/'README.md').write_text('\n'.join(lines))
    print(json.dumps(dict(seeds=SEEDS,successful_cases=winners,summary=stats,paired=paired),ensure_ascii=False))


if __name__=='__main__':main()
