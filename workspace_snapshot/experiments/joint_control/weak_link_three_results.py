"""Produce the paired endpoint table, curve and research note for the corrected gate."""
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from . import request_value as rv
from .weak_link_three import OUT
from .request_value_report import report


def main():
    report(three_actions=True)
    rows=list(csv.DictReader((OUT/'comparison.csv').open()))
    summary=json.loads((OUT/'summary.json').read_text())
    fit=json.loads((OUT/'training.json').read_text())
    for s in rv.DEV:
        audits=json.loads((OUT/f'baseline_audit_{s}.json').read_text())
        assert len(audits)==2 and all(r['steps']==600 for r in audits)
    fig,axes=plt.subplots(1,2,figsize=(10.2,3.7),sharey=True,layout='constrained')
    text=['# 三动作门控在不稳定通信下的配对开发实验','','> 历史协议。此表使用 5 步本地窗口和受旧任务保护的 RL，不能验收 20 步三动作门控。修正版训练和评测见 [20 步协议](../../gate20_ppo_20261118/protocol.json)。','',
          '同一火场种子、同一通信过程、600 步。主指标是最终累计过火格子，严格更少计胜，平局单列。'
          '每个种子每个通信条件各跑一次。两种通信条件各有五个种子。','',
          '## 配对结果','','|通信条件|种子|持续调用过火|三动作门控过火|门控减持续|不请求 / 请求等旧计划 / 请求等 RL|','|---|---:|---:|---:|---:|---|']
    for ax,pf,label in zip(axes,['original','bursty'],['Original link','Bursty weak link']):
        v=summary[pf];x=np.arange(5)
        g=[r for r in rows if r['profile']==pf and r['arm']=='gate']
        a=[r for r in rows if r['profile']==pf and r['arm']=='always']
        ax.plot(x,[int(r['burn']) for r in a],marker='o',color='#536779',label='Always request')
        ax.plot(x,[int(r['burn']) for r in g],marker='s',color='#bc582b',label='Three-action gate')
        ax.set_title(label);ax.set_xticks(x,[str(s)[-2:] for s in rv.DEV]);ax.set_xlabel('Scene seed suffix (192000xx)')
        ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
        for i,b in enumerate(g):
            text.append(f"|{label}|{b['seed']}|{a[i]['burn']}|{b['burn']}|{v['differences'][i]:+d}|{b['L']} / {b['QH']} / {b['QR']}|")
    axes[0].set_ylabel('Final fire-affected cells');axes[0].legend(frameon=False,fontsize=9)
    fig.savefig(OUT/'paired_final_burn.png',dpi=175);plt.close(fig)
    text+=['','## 动作及训练','','原 PPO 从相同检查点初始化。检查点保留三个输出，按同一随机数生成协议从合法动作分布采样。'
            '不请求时用受任务保护的局部 RL 执行 5 步后重新自由选择。发出请求后分别用受保护的 RL 或可续用的旧计划执行到返回。'
            '成功收到合法计划则采纳。冷启动只有不请求和请求等 RL 可选。','',
            f"从五个历史场景提取 {fit['states']} 个公开快照，在原链路、中等和重度突发链路上构造 {fit['examples']} 组动作回报。"
            '利用 120 步等时长分叉回报训练 PPO 的策略头，对相对原策略的 KL 散度加惩罚。这是离线策略改进。'
            '分叉使用历史快照对应的原指令，等待方式切换时保持指令内容相同，首次动作后使用共同的局部 RL 延续策略。'
            '完整开发评测在请求时根据本轨迹的公开快照决定无人机任务和人员指令，保留了原始问答。','',
            '## 通信条件及证据','','弱链路有持续的好、坏两种状态，每步从好转坏的概率为 0.05，从坏转好的概率为 0.065。'
            '坏状态叠加与无人机到站距离相关的传输时间。链路每 10 步播报，40 步超时。大模型计算时间与原链路使用相同抽样。'
            '各组实际平均时延同时受请求时机和位置影响。','',
            '完整覆盖、探索、融合、等待和动作计数见 comparison.csv。十个持续调用场次在原三动作调度器上重放，每次公开请求哈希和全部 600 个逐步指标匹配。'
            '此前将动作改成保留下一次请求的二动作试验仅用于诊断，排除在本表之外。开发集每个条件 n=5，未开启 50 个密封测试种子。']
    text+=['','## 结果解读','']
    for pf in ['original','bursty']:
        group=[r for r in rows if r['profile']==pf and r['arm']=='gate']
        v=summary[pf];counts=[sum(int(r[key]) for r in group) for key in ['L','QR','QH']]
        text.append(f"{pf}：{v['wins']} 胜、{v['ties']} 平、{v['losses']} 负。门控平均多烧 {v['mean_delta']:.1f} 格；"
                    f"不请求 {counts[0]} 次、请求等 RL {counts[1]} 次、请求等旧规划 {counts[2]} 次。")
        text.append('')
    prompts=[]
    for seed in rv.DEV:
        d=rv.ROOT/'development'/f'{seed}_gate3_-2'
        prompts += [json.loads(s)['frame'] for s in (d/'public_prompts.jsonl').read_text().splitlines()]
    eligible=[f for f in prompts if f['acceptance_feedback']['adopted']]
    same=sum(f['wait_candidates']['QR']==f['wait_candidates']['QH'] for f in eligible)
    text.append(f"重度弱链路时，已有旧规划的 {len(eligible)} 次请求中，两种等待策略在 {same} 次请求的首个等待窗口给出了相同的四机指令。"
                '两种动作的控制权不同，实际指令可能重合。候选未达到 80% 胜率。')
    (OUT/'README.md').write_text('\n'.join(text)+'\n')
    return summary


if __name__=='__main__':main()
