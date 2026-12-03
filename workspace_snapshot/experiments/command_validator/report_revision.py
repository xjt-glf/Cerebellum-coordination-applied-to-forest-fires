"""Separate causal diagnosis, offline development, and fresh closed-loop results."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .diagnose import ROOT,jsonl
from . import followup as old
from .evaluate_value import ROOT as EVAL,SEEDS,MODES

LABEL={'accept_all':'PPO gate / accept all','validator':'PPO + original verifier','value':'PPO + value verifier'}
COLOR={'accept_all':'#82909d','validator':'#286f9d','value':'#cb653b'}

def training_diagnostics(out,train):
    rows=[r for p in sorted((ROOT/'data').glob('*.json')) for r in json.loads(p.read_text())]
    horizons={}
    for h in ['20','80','160','600']:
        delta=np.array([r['outcomes'][0][h]['burned']-r['outcomes'][1][h]['burned'] for r in rows])
        horizons[h]=dict(accept_better=int((delta>0).sum()),reject_better=int((delta<0).sum()),
            equal_burn=int((delta==0).sum()),mean_absolute_difference=float(np.abs(delta).mean()))
    audit=dict(samples=len(rows),scenes=len(set(r['seed'] for r in rows)),
        actual_samples=sum(r['variant']=='actual' for r in rows),horizons=horizons,
        note='Paired outcomes under fixed RL continuation; related delay variants are not independent episodes.')
    (out/'training_data_audit.json').write_text(json.dumps(audit,indent=2))
    hist=jsonl(ROOT/'value_training_updates.jsonl')
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    epochs=[h['epoch'] for h in hist]
    axes[0].plot(epochs,[h['loss'] for h in hist],color='#286f9d')
    axes[0].set(xlabel='Optimizer update',ylabel='Weighted Huber loss',title='Paired action-value fitting')
    for key,label,color in [('fit_advantage_correlation','Fit scenes','#286f9d'),('selection_advantage_correlation','Development scenes','#cb653b')]:
        axes[1].plot(epochs,[h[key] for h in hist],label=label,color=color)
    old_train=json.loads((ROOT/'value_training_report.json').read_text())
    axes[1].axvline(old_train['selected_epoch'],ls=':',color='#555')
    axes[1].set(xlabel='Optimizer update',ylabel='Predicted / observed advantage correlation',ylim=(-1,1),title='Scene-separated generalization')
    axes[1].legend(frameon=False,fontsize=8)
    axes[2].plot([20,80,160,600],[100*(1-horizons[h]['equal_burn']/len(rows)) for h in ['20','80','160','600']],marker='o',color='#4f8a51')
    axes[2].set(xlabel='Return horizon (600 = remaining episode)',ylabel='Pairs with unequal burned cells (%)',ylim=(0,100),title='Visibility of delayed fire effects')
    for ax in axes:ax.grid(alpha=.18)
    fig.suptitle('First MLP attempt (not used in fresh test) / training signal audit',fontweight='bold')
    fig.tight_layout(rect=(0,.10,1,.93))
    fig.text(.045,.025,'The overfitting MLP was replaced by regularized linear action-value networks. Related delay variants share source scenes.',fontsize=9)
    for ext in ['png','pdf','svg']:fig.savefig(out/f'training_diagnostics.{ext}',dpi=200)
    plt.close(fig)
    return audit

def diagnosis_figure(out):
    rows=[m for m in jsonl(old.ROOT/'private/metrics.jsonl') if m['seed']==19023003]
    fig,axes=plt.subplots(1,3,figsize=(15,4.8))
    for mode,color,label in [('accept_all','#286f9d','Accept all (496)'),('assistant','#cb653b','Assistant verifier (525)')]:
        r=next(m for m in rows if m['mode']==mode)
        ss=json.loads((old.ROOT/'private'/r['key']/'eval_steps.json').read_text())
        t=np.array([s['t'] for s in ss]);axes[0].plot(t,[s['burned'] for s in ss],label=label,color=color,lw=2)
        window=[s for s in ss if 186<s['t']<=266]
        axes[1].plot([s['t'] for s in window],np.cumsum([s['coverage'] for s in window])/np.arange(1,len(window)+1)*100,
            label=label,color=color,lw=2)
    axes[0].axvline(186,ls=':',color='#555');axes[0].set(xlabel='Physical step',ylabel='Cumulative burned cells',title='A  Original closed loop',xlim=(0,600),ylim=(290,550));axes[0].legend(frameon=False,fontsize=8)
    axes[1].axvspan(186,206,color='#aaa',alpha=.12);axes[1].set(xlabel='Physical step',ylabel='Mean coverage since return (%)',title='B  Immediate communication damage',xlim=(186,266),ylim=(0,105))
    for mode,color,label,ls in [('reject','#9c3c44','Reject','-'),('accept','#286f9d','Accept','-'),
        ('reject_plus_relay0','#4f8a51','Reject + retain relay 0','--'),('reject_plus_patrol3','#a08738','Reject + retain patrol 3',':')]:
        ss=json.loads((ROOT/'diagnosis'/f'branch_{mode}_trace.json').read_text());ss=[s for s in ss if s['t']>=186]
        axes[2].plot([s['t'] for s in ss],[s['burned'] for s in ss],color=color,label=label,ls=ls,lw=2)
    axes[2].set(xlabel='Physical step',ylabel='Cumulative burned cells',title='C  Same-state intervention + fixed RL',xlim=(186,600),ylim=(430,570));axes[2].legend(frameon=False,fontsize=8)
    for ax in axes:ax.grid(alpha=.18)
    fig.suptitle('Why rejecting a partly stale command can increase fire loss',fontweight='bold',fontsize=14)
    fig.tight_layout(rect=(0,.09,1,.94))
    fig.text(.045,.025,'A/B: archived PPO + LLM closed loops. C: one intervention at t=186, then RL-only continuation in every branch.\nCounterfactual terminal values are not the original closed-loop terminal values. No policy has access to these future outcomes.',fontsize=9)
    for ext in ['png','pdf','svg']:fig.savefig(out/f'diagnosis.{ext}',dpi=200)
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--diagnosis-only',action='store_true');args=ap.parse_args()
    out=ROOT/'analysis';out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    diagnosis_figure(out)
    if args.diagnosis_only:return
    status=json.loads((EVAL/'status.json').read_text());assert status['phase']=='complete'
    records=jsonl(EVAL/'private/metrics.jsonl');assert len(records)==9
    train=json.loads((ROOT/'compact_training_report.json').read_text());audit=json.loads((EVAL/'audit.json').read_text());assert audit['passed']
    data_audit=training_diagnostics(out,train)
    keys=['seed','mode','burned_cells','mean_exploration','cov_mean','fusion','requests','adopted','rejected','task_return']
    records.sort(key=lambda r:(r['seed'],MODES.index(r['mode'])))
    with (out/'fresh_results.csv').open('w') as h:
        w=csv.DictWriter(h,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(records)
    means={m:{k:float(np.mean([r[k] for r in records if r['mode']==m])) for k in keys[2:]} for m in MODES}
    paired=[]
    for s in SEEDS:
        rr={r['mode']:r for r in records if r['seed']==s}
        paired.append(dict(seed=s,**{m:rr[m]['burned_cells'] for m in MODES}))
    text=['# 指令验证器：定位、修正和新种子验证','',
        '本报告将原始案例诊断、离线分叉训练和全新闭环测试分开。历史实验原文件、原 PPO 门控、原验证器均保留。','',
        '## 原因定位','',
        '第一场的主要错误是将“旧指令部分过时”误判为“整份拒绝更好”，连同保护四名西北人员的中继一起丢弃。同状态干预证实：前 20 步平均覆盖 100%→55.5%，过火暂时相同；80 步后拒绝多烧 11 格，只保留该中继即可消除这 11 格差距。执行分支、时序、共同起点和伪干预重放检查通过，未发现执行反转或随机状态串线。', '',
        f'![Mechanism diagnosis]({out/"diagnosis.png"})','',
        '旧模型确实经过 PPO 更新，但 120 个有效回包中 82 个短分叉没有过火差别；动作概率与真实分叉优劣的关联很弱。探索/巡火合并是用户确认的已知取舍，本轮保留。新版补充人员航点坐标、候选通信覆盖关系及长期收益信号。详见 [完整诊断](../DIAGNOSIS.md)。','',
        '## 实际完成的优化','',
        f"共 {train['samples']} 个真实模拟到达状态，拟合 {train['fit_samples']} 个、场景隔离的开发选择 {train['selection_samples']} 个。每个状态均有采纳/拒绝两条环境轨迹，包含原始等待及从请求状态实际执行的 5/30 步等待变体。输入只用公开观测、指令和已发生延迟。原 80 步结果与历史分叉逐项复核。",'',
        f"第一版多层网络完成 1500 次更新但明显过拟合，保留日志且未进入新测试。最终候选改为三个正则化线性动作价值网络，使用 {train['features']} 个公开几何/状态交互特征，学习采纳相对 RL 的 {'/'.join(train['horizons'])} 步回报差。比较两个时域组合、六种正则强度，共拟合 36 个成员网络；开发集选择正则系数 {train['alpha']}。拒绝门槛 {train['policy']['margin']} 个回报单位，分歧系数 {train['policy']['uncertainty']}。一个回报单位等于原奖励 0.01，约为一格新增过火的惩罚。",'',
        f"最终候选开发集总体优势相关系数仍仅 {train['selection_advantage_correlation']:.3f}，说明全面排序能力依然弱；局部拒绝的分叉收益为正不能代替新场景证据。模型选择同时要求拟合与开发场景平均任务/火损收益为正，并且开发场景逐场平均火损不退化。",'',
        '这是环境回报驱动的离线强化学习/动作价值策略改进，不是新一轮在线 PPO，也没有把助理的拒绝作为监督真值。固定 RL 后续仍与实际未来 PPO/大模型调用存在差异，下面的新场景才是闭环效果。','',
        f'![Training and signal diagnostics]({out/"training_diagnostics.png"})','',
        '## 三个预先固定的新种子','',
        '| 种子 | 纯 PPO 全采纳 | 原验证器 | 新动作价值验证器 |','|---|---:|---:|---:|']
    for r in paired:text.append(f"| {r['seed']} | {r['accept_all']} | {r['validator']} | {r['value']} |")
    text += [f"| **平均** | **{means['accept_all']['burned_cells']:.2f}** | **{means['validator']['burned_cells']:.2f}** | **{means['value']['burned_cells']:.2f}** |",'',
        '| 组别 | 过火 ↓ | 平均探索 % | 平均覆盖 % | 融合 % | 总请求 | 总拒绝 |','|---|---:|---:|---:|---:|---:|---:|']
    for m,z in means.items():
        text.append(f"| {LABEL[m]} | {z['burned_cells']:.2f} | {z['mean_exploration']*100:.2f} | {z['cov_mean']*100:.2f} | {z['fusion']*100:.2f} | {sum(r['requests'] for r in records if r['mode']==m)} | {sum(r['rejected'] for r in records if r['mode']==m)} |")
    b=means['accept_all']['burned_cells'];v=means['value']['burned_cells'];o=means['validator']['burned_cells']
    post=json.loads((ROOT/'diagnosis/posthoc_fresh_cases.json').read_text())
    assert post['test_outcomes_not_used_for_training']
    text += ['',f'新验证器相对全采纳的平均过火变化：{v-b:+.2f} 格（{100*(v-b)/b:+.2f}%）；相对原验证器变化：{v-o:+.2f} 格。负数才是减少。所有预定种子均纳入，不按结果排除。', '',
        ('**本轮优化未达到减少过火的目标，不替换原 PPO 验证器。** 原验证器虽只作少数拒绝，却在本轮两个新场景减少过火；拒绝次数不能替代收益判断。新候选仅在第一场后期拒绝一次，未改善过火，覆盖略降。' if v>=b else '该候选在本轮新场景平均过火改善；仍需更多独立场景验证。'),'',
        '## 测试后的机制复核（未回流训练）','',
        '对原验证器两次关键拒绝和新候选唯一拒绝，重新从相同到达状态分叉。新候选在种子 19024017 的首次回包预测采纳优势 +11.09 个回报单位，但实际 80/160 步分叉平均为 -22.32，发生明显方向错误。因此问题包含价值模型泛化不足，不能只归因于拒绝阈值。', '',
        '另一个重要限制是后续策略不匹配：种子 19024041 首次回包后，如果两分支此后只执行 RL，拒绝/采纳终点过火为 586/567，采纳更好；但真实 PPO+大模型闭环的对应轨迹为 507/553，拒绝更好。固定 RL 后续的长期价值不能直接代替实际部署策略的长期价值。这两组数字来自不同后续协议，不能相互替换。', '',
        '新候选在原先导致助理多烧 29 格的历史 t=186 状态仍然给出拒绝，也没有学会修复该错误模式。旧五场只用于诊断，这次回看未用于调模型。新候选因此明确不通过，而不是通过选择性汇总宣称成功。', '',
        '下一轮应以原 PPO 为起点，用真实冻结请求门控+大模型继续执行的同状态分叉或完整 on-policy 回报训练；扩大独立训练场景，延迟变体不能冒充独立场景。状态应更完整表达当前 RL 与旧计划对人员任务、已交付地图、通信和探索路线的影响。保持探索/巡火的现有合并处理。先在开发场景验证，再另取未使用的新测试种子；本轮测试数据不得用于调参后继续冒充测试。','',
        f'![Fresh closed-loop results]({out/"fresh_curves.png"})','',
        f"审计：{audit['replayed']} 条轨迹、{audit['physical_steps']} 个物理步全部重放一致；模型保持冻结。开发选择与测试种子不重叠。三场与一个新模型训练运行仍不足以支持普适提升，需同时保留探索、覆盖、融合与拒绝次数。",'',
        '限制：保留既有低层 actor 的特权输入和合成延迟；相同初始 RNG 不等于动作无关的外生随机带。规划者是本会话单一助理，无法视作独立盲评。重放一致只证明本次归档执行可复现，不能证明整个环境全部语义正确。','',
        '本轮未替换网页默认策略或覆盖原权重。最终候选位于 `compact_value_verifier_frozen.pt`；首版 `value_verifier_frozen.pt` 仅保留为失败尝试。完整训练日志、反事实数据、归档大模型回复及测试审计均保存在本目录。','']
    (out/'report.md').write_text('\n'.join(text));(out/'summary.json').write_text(json.dumps(dict(means=means,paired=paired,training=train,audit=audit,posthoc=post),indent=2))
    fig,axes=plt.subplots(3,3,figsize=(15,10))
    for i,s in enumerate(SEEDS):
        for m in MODES:
            r=next(r for r in records if r['seed']==s and r['mode']==m)
            ss=json.loads((EVAL/'private'/r['key']/'eval_steps.json').read_text());t=np.arange(1,601)
            ys=[[z['burned'] for z in ss],np.cumsum([z['exploration'] for z in ss])/t*100,np.cumsum([z['coverage'] for z in ss])/t*100]
            for ax,y in zip(axes[i],ys):ax.plot(t,y,color=COLOR[m],label=LABEL[m],ls={'accept_all':'--','validator':'-','value':':'}[m],lw=2)
        for j,ax in enumerate(axes[i]):
            ax.set(xlim=(0,600),xlabel='Physical step',ylabel=f'Seed {s}');ax.grid(alpha=.18)
            if j:ax.set_ylim(0,102)
            else:ax.set_ylim(bottom=0)
    for ax,title in zip(axes[0],['Cumulative burned cells','Time-mean exploration (%)','Time-mean coverage (%)']):ax.set_title(title,fontweight='bold')
    h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,.97))
    fig.suptitle('Frozen verifier comparison / three fresh scenes',y=.995,fontsize=16,fontweight='bold')
    fig.subplots_adjust(top=.90,bottom=.13,hspace=.45,wspace=.25)
    fig.text(.12,.02,'All preregistered scenes; unchanged request gate, low-level policy and latency. Explicit public-snapshot LLM plans.\nNo smoothing or test-set threshold selection. Overlapping curves indicate equal metric values.',fontsize=9)
    for ext in ['png','pdf','svg']:fig.savefig(out/f'fresh_curves.{ext}',dpi=200)
    plt.close(fig)
    paths=list((Path(__file__).parent).glob('*.py'))+list((ROOT/'data').glob('*.json'))+[ROOT/'compact_value_verifier_frozen.pt',ROOT/'value_verifier_frozen.pt',ROOT/'compact_training_report.json',ROOT/'DATA_PROTOCOL.json',ROOT/'DIAGNOSIS.md',ROOT/'diagnosis/posthoc_fresh_cases.json',EVAL/'config.json',EVAL/'audit.json',EVAL/'public_prompts.jsonl',EVAL/'responses.jsonl']
    (out/'manifest.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},indent=2))
    print(json.dumps(dict(means=means,report=str(out/'report.md')),ensure_ascii=False))

if __name__=='__main__':main()
