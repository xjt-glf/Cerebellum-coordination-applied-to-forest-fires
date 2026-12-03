"""Source-backed, fully vector framework figure. Run: python3 build_figure.py."""
from pathlib import Path
import json
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon, FancyArrowPatch
from matplotlib.path import Path as MPath
from matplotlib.font_manager import FontProperties

OUT = Path(__file__).resolve().parent
W, H = 2000, 1280
C = dict(ink='#233747', muted='#5D6C79', border='#BDCAD3', light='#F5F7F8',
         blue='#386C98', bluebg='#EDF4FA', teal='#367C70', tealbg='#EDF7F3',
         orange='#B87535', orangebg='#FFF6E9', white='#FFFFFF', gray='#8A969F')
FONT_EN = '/System/Library/Fonts/Supplemental/Arial.ttf'
FONT_BOLD = '/System/Library/Fonts/Supplemental/Arial Bold.ttf'
FONT_CN = '/System/Library/Fonts/STHeiti Medium.ttc'
plt.rcParams.update({'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.unicode_minus': False})

class Diagram:
    def __init__(self, lang):
        self.lang = lang
        self.fig = plt.figure(figsize=(20,12.8), facecolor='white')
        self.ax = self.fig.add_axes([0,0,1,1])
        self.ax.set_xlim(0,W); self.ax.set_ylim(H,0); self.ax.axis('off')
        self.texts = []
        self.bounds = []
    def tr(self, cn, en): return cn if self.lang == 'cn' else en
    def text(self,x,y,s,size=23,color=None,bold=False,ha='left',va='center',width=None):
        for old,new in [('πg(zₜ)',r'$\pi_g(z_t)$'),('oₜ',r'$o_t$'),('zₜ',r'$z_t$'),('tᵣ',r'$t_r$'),('tₑ',r'$t_e$'),('↻','L')]:
            s=s.replace(old,new)
        font=FontProperties(fname=FONT_CN if self.lang=='cn' else (FONT_BOLD if bold else FONT_EN))
        t=self.ax.text(x,y,s,fontsize=size*.72,color=color or C['ink'],ha=ha,va=va,
                       fontproperties=font,linespacing=1.24,zorder=8)
        self.texts.append((t,width))
        return t
    def box(self,x,y,w,h,fill='white',stroke=None,dash=False,r=10,lw=1.3):
        p=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',
                         facecolor=fill,edgecolor=stroke or C['border'],linewidth=lw,
                         linestyle=(0,(5,3.5)) if dash else '-',zorder=2)
        self.ax.add_patch(p); return p
    def labelbox(self,x,y,w,h,cn,en,fill='white',stroke=None,size=23,bold=False,dash=False,color=None):
        self.box(x,y,w,h,fill,stroke,dash)
        self.text(x+w/2,y+h/2,self.tr(cn,en),size,color,bold,'center',width=w-16)
    def line(self,pts,color=None,lw=1.5,dash=False):
        self.ax.plot([p[0] for p in pts],[p[1] for p in pts],color=color or C['muted'],
                     linewidth=lw,linestyle=(0,(4,3)) if dash else '-',zorder=4)
    def arrow(self,pts,color=None,lw=1.5,dash=False):
        col=color or C['muted']
        path=MPath(pts,[MPath.MOVETO]+[MPath.LINETO]*(len(pts)-1))
        self.ax.add_patch(FancyArrowPatch(path=path,arrowstyle='-|>',mutation_scale=11,
                                         lw=lw,color=col,linestyle=(0,(4,3)) if dash else '-',zorder=5))
    def panel(self,x,y,w,h,cn,en,color='blue',proposed=False,subtitle=None):
        self.box(x,y,w,h,C[color+'bg'] if color in ('blue','teal','orange') else C['light'],
                 C[color] if color in C else C['border'],proposed,12,1.6)
        self.text(x+19,y+29,self.tr(cn,en),27,C[color] if color in C else C['ink'],True,width=w-38)
        if subtitle: self.text(x+19,y+60,self.tr(*subtitle),20,C['muted'],width=w-38)
    def dot(self,x,y,color=None,r=3): self.ax.add_patch(Circle((x,y),r,color=color or C['muted'],zorder=6))
    def drone(self,x,y,scale=1,color=None):
        col=color or C['blue']
        self.line([(x-10*scale,y-7*scale),(x+10*scale,y+7*scale)],col,1.4)
        self.line([(x-10*scale,y+7*scale),(x+10*scale,y-7*scale)],col,1.4)
        for dx,dy in [(-11,-8),(-11,8),(11,-8),(11,8)]:
            self.ax.add_patch(Circle((x+dx*scale,y+dy*scale),5*scale,fc='white',ec=col,lw=1,zorder=6))
        self.ax.add_patch(Circle((x,y),4*scale,fc=col,ec='white',lw=.6,zorder=7))
    def person(self,x,y,scale=1):
        self.ax.add_patch(Circle((x,y-8*scale),3.4*scale,fc=C['ink'],zorder=6))
        self.line([(x,y-4*scale),(x,y+5*scale)],C['ink'],1.7)
        self.line([(x-4*scale,y),(x+4*scale,y)],C['ink'],1.3)
        self.line([(x-4*scale,y+10*scale),(x,y+4*scale),(x+4*scale,y+10*scale)],C['ink'],1.3)
    def scene(self):
        x,y=50,155
        for j in range(7):
            for i in range(10):
                col=['#E8EEE7','#F0F3EA','#E0E9E0','#EDF1E8'][(i*3+j*7)%4]
                self.ax.add_patch(Rectangle((x+i*24,y+j*23),24,23,fc=col,ec='white',lw=.45,zorder=2))
        # Known fire front, communication links, UAVs, personnel, and a recharge site.
        for i,j in [(1,1),(2,1),(2,2),(3,2),(3,3),(4,3),(3,4)]:
            self.ax.add_patch(Rectangle((x+i*24,y+j*23),24,23,fc='#DCA275',ec='white',lw=.7,zorder=3))
        self.line([(85,260),(145,222),(235,265)],C['blue'],1.1,True)
        self.line([(145,222),(200,185)],C['blue'],1.1,True)
        for xx,yy in [(85,260),(145,222),(235,265)]: self.drone(xx,yy,1.1)
        for xx,yy in [(115,285),(185,265),(200,185)]: self.person(xx,yy,.8)
        self.box(253,176,28,27,'white',C['teal'],False,3)
        self.text(267,190,'+',26,C['teal'],True,'center')
        self.text(170,338,self.tr('火势 · 通信 · 能量 · 灭火','Fire / links / energy / suppression'),20,C['muted'],ha='center',width=255)
    def make(self):
        tr=self.tr
        self.text(30,33,tr('(a) 大小脑协同闭环','(a) Brain–cerebellum collaboration'),31,bold=True)
        # Legend explicitly describes module status, not implemented connections.
        self.box(1190,21,29,21,'white',C['blue'],False,3)
        self.text(1230,32,tr('现有模块','Existing module'),21)
        self.box(1425,21,29,21,C['orangebg'],C['orange'],True,3)
        self.text(1466,32,tr('拟议模块','Proposed module'),21)
        self.text(1710,32,tr('连线表示整体设计','Flows: overall design'),20,C['muted'],width=260)

        # Environment and high-level public state.
        self.panel(30,85,280,280,'动态森林火场','Wildfire environment','ink')
        self.scene()
        self.arrow([(170,365),(170,405)],C['muted'])
        self.panel(30,405,280,285,'公共观测与执行反馈','Observations & feedback','ink')
        for yy,cn,en in [
            (469,'已知火图 / 未知区域','Known fire / unknown map'),
            (511,'UAV 位置 / 能量余量','UAV state / energy margin'),
            (553,'人员覆盖 / 信息年龄','Crew coverage / info. age'),
            (595,'目标进展 / 阻塞 / 过期','Progress / blockage / expiry'),
            (644,'公共状态 oₜ','Public state oₜ')]:
            self.text(49,yy,tr(cn,en),22 if yy<644 else 25,bold=yy==644,width=245)
        self.line([(310,530),(330,530),(330,200)],C['muted'])
        self.arrow([(330,200),(350,200)])
        self.arrow([(330,530),(350,530)])
        self.dot(330,530)

        # Proposed request gate: no instantaneous blend or forced source switching.
        self.panel(350,85,290,220,'自适应请求门控','Adaptive request gate','orange',True,
                   ('每物理步评估 · 详见 (b)','Every physical step · see (b)'))
        self.labelbox(370,168,250,56,'πg(zₜ)：是否请求大脑？','πg(zₜ): request planning?',C['white'],C['orange'],23)
        self.text(495,258,tr('LOCAL  /  REQUEST_LLM','LOCAL  /  REQUEST_LLM'),23,C['orange'],True,'center',width=257)
        self.arrow([(640,200),(700,200)],C['orange'],1.8)
        self.text(670,165,tr('请求','request'),19,C['orange'],ha='center')
        self.arrow([(495,305),(495,340),(960,340),(960,375)],C['orange'])
        self.text(716,324,tr('LOCAL：保留当前有效控制源','LOCAL: retain the valid control source'),20,C['orange'],ha='center',width=445)

        # LLM planner is existing; asynchronous integration is proposed.
        self.panel(700,85,590,220,'大脑：大模型联合规划','Brain: LLM joint planner','blue',False,
                   ('请求时刻冻结观测 + 执行契约 + 近期反馈','Snapshot + execution contract + recent feedback'))
        self.labelbox(720,165,170,65,'态势理解\n约束分析','Situation\n& constraints',C['white'],C['blue'],23)
        self.labelbox(918,165,175,65,'任务分配\n目标建议','Task allocation\n& explicit targets',C['white'],C['blue'],22)
        self.labelbox(1120,165,150,65,'联合计划\n结构化输出','Structured\njoint plan',C['white'],C['blue'],22)
        self.arrow([(890,198),(918,198)],C['blue']); self.arrow([(1093,198),(1120,198)],C['blue'])
        self.text(720,268,tr('UAV：任务 + 目标   |   人员：可选联合指令','UAV tasks + targets   |   Optional ground commands'),22,C['blue'],width=550)
        self.arrow([(1160,305),(1160,375)],C['blue'],1.8)
        self.text(1176,341,tr('延迟返回','response'),20,C['blue'],width=110)

        # Actual obs_v3 actor details.
        self.panel(350,375,540,315,'决策小脑：共享 MAPPO Actor','Decision cerebellum: MAPPO','teal',False,
                   ('每 20 步更新 · 参数共享 / 逐机选任务','Every 20 steps · shared policy / per-UAV choice'))
        for yy,cn,en in [(479,'队友编码 24→64','Teammates 24→64'),(533,'人员编码 16→64','Personnel 16→64'),(587,'区域编码 12→64','Regions 12→64')]:
            self.labelbox(369,yy-22,177,44,cn,en,C['white'],C['teal'],21)
            self.line([(546,yy),(562,yy),(562,533)],C['teal'],1.15)
        self.arrow([(562,533),(579,533)],C['teal'])
        self.labelbox(579,457,119,152,'集合掩码\n均值 / 最大\n池化','Masked\nmean / max\npooling',C['white'],C['teal'],23)
        self.arrow([(698,533),(721,533)],C['teal'])
        self.labelbox(721,457,150,152,'自身 + 上下文\nMLP\n436→256\n→128→3','Self + context\nMLP\n436→256\n→128→3',C['white'],C['teal'],22)
        self.text(620,632,tr('三类任务：探索 / 中继 / 充电','Task labels: explore / relay / charge'),24,C['teal'],True,'center',width=500)
        self.line([(369,650),(871,650)],C['border'],.8)
        self.text(620,667,tr('仅训练：集中式 Critic + PPO / GAE','Training only: centralized critic + PPO / GAE'),20,C['muted'],ha='center',width=500)
        self.arrow([(400,375),(400,305)],C['teal'])
        self.text(416,354,tr('任务概率','task probabilities'),18,C['teal'],width=160)
        self.arrow([(890,530),(930,530)],C['teal'],1.8)

        # Proposed shared asynchronous manager.
        self.panel(930,375,360,315,'异步计划管理器','Async. plan manager','orange',True,
                   ('单请求在途 · 时序详见 (c)','One outstanding request · see (c)'))
        for yy,cn,en in [
            (477,'请求账本 / 观测版本 / 超时','Request ledger / snapshot / timeout'),
            (533,'返回校验：目标 / 时效 / 约束','Validate targets / freshness / limits'),
            (589,'采纳 / 修复 / 拒绝 → 计划缓存','Accept / repair / reject → plan cache')]:
            self.labelbox(949,yy-23,322,46,cn,en,C['white'],C['orange'],21)
        self.arrow([(1110,500),(1110,510)],C['orange'])
        self.arrow([(1110,556),(1110,566)],C['orange'])
        self.text(1110,641,tr('最短生效期 + 安全优先中断','Minimum hold + safety interruption'),22,C['orange'],ha='center',width=320)
        self.text(1110,671,tr('维护当前生效的控制源','Maintain the active control source'),20,C['muted'],ha='center',width=320)

        # UAV execution and separate personnel controller.
        self.panel(1340,85,630,355,'执行小脑：冻结的任务条件 MAPPO','Execution cerebellum: frozen MAPPO','teal',False,
                   ('每物理步执行 · 任务与运动动作分层','Every physical step · task-conditioned motion'))
        self.labelbox(1361,167,588,72,
             '公共目标接口 + 充电保护\nRL 标签：解析目标  |  LLM 目标：校验后保留',
             'Target interface + charging protection\nRL labels: resolve targets  |  LLM targets: validate & retain',
             C['white'],C['teal'],22)
        self.arrow([(1478,239),(1478,264)],C['teal'])
        self.labelbox(1361,264,235,90,'局部 / 粗粒度地图\n自身状态 + 任务 / 目标','Local / coarse maps\nState + task / target',C['white'],C['teal'],23)
        self.labelbox(1624,264,182,90,'LayerNorm\nMLP × 2','LayerNorm\nMLP × 2',C['white'],C['teal'],24)
        self.labelbox(1833,264,116,90,'9 动作\nlogits','9 action\nlogits',C['white'],C['teal'],23)
        self.arrow([(1596,308),(1624,308)],C['teal']); self.arrow([(1806,308),(1833,308)],C['teal'])
        self.text(1655,400,tr('输出：八方向移动 + 悬停','Output: eight movement directions + hover'),25,C['teal'],True,'center',width=590)
        self.arrow([(1290,530),(1315,530),(1315,202),(1340,202)],C['teal'],1.8)

        self.panel(1340,475,630,215,'地面人员：通信交付与灭火控制','Ground team: delivery & suppression','blue',False,
                   ('可选联合指令 / 自动策略 · 与 UAV 执行器分离','Optional joint commands / automatic policy'))
        for xx,ww,cn,en in [(1360,173,'通信可达\n指令交付','Coverage-aware\ncommand delivery'),
                           (1559,173,'作业点选择\n路径规划','Worksite selection\n& path planning'),
                           (1758,192,'移动 / 作业\n状态反馈','Motion / suppression\n& status feedback')]:
            self.labelbox(xx,561,ww,75,cn,en,C['white'],C['blue'],22)
        self.arrow([(1533,598),(1559,598)],C['blue']); self.arrow([(1732,598),(1758,598)],C['blue'])
        self.text(1655,666,tr('失联时按既定规则继续本地控制','Local behavior follows the fixed loss-of-contact protocol'),20,C['muted'],ha='center',width=580)
        self.arrow([(1290,598),(1340,598)],C['blue'],1.8)

        # Physical actions close the environmental loop. Buses stay outside panels.
        self.line([(1970,400),(1987,400),(1987,749)],C['muted'],1.5)
        self.line([(1970,598),(1987,598)],C['muted'],1.5); self.dot(1987,598)
        self.arrow([(1987,749),(14,749),(14,236),(30,236)],C['muted'],1.5)
        self.text(1005,723,tr('物理闭环：无人机运动 + 人员移动 / 灭火 → 环境更新 → 新观测',
                             'Physical loop: UAV motion + crew movement / suppression → world update → new observations'),22,C['muted'],ha='center',width=1090)

        # Lower panel (b): detailed gate, with no invented fixed NN topology.
        self.text(30,792,tr('(b) 门控模型：触发证据与二元决策（拟议）','(b) Gate inputs and binary request decision (proposed)'),29,bold=True,width=1130)
        self.box(30,824,1140,365,C['orangebg'],C['orange'],True,12,1.5)
        features=[
            ('态势：已知火情 / 地图变化 / 能量','Situation: known fire / map change / energy'),
            ('进展：覆盖 / 信息年龄 / 停滞 / 切换','Progress: coverage / info. age / stagnation'),
            ('策略：任务概率 / 近期输出 / 保护改写','Policy: task probabilities / safety overrides'),
            ('计划：来源 / 年龄 / 有效性 / 请求间隔','Plan: source / age / validity / request interval'),
            ('资源：在途 / 延迟 / 失败 / 剩余预算','Resources: pending / delay / failures / budget')]
        for i,(cn,en) in enumerate(features):
            yy=852+i*58
            self.labelbox(49,yy,431,46,cn,en,'white',C['border'],21)
            self.line([(480,yy+23),(504,yy+23)],C['orange'],1.1)
        self.line([(504,875),(504,1107)],C['orange'],1.1)
        self.arrow([(504,991),(531,991)],C['orange'])
        self.labelbox(531,923,135,136,'特征聚合\nzₜ','Feature fusion\nzₜ','white',C['orange'],24)
        self.arrow([(666,991),(680,991),(680,934),(693,934)],C['orange'])
        self.labelbox(693,894,210,80,'轻量触发策略\nπg(zₜ)','Lightweight gate\nπg(zₜ)','white',C['orange'],25)
        self.arrow([(798,974),(798,1003)],C['orange'])
        self.labelbox(693,1003,210,78,'请求可用性掩码\n在途 / 预算','Request mask\npending / budget','white',C['orange'],23)
        self.line([(903,1042),(926,1042),(926,933)],C['orange'])
        self.arrow([(926,933),(949,933)],C['orange'])
        self.arrow([(926,1042),(949,1061)],C['orange'])
        self.labelbox(949,893,201,80,'LOCAL\n本步不发新请求','LOCAL\nNo new request',C['tealbg'],C['teal'],23,True)
        self.labelbox(949,1020,201,82,'REQUEST_LLM\n冻结快照并提交','REQUEST_LLM\nSnapshot & submit',C['bluebg'],C['blue'],22,True)
        self.text(713,1136,tr('请求时机决策；接收 / 拒绝由共享协议处理',
                             'Request timing only; acceptance follows the shared protocol'),20,C['muted'],ha='center',width=840)
        self.text(600,1166,tr('目标：在调用预算、能量与通信约束下减少过火；门控网络结构尚未冻结',
                             'Goal: less fire damage under budget, energy and communication limits; gate architecture TBD'),20,C['orange'],ha='center',width=1090)

        # Lower panel (c): asynchronous execution timing.
        self.text(1210,792,tr('(c) 异步时序：等待期间持续执行（拟议）','(c) Async. timing with continuous control (proposed)'),28,bold=True,width=760)
        self.box(1210,824,760,365,'white',C['orange'],True,12,1.5)
        self.text(1231,854,tr('最多一个在途请求；环境与运动控制始终推进',
                             'One outstanding request; the environment keeps advancing'),21,C['muted'],width=715)
        xx0,xx1,xx2,xx3=1350,1425,1730,1870
        self.arrow([(xx0,907),(1946,907)],C['muted'],1)
        for xx,label in [(xx1,'tᵣ'),(xx2,'tᵣ + τ'),(xx3,'tₑ')]:
            self.line([(xx,901),(xx,913)],C['muted'],1)
            self.text(xx,890,label,23,C['ink'],ha='center')
        self.text(1231,951,'LLM',23,C['blue'],True)
        self.labelbox(xx1,927,xx2-xx1,49,'推理中：PENDING','Inference: PENDING',C['bluebg'],C['blue'],22)
        self.arrow([(xx2,977),(xx2,1001)],C['orange'])
        self.text(1231,1026,tr('执行','Control'),23,C['teal'],True)
        self.labelbox(xx0,1001,xx2-xx0,51,'本地控制持续执行','Local control continues',C['tealbg'],C['teal'],23)
        self.labelbox(xx2,1001,xx3-xx2,51,'有效 LLM\n计划','Valid LLM\nplan',C['bluebg'],C['blue'],19)
        self.labelbox(xx3,1001,77,51,'本地','Local',C['tealbg'],C['teal'],19)
        self.text(1540,1078,tr('RL 分配：每 20 步\n运动控制：每物理步','RL allocation: every 20 steps\nMotion control: every physical step'),19,C['teal'],ha='center',width=365)
        self.text(1817,1078,tr('返回校验\n最短生效期','Validation\nMinimum hold'),19,C['blue'],ha='center',width=200)
        self.line([(1231,1103),(1949,1103)],C['border'],.8)
        self.text(1231,1131,tr('LOCAL → PENDING → READY → VALIDATE → ACTIVE_LLM',
                              'LOCAL → PENDING → READY → VALIDATE → ACTIVE_LLM'),20,C['orange'],width=713)
        self.text(1231,1162,tr('超时 / 无效返回本地；到期 / 失效结束计划保持',
                              'Timeout / invalid → local; expiry / invalidation ends plan hold'),20,C['muted'],width=715)

        self.text(30,1222,tr('可选人员分支单列评估；主门控对照实验固定人员自动策略。门控与完整异步机制均为拟议设计。',
                             'Joint ground planning is evaluated separately; primary gate comparisons fix the automatic ground policy. Gating and full async. integration are proposed.'),
                  21,C['muted'],width=1930)
        self.text(30,1253,tr('时间尺度：请求门控 1 步  |  快速任务分配 20 步  |  冻结运动控制 1 步',
                             'Time scales: request gate = 1 step   |   local task allocation = 20 steps   |   frozen motion control = 1 step'),
                  22,C['ink'],bold=True,width=1930)
        return self
    def save(self):
        # Fit only bounded labels; preserve common typography wherever possible.
        self.fig.canvas.draw(); renderer=self.fig.canvas.get_renderer()
        adjusted=[]
        for t,w in self.texts:
            if w is None: continue
            bb=t.get_window_extent(renderer=renderer)
            if bb.width>w:
                scale=w/bb.width
                t.set_fontsize(t.get_fontsize()*scale)
                adjusted.append({'label':t.get_text(),'scale':round(scale,3)})
        self.fig.canvas.draw(); renderer=self.fig.canvas.get_renderer()
        overflow=[]
        for t,w in self.texts:
            bb=t.get_window_extent(renderer=renderer)
            if bb.x0 < 0 or bb.y0 < 0 or bb.x1 > W+.1 or bb.y1 > H+.1:
                overflow.append(t.get_text())
        stem=OUT/f'brain_cerebellum_framework_{self.lang}'
        self.fig.savefig(str(stem)+'.svg',format='svg',facecolor='white')
        with plt.rc_context({'svg.fonttype':'path'}):
            self.fig.savefig(str(stem)+'_outlined.svg',format='svg',facecolor='white')
        self.fig.savefig(str(stem)+'.pdf',format='pdf',facecolor='white',metadata={'Title':'Gated brain-cerebellum collaboration','Author':'Research framework'})
        self.fig.savefig(str(stem)+'.png',dpi=300,facecolor='white')
        self.fig.savefig(str(stem)+'_preview.png',dpi=130,facecolor='white')
        return {'language':self.lang,'adjusted_labels':adjusted,'canvas_overflow':overflow,
                'width_px':6000,'height_px':3840,'vector_pdf':True,'svg_text_editable':True}

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    report=[]
    for lang in ['cn','en']:
        report.append(Diagram(lang).make().save())
        plt.close('all')
    (OUT/'render_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2))
