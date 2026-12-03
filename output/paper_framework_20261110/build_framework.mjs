export default async function({presentation}) {
const s=presentation.slides.add({width:2000,height:1360}); s.background.fill='#ffffff';
const C={ink:'#233747',muted:'#677887',blue:'#386c98',bp:'#edf4fa',green:'#38887c',gp:'#edf7f3',orange:'#bc7736',op:'#fff7ec',line:'#bdcbd5',gray:'#f5f7f8'};
let i=0;
function box(x,y,w,h,fill=C.gray,stroke=C.ink,dash=false){return s.shapes.add({name:'box_'+(++i),geometry:'roundRect',position:{left:x,top:y,width:w,height:h},borderRadius:8,fill,line:{fill:stroke,width:1.8,style:dash?'dashed':'solid'}})}
function text(t,x,y,w,h,size=21,color=C.ink,bold=false,align='left'){let q=s.shapes.add({name:'text_'+(++i),geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});q.text=t;q.text.style={fontSize:size,typeface:'PingFang SC',color,bold,alignment:align,verticalAlignment:'middle',insets:0,autoFit:'none',wrap:'none'};return q;}
function cell(t,x,y,w,h,stroke=C.blue,fill='#ffffff',size=21){let q=box(x,y,w,h,fill,stroke);text(t,x+7,y+4,w-14,h-8,size,C.ink,false,'center');return q;}
function line(points,c=C.muted,arrow=true,dash=false,width=1.9){for(let j=0;j<points.length-1;j++){const a=points[j],b=points[j+1];let dx=b[0]-a[0],dy=b[1]-a[1];let angle=Math.atan2(dy,dx)*180/Math.PI;const len=Math.hypot(dx,dy);let q=s.shapes.add({geometry:'connector',name:'flow_'+(++i),kind:'straight',position:{left:(a[0]+b[0])/2-len/2,top:(a[1]+b[1])/2,width:len,height:0,rotation:angle},line:{fill:c,width,style:dash?'dashed':'solid'},tail:j===points.length-2&&arrow?{type:'triangle',width:'sm',length:'sm'}:{type:'none'}});q.bringToFront();}}
function panel(title,sub,x,y,w,h,c,fill,dash=false){box(x,y,w,h,fill,c,dash);text(title,x+18,y+12,w-36,35,26,c,true);if(sub)text(sub,x+18,y+52,w-36,28,19,C.muted);}
// Overall architecture, preserving the source module structure.
text('(a) 可变延迟下的大小脑协同闭环',30,15,1100,43,30,C.ink,true);
box(1370,28,25,20,'#fff',C.blue);text('现有模块',1407,20,130,36,20);
box(1550,28,25,20,C.op,C.orange,true);text('拟议模块',1587,20,130,36,20);
text('连线表示整体设计',1750,20,220,36,19,C.muted);
panel('动态森林火场','',30,85,260,280,C.ink,C.gray);
s.images.add({path:'/Users/xiangjutao/Desktop/brain/output/paper_framework_20261110/source_map.png',position:{left:48,top:153,width:224,height:149},fit:'contain'});
text('火势 · 通信 · 能量 · 灭火',45,318,235,32,19,C.muted,false,'center');
panel('公共观测与执行反馈','',30,410,260,300,C.ink,C.gray);
['已知火图 / 未知区域','UAV 位置 / 能量余量','人员覆盖 / 信息年龄','目标进展 / 阻塞 / 过期','公共状态  oₜ'].forEach((t,j)=>text(t,48,466+j*44,225,34,21));
line([[160,365],[160,410]]);
// Gate, explicit request and waiting selection.
panel('延迟感知三动作门控','正式执行窗口结束时决策',335,85,330,280,C.orange,C.op,true);
cell('输入：预估延迟 D̂ + 当前状态',352,170,296,48,C.orange,'#ffffff',19);
text('L    本地 RL 执行 20 步',355,232,290,31,21,C.green,true);
text('QH  请求 LLM，等待沿用旧计划',355,271,295,31,18.5,C.orange);
text('QR  请求 LLM，等待使用本地 RL',355,310,295,31,18.5,C.orange);
// LLM main module.
panel('大脑：大模型联合规划','请求时刻冻结观测 + 执行约束 + 近期反馈',720,85,590,280,C.blue,C.bp);
cell('态势理解\n约束分析',740,180,165,76);cell('任务分配\n目标建议',931,180,165,76);cell('联合计划\n结构化输出',1122,180,168,76);
line([[905,218],[931,218]],C.blue);line([[1096,218],[1122,218]],C.blue);
text('UAV：任务标签 + 目标建议',742,278,540,30,22,C.blue);
text('人员：作业点 / 移动 / 灭火等联合指令',742,315,540,30,21,C.blue);
line([[665,140],[720,140]],C.orange);text('请求',667,102,52,30,17,C.orange,false,'center');
// RL decision small brain.
panel('决策小脑：共享 MAPPO Actor','本地窗口开始时更新 · 参数共享 / 逐机选任务',335,432,530,278,C.green,C.gp);
cell('队友编码 24→64',353,524,170,41,C.green,'#fff',18);
cell('人员编码 16→64',353,574,170,41,C.green,'#fff',18);
cell('区域编码 12→64',353,624,170,41,C.green,'#fff',18);
cell('集合掩码\n均值 / 最大\n池化',555,524,122,141,C.green,'#fff',20);
cell('自身 + 上下文\nMLP\n436→256\n→128→3',710,524,136,141,C.green,'#fff',19);
line([[523,544],[538,544],[538,595],[555,595]],C.green);line([[523,595],[555,595]],C.green);line([[523,645],[538,645],[538,595]],C.green,false);line([[677,595],[710,595]],C.green);
text('三类任务：探索 / 中继 / 充电',353,670,492,31,23,C.green,false,'center');
// Command verifier.
panel('指令校验器','回答返回时触发 · 整份联合计划二选一',905,432,405,278,C.orange,C.op,true);
cell('输入：真实延迟 D = 返回时刻 − 请求时刻',922,519,371,43,C.orange,'#fff',17.5);
cell('返回指令 + 最新态势 + 等待期执行进展',922,573,371,43,C.orange,'#fff',18);
cell('采纳：新 LLM 计划 20 步',922,629,180,54,C.orange,C.bp,16.8);
cell('拒绝：重算本地 RL 20 步',1113,629,180,54,C.orange,C.gp,16.8);
line([[1107,365],[1107,432]],C.blue);text('延迟返回，测得真实 D',1121,380,185,31,17,C.blue);
line([[865,595],[905,595]],C.green);text('候选',866,559,39,26,16,C.green,false,'center');
// Shared execution modules.
panel('执行小脑：冻结的任务条件 MAPPO','每物理步执行 · 任务与运动动作分层',1360,85,610,350,C.green,C.gp);
cell('公共目标接口 + 充电保护\nRL 标签：解析目标    LLM 目标：校验后保留',1380,179,570,77,C.green,'#fff',21);
cell('局部 / 粗粒度地图\n自身状态 + 任务 / 目标',1380,286,228,82,C.green,'#fff',21);
cell('LayerNorm\nMLP × 2',1636,286,170,82,C.green,'#fff',23);
cell('9 动作\nlogits',1834,286,116,82,C.green,'#fff',23);
line([[1494,256],[1494,286]],C.green);line([[1608,327],[1636,327]],C.green);line([[1806,327],[1834,327]],C.green);
text('输出：八方向移动 + 悬停',1380,389,570,30,24,C.green,false,'center');
panel('地面人员：通信交付与灭火控制','接受已送达指令 / 按本地运动模型自主行动',1360,481,610,229,C.blue,C.bp);
cell('通信可达\n指令交付',1380,575,172,71,C.blue);cell('作业点选择\n路径规划',1579,575,172,71,C.blue);cell('移动 / 作业\n状态反馈',1778,575,172,71,C.blue);
line([[1552,610],[1579,610]],C.blue);line([[1751,610],[1778,610]],C.blue);
text('失联时按最后有效指令及本地规则行动',1380,665,570,29,19,C.muted,false,'center');
// Outer flow connections, kept in gutters.
line([[290,552],[312,552],[312,225],[335,225]]);line([[312,552],[335,552]]);
line([[500,365],[500,432]],C.green);text('L / QR 的本地候选',513,383,210,29,17,C.green);
line([[1310,656],[1333,656],[1333,217],[1360,217]],C.green);
line([[1333,610],[1360,610]],C.blue);
// Local selection reaches the same command interface; it bypasses the verifier.
line([[865,692],[883,692],[883,735],[1333,735],[1333,656]],C.green);
text('L：本地正式执行；QH / QR：等待期控制',573,739,660,27,18,C.green,false,'center');
// Environment feedback loop.
line([[1970,327],[1987,327],[1987,780],[15,780],[15,225],[30,225]],C.muted);
line([[1970,610],[1987,610]],C.muted,false);
text('物理闭环：无人机运动 + 人员移动 / 灭火 → 环境更新 → 新观测',545,782,1000,32,20,C.muted,false,'center');
// B: gate internals.
text('(b) 门控模型：预估延迟输入与三个动作输出',30,835,1100,40,29,C.ink,true);
box(30,890,1100,390,C.op,C.orange,true);
cell('通信状态 + 历史已完成请求延迟',50,913,360,42,C.blue,'#fff',20);
line([[230,955],[230,969]],C.blue);
cell('预估延迟 D̂（请求前可获得）',50,970,360,49,C.orange,'#fff',21);
cell('当前态势 / 覆盖 / 能量 / 任务进展',50,1033,360,46,C.line,'#fff',19);
cell('RL 候选 / 旧计划有效性 / 调用预算',50,1093,360,46,C.line,'#fff',18.7);
line([[410,994],[441,994],[441,1060],[466,1060]],C.orange);
line([[410,1056],[441,1056]],C.orange,false);line([[410,1116],[441,1116],[441,1060]],C.orange,false);
cell('特征融合\n门控策略 πg\n三分类输出',466,1001,163,119,C.orange,'#fff',23);
cell('L：选择本地 RL\n正式执行 20 步后再次门控',687,916,420,84,C.green,C.gp,22);
cell('QH：请求 LLM + 等待沿用旧计划\n旧计划无效时屏蔽该动作',687,1017,420,84,C.orange,C.bp,20);
cell('QR：请求 LLM + 等待使用本地 RL\n返回后交给指令校验器',687,1118,420,84,C.orange,C.bp,20);
line([[629,1060],[656,1060],[656,958],[687,958]],C.orange);
line([[656,1060],[687,1060]],C.orange);line([[656,1060],[656,1160],[687,1160]],C.orange);
text('预估延迟仅使用当前链路与历史信息，未来真实延迟对门控不可见',50,1160,570,58,18,C.muted);
text('三个动作共同决定“是否请求”和“等待期间用谁”',50,1231,1057,31,22,C.orange,true,'center');
// C: fixed-duration asynchronous timeline.
text('(c) 异步时序：实测校验与固定执行窗口',1160,835,810,40,29,C.ink,true);
box(1160,890,810,390,C.op,C.orange,true);
text('最多一个在途请求；等待期间环境与底层运动持续推进',1180,907,770,33,20,C.muted);
text('t：请求',1190,955,175,30,21,C.ink,true);
text('t + D：返回并校验',1500,955,250,30,21,C.orange,true);
text('t + D + 20',1790,955,160,30,21,C.ink,true);
line([[1200,999],[1946,999]],C.muted);
line([[1200,990],[1200,1007]],C.muted,false);line([[1545,990],[1545,1007]],C.muted,false);line([[1920,990],[1920,1007]],C.muted,false);
cell('请求传输 + 大模型推理 + 回传\n实测总等待 D',1200,1025,345,68,C.blue,C.bp,20);
cell('指令校验器\n输入：真实延迟 D + 返回时状态',1570,1025,350,68,C.orange,'#fff',19);
line([[1545,1059],[1570,1059]],C.orange);
cell('等待阶段\nQH：旧计划 / QR：本地 RL',1200,1112,345,70,C.green,C.gp,20);
cell('固定正式执行 20 步\n采纳：LLM / 拒绝：重算本地 RL',1570,1112,350,70,C.green,C.gp,19);
line([[1745,1093],[1745,1112]],C.orange);
text('下一次门控',1770,1190,160,28,19,C.orange,true,'right');
text('选择 L：t + 20 再门控；选择 QH / QR：t + D + 20 再门控',1180,1226,770,30,19,C.orange,false,'center');
text('正式窗口固定 20 步；超时或失败则回退本地 RL。人员指令遵循实际通信交付，等待续用不延长旧指令硬有效期。',30,1303,1940,28,19,C.muted);
s.speakerNotes.text='依据用户提供的 brain_cerebellum_framework_cn.pdf 及仓库最终方案（2026-11-05）更新。门控与指令校验器为拟议模块，效果待实验验证。门控使用预计端到端等待 D̂；校验器使用已测得的 D。D 定义为请求到返回指挥端的物理步数，已送达观测的年龄是独立输入。L：新本地 RL 20 步；QH：请求并沿用有效旧计划；QR：请求并等待运行 RL。校验器采纳/拒绝整份计划，拒绝重算本地 RL，正式执行 20 步；实际送达执行者延迟仍按统一协议处理。低层 Actor 每物理步运行。决策 Actor 网络尺寸沿用原图。训练集中式 Critic + PPO/GAE，部署只用 Actor。';
await presentation.render();
return {slideId:s.id,shapes:s.shapes.items.length};
}
