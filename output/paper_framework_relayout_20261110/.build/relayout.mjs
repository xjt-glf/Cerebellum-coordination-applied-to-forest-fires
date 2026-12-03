export default async function({presentation}){
const old=presentation.slides.getItem(0);const s=presentation.slides.add({width:2400,height:1400});s.background.fill='#ffffff';
const C={ink:'#233747',muted:'#677887',blue:'#386c98',bp:'#edf4fa',green:'#38887c',gp:'#edf7f3',orange:'#bc7736',op:'#fff7ec',line:'#becdd7',gray:'#f5f7f8'};let i=0;
function box(x,y,w,h,fill=C.gray,stroke=C.ink,dash=false){return s.shapes.add({name:'frame_'+(++i),geometry:'roundRect',position:{left:x,top:y,width:w,height:h},borderRadius:9,fill,line:{fill:stroke,width:1.8,style:dash?'dashed':'solid'}});}
function txt(t,x,y,w,h,size=23,color=C.ink,bold=false,align='left'){const q=s.shapes.add({name:'text_'+(++i),geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});q.text=t;q.text.style={fontSize:size,typeface:'PingFang SC',color,bold,alignment:align,verticalAlignment:'middle',insets:0,wrap:'none',autoFit:'none'};return q;}
function cell(t,x,y,w,h,stroke=C.blue,fill='#ffffff',size=22){box(x,y,w,h,fill,stroke);return txt(t,x+8,y+4,w-16,h-8,size,C.ink,false,'center');}
function line(pts,c=C.muted,arrow=true,dash=false,width=2){for(let j=0;j<pts.length-1;j++){const a=pts[j],b=pts[j+1],dx=b[0]-a[0],dy=b[1]-a[1],len=Math.hypot(dx,dy);if(!len)continue;const z=s.shapes.add({name:'flow_'+(++i),geometry:'connector',kind:'straight',position:{left:(a[0]+b[0])/2-len/2,top:(a[1]+b[1])/2,width:len,height:0,rotation:Math.atan2(dy,dx)*180/Math.PI},line:{fill:c,width,style:dash?'dashed':'solid'},tail:j===pts.length-2&&arrow?{type:'triangle',width:'sm',length:'sm'}:{type:'none'}});z.bringToFront();}}
function panel(title,x,y,w,h,color,fill,dash=false){box(x,y,w,h,fill,color,dash);txt(title,x+18,y+13,w-36,43,29,color,true);}
function net(x,y,w,h,counts=[3,4,4,3],color=C.green){const cols=counts.map((n,k)=>Array.from({length:n},(_,j)=>[x+k*w/(counts.length-1),y+(j+1)*h/(n+1)]));for(let k=0;k<cols.length-1;k++)for(const a of cols[k])for(const b of cols[k+1])line([a,b],'#adcec6',false,false,1);for(const col of cols)for(const [cx,cy] of col)s.shapes.add({name:'neuron_'+(++i),geometry:'ellipse',position:{left:cx-9,top:cy-9,width:18,height:18},fill:'#ffffff',line:{fill:color,width:1.7}});}
function layer(n,t,x,w,c){txt(n+'  '+t,x,87,w,42,28,c,true,'center');line([[x,137],[x+w,137]],c,false,false,2.8);}
const base='/Users/xiangjutao/Desktop/brain/output/paper_framework_relayout_20261110/.build/';
txt('可变延迟下的大小脑协同决策与执行框架',40,17,1700,47,36,C.ink,true);
box(1900,31,25,19,C.op,C.orange,true);txt('拟议门控与校验模块',1939,20,420,40,22,C.muted);
layer('01','环境层',40,220,C.ink);layer('02','门控层',305,300,C.orange);layer('03','决策层',660,610,C.blue);layer('04','置信度校验层',1320,300,C.orange);layer('05','执行层',1680,680,C.green);
// Environment: retain the original map and three-layer state representation.
panel('动态森林火场',40,165,220,310,C.ink,C.gray);
s.images.add({path:base+'image1.png',position:{left:55,top:246,width:190,height:127},fit:'contain'});
txt('无人机 / 人员\n火势 / 通信 / 能量',55,396,190,62,22,C.muted,false,'center');
panel('环境信息',40,530,220,610,C.ink,C.gray);
cell('物理层',58,620,184,54,C.green,'#ffffff',25);txt('火势、位置、能量',56,682,190,46,21,C.muted,false,'center');
cell('电磁层',58,772,184,54,C.green,'#ffffff',25);txt('链路、覆盖、时延',56,834,190,46,21,C.muted,false,'center');
cell('语义层',58,924,184,54,C.green,'#ffffff',25);txt('任务、目标、进展',56,986,190,46,21,C.muted,false,'center');
line([[150,475],[150,530]]);
// A dedicated narrow gate column.
panel('门控模型',305,165,300,975,C.orange,C.op,true);
txt('输入',325,239,260,35,24,C.orange,true);
cell('预估延迟 D̂',325,288,260,61,C.orange,'#ffffff',27);
txt('当前链路 + 历史请求\n仅使用请求前可知信息',325,360,260,66,21,C.muted,false,'center');
cell('t 时刻态势\n本地候选 / 旧计划状态',325,447,260,80,C.orange,'#ffffff',22);
line([[455,527],[455,565]],C.orange);
cell('三动作策略',346,565,218,65,C.orange,'#ffffff',26);
line([[455,630],[455,664]],C.orange);
txt('输出：选择一个完整动作',325,674,260,38,22,C.orange,true,'center');
cell('① L：不请求大模型\n本地 RL 正式执行 20 步',325,731,260,96,C.green,C.gp,21.5);
cell('② QH：请求大模型\n等待期间沿用有效旧计划',325,853,260,96,C.blue,C.bp,21.5);
cell('③ QR：请求大模型\n等待期间使用本地 RL',325,975,260,96,C.blue,C.bp,21.5);
txt('旧计划无效时屏蔽 QH',325,1090,260,31,20,C.muted,false,'center');
line([[260,810],[281,810],[281,480],[305,480]]);
// LLM: retain user's three input boxes and original model illustration.
panel('大模型任务规划器（大脑）',660,165,610,590,C.blue,C.bp);
txt('输入',680,230,120,35,22,C.blue,true,'center');
cell('物理层',680,294,115,53,C.blue,'#dfecf8',24);cell('电磁层',680,384,115,53,C.blue,'#dfecf8',24);cell('语义层',680,474,115,53,C.blue,'#dfecf8',24);
line([[795,320],[813,320],[813,409],[832,409]],C.blue);line([[795,410],[832,410]],C.blue);line([[795,500],[813,500],[813,409]],C.blue,false);
s.images.add({path:base+'image3.png',position:{left:837,top:348,width:112,height:105},fit:'contain'});
txt('联合任务规划',815,468,147,37,22,C.blue,false,'center');
line([[949,409],[972,409]],C.blue);
const tx=980,tw=270,split=1072,ty=236,rh=38;
box(tx,ty,tw,450,'#ffffff',C.blue);
txt('任务标签',tx+6,ty+3,82,34,19,C.blue,true,'center');txt('任务建议',split+3,ty+3,173,34,19,C.blue,true,'center');
line([[tx,ty+40],[tx+tw,ty+40]],C.line,false, false,1.2);
let yy=ty+40;
function group(t){box(tx+1,yy,tw-2,26,C.bp,C.bp);txt(t,tx+8,yy,tw-16,26,18,C.blue,true);yy+=26;}
function row(a,b){txt(a,tx+8,yy,78,rh,18.5);txt(b,split+8,yy,166,rh,18.5);line([[tx,yy+rh],[tx+tw,yy+rh]],C.line,false,false,.7);yy+=rh;}
group('无人机');row('探索','区域 / 目标坐标');row('巡查','火点 / 巡查半径');row('通信中继','覆盖人员 / 驻留点');row('充电','补给站选择');
group('地面人员');row('移动','目标点 / 航点');row('灭火围控','火点 / 接近方向');row('驻留','当前位置保持');row('撤退','撤离目标 / 路径');row('自主','恢复本地策略');
line([[split,ty],[split,ty+40]],C.line,false,false,1);
txt('输出：无人机任务 + 人员指令的结构化联合计划',680,707,570,30,22,C.blue,false,'center');
// Local RL: policy-network schematic, with true three-way task output.
panel('本地强化学习决策模型',660,810,610,330,C.green,C.gp);
txt('输入',681,884,130,31,22,C.green,true,'center');cell('当前态势\n团队 / 人员\n区域特征',681,930,130,118,C.green,'#ffffff',21);
txt('共享策略网络',827,884,208,31,22,C.green,true,'center');net(846,925,160,125,[3,4,3]);line([[811,989],[837,989]],C.green);
txt('输出任务标签',1046,884,206,31,22,C.green,true,'center');cell('探索',1061,931,189,42,C.green,'#ffffff',22);cell('通信中继',1061,986,189,42,C.green,'#ffffff',22);cell('充电',1061,1041,189,42,C.green,'#ffffff',22);line([[1015,988],[1061,988]],C.green);
txt('窗口开始时更新任务，目标由任务接口解析',681,1094,569,30,21,C.muted,false,'center');
// Confidence checks: no gate based on future realised delay.
panel('指令置信度评估',1320,165,300,975,C.orange,C.op,true);
txt('指令校验器',1340,223,260,33,22,C.orange,false,'center');
txt('输入：返回时可知的信息',1340,290,260,32,21,C.orange,true,'center');
cell('真实延迟 D\n返回后测得',1340,343,260,94,C.orange,'#ffffff',27);
cell('(t + D) 时刻态势',1340,462,260,63,C.orange,'#ffffff',23);
cell('大模型指令\n本地 RL 候选指令',1340,550,260,84,C.orange,'#ffffff',22);
cell('等待期执行进展',1340,659,260,60,C.orange,'#ffffff',22);
line([[1470,719],[1470,751]],C.orange);
cell('判断指令是否值得采纳',1340,751,260,67,C.orange,'#ffffff',21);
line([[1470,818],[1470,850]],C.orange);
cell('采纳\n新 LLM 联合计划',1340,850,260,92,C.blue,C.bp,25);
cell('拒绝\n按当前状态重算本地 RL',1340,975,260,92,C.green,C.gp,21.5);
txt('两种结果均正式执行 20 步',1340,1093,260,30,20,C.orange,true,'center');
// Execution: explicit left input / network / right output.
panel('执行小脑：无人机运动控制',1680,165,680,590,C.green,C.gp);
txt('输入',1700,238,205,37,25,C.green,true,'center');txt('PPO / MAPPO Actor',1940,238,222,37,23,C.green,true,'center');txt('输出',2190,238,150,37,25,C.green,true,'center');
cell('任务标签\n任务建议 / 目标',1700,306,205,88,C.green,'#ffffff',24);
cell('局部 / 粗粒度地图',1700,418,205,63,C.green,'#ffffff',21);
cell('自身位置 / 能量',1700,505,205,63,C.green,'#ffffff',22);
line([[1905,350],[1922,350],[1922,436],[1940,436]],C.green);line([[1905,449],[1922,449],[1922,436]],C.green,false);line([[1905,536],[1922,536],[1922,436]],C.green,false);
net(1951,338,200,206,[3,4,4,3]);txt('输入层  隐藏层 × 2  输出层',1934,569,233,31,17,C.muted,false,'center');
line([[2160,436],[2190,436]],C.green);
cell('9 个离散动作\n八方向移动\n+ 悬停',2190,354,150,162,C.green,'#ffffff',23);
cell('建议被采纳：按目标运动\n本地模式：按任务自主运动',1700,638,640,82,C.green,'#ffffff',24);
txt('LayerNorm + MLP；执行时使用冻结 Actor，每物理步输出动作',1710,588,620,30,20,C.muted,false,'center');
// Personnel: input / deterministic rules / output, no neural diagram.
panel('地面人员运动模型',1680,810,680,330,C.blue,C.bp);
txt('输入',1700,884,205,31,23,C.blue,true,'center');txt('规则与路径规划',1940,884,222,31,23,C.blue,true,'center');txt('输出',2190,884,150,31,23,C.blue,true,'center');
cell('已送达的人员指令\n本地火情 / 自身状态\n通信覆盖状态',1700,934,205,131,C.blue,'#ffffff',21);
cell('指令 / 自主模式选择\n作业点与路径规划\n避险及灭火规则',1940,934,222,131,C.blue,'#ffffff',21);
cell('移动 / 驻留\n灭火 / 撤离\n状态反馈',2190,934,150,131,C.blue,'#ffffff',23);
line([[1905,999],[1940,999]],C.blue);line([[2162,999],[2190,999]],C.blue);
txt('有效指令送达后执行；其他情况下按本地规则自主行动',1700,1094,640,30,21,C.muted,false,'center');
// Inter-layer routes: clean dedicated gutters and a local bypass under validation.
line([[605,410],[660,410]],C.blue);txt('②③',607,367,50,30,19,C.blue,false,'center');
line([[605,780],[630,780],[630,989],[660,989]],C.green);txt('①③',608,1010,50,30,19,C.green,false,'center');
line([[1270,410],[1320,410]],C.blue);txt('返回',1271,366,48,32,18,C.blue,false,'center');
line([[1270,989],[1293,989],[1293,593],[1320,593]],C.green);txt('候选',1271,1005,49,30,18,C.green,false,'center');
line([[1620,896],[1650,896],[1650,350],[1680,350]],C.blue);
line([[1650,999],[1680,999]],C.blue);line([[1650,896],[1650,999]],C.blue,false);
line([[1620,1021],[1650,1021],[1650,999]],C.green);
// Carry local and old-plan control through the execution interface while a request is in flight.
line([[1270,1110],[1293,1110],[1293,1187],[1650,1187],[1650,1021]],C.green,true,true);
txt('本地执行 / 等待期控制直达执行接口',1160,1200,670,35,22,C.green,false,'center');
// Physical environment feedback and next gate semantics.
line([[2360,436],[2381,436],[2381,1273],[18,1273],[18,320],[40,320]],C.muted,true,false,2);
line([[2360,999],[2381,999]],C.muted,false);
txt('环境更新与执行反馈：无人机运动、人员移动与灭火持续推进',670,1280,1200,38,23,C.muted,false,'center');
txt('正式执行固定 20 步：L 在 t + 20 再次门控；QH / QR 等待 D 步并校验后，在 t + D + 20 再次门控',40,1340,2320,34,23,C.ink,false,'center');
s.speakerNotes.text='基于用户2026-11-10修改的可变延迟大小脑协同框架.pptx重排，保留物理层、电磁层、语义层输入和原始火场图、大模型图示。无人机标签与建议依据webapp/brains.py及task_spec；人员指令依据webapp/personnel_control.py：move、contain、hold、retreat、auto。执行小脑根据lowlevel/models.py为PPO/MAPPO训练后的共享Actor：LayerNorm+两层MLP，输出9离散动作。节点只表示网络层级，不表示神经元精确数量。原稿本地决策中的Target Q训练图更换为策略网络示意，以匹配既定MAPPO方案。门控使用预估延迟，指令校验器使用返回时实测延迟，整份联合计划二选一。采纳/拒绝后的正式窗口均20步。QH等待期续用有效旧计划，QR等待期使用本地RL，最多一份在途请求；超时/失败回退本地RL，旧计划硬有效期与充电保护仍有效。人员自主规则仍受实际交付、覆盖与有效期约束。所有延迟和20步按同一物理步口径。门控与校验为拟议模块，未声称实验有效。';
old.delete();await presentation.render();return{slideId:s.id,shapes:s.shapes.items.length};
}
