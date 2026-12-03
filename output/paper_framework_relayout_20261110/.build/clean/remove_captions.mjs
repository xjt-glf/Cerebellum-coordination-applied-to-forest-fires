import fs from 'node:fs/promises';
import {FileBlob,PresentationFile} from '/Users/xiangjutao/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const root='/Users/xiangjutao/Desktop/brain/output/paper_framework_relayout_20261110';
const p=await PresentationFile.importPptx(await FileBlob.load(root+'/deliverables/可变延迟大小脑协同框架_五层重排版.pptx'));
const prefixes=['无人机 / 人员','火势、位置、能量','链路、覆盖、时延','任务、目标、进展','当前链路 + 历史请求','旧计划无效时屏蔽','联合任务规划','输出：无人机任务 + 人员指令的结构化联合计划','窗口开始时更新任务','两种结果均正式执行','输入层  隐藏层','采纳：跟随新建议','LayerNorm + MLP','有效指令送达后执行','本地 RL 直接执行','环境更新与执行反馈','正式执行固定 20 步'];
const removed=[];const s=p.slides.getItem(0);
for(const q of [...s.shapes.items]){const t=q.text.toString().trim();const r=q.position;if(prefixes.some(x=>t.startsWith(x))){removed.push(t);q.delete();continue;}if(!t&&Math.abs(r.left-1700)<2&&Math.abs(r.top-638)<2&&Math.abs(r.width-640)<2&&Math.abs(r.height-82)<2){q.delete();removed.push('[执行小脑底部说明框]');}}
const ppt=await PresentationFile.exportPptx(p);await ppt.save(root+'/.build/clean/candidate.pptx');
const png=await p.export({slide:s,format:'png',scale:1});await fs.writeFile(root+'/.build/clean/preview.png',new Uint8Array(await png.arrayBuffer()));
await fs.writeFile(root+'/.build/clean/removed.json',JSON.stringify(removed,null,2));console.log(JSON.stringify({removed,remaining:s.shapes.items.length}));
