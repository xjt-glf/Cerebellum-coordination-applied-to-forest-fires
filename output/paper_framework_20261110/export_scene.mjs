import fs from 'node:fs';
import build from './build_framework.mjs';
const elements=[];
const collection={items:elements,add(config){const o={...config,text:config.text||'',bringToFront(){}};let value='';let style={};let wrapper={toString:()=>value};Object.defineProperty(wrapper,'style',{get:()=>style,set:v=>style=v});Object.defineProperty(o,'text',{get:()=>wrapper,set:v=>value=String(v)});o.snapshot=()=>({...config,text:value,style});elements.push(o);return o;}};
const slide={shapes:collection,background:{},images:{add(c){elements.push({snapshot:()=>({kind:'image',...c})});}},speakerNotes:{}};
await build({presentation:{slides:{add(){return slide}},async render(){}}});
const scene=elements.map(e=>e.snapshot());
for(const e of scene){if(e.text==='采纳：新 LLM 计划 20 步'||e.text==='拒绝：重算本地 RL 20 步'){e.text=e.text.startsWith('采纳')?'采纳\n新 LLM 计划 20 步':'拒绝\n重算本地 RL 20 步';e.style.fontSize=19;}
if(e.text==='L：本地正式执行；QH / QR：等待期控制')e.text='本地 RL 直达执行接口：L 正式执行 / QR 等待执行';}
fs.writeFileSync(new URL('./scene.json',import.meta.url),JSON.stringify(scene,null,2));
