import fs from 'node:fs/promises';
import {Presentation,PresentationFile} from '@oai/artifact-tool';
import {pathToFileURL} from 'node:url';
const root='/Users/xiangjutao/Desktop/brain'; const skill='/Users/xiangjutao/.codex/plugins/cache/openai-primary-runtime/presentations/26.1026.10807/skills/presentations';
const p=Presentation.create({slideSize:{width:1600,height:900}}); const s=p.slides.add();s.background.fill='#FFFFFF';
function shape(x,y,w,h,fill='#FFFFFF',stroke='#CCD5DF',round=false){return s.shapes.add({geometry:round?'roundRect':'rect',position:{left:x,top:y,width:w,height:h},fill,line:{style:'solid',fill:stroke,width:1.5}})}
function text(x,y,w,h,str,size=17,color='#22364B',bold=false,align='left'){let a=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});a.text=str;a.text.style={typeface:'Arial',fontSize:size,color,bold,alignment:align,verticalAlignment:'middle',insets:0,autoFit:'shrinkText'};return a}
function arrow(x,y,w,h,style='solid',color='#60758A'){s.shapes.add({geometry:'connector',position:{left:x,top:y,width:w,height:h},line:{style,fill:color,width:2.2},tail:{type:'triangle',width:'sm',length:'sm'}})}
function panel(x,y,w,h,title,sub,accent){shape(x,y,w,h,'#FFFFFF','#C8D4DF',true);shape(x,y,7,h,accent,accent);text(x+19,y+12,w-38,25,title,21,accent,true);text(x+19,y+40,w-38,20,sub,13,'#61758A');}
function chain(x,y,width,items,color){let gap=9, box=(width-gap*(items.length-1))/items.length;items.forEach((v,i)=>{let px=x+i*(box+gap);shape(px,y,box,36,'#F6F9FC',color,true);text(px+3,y+2,box-6,32,v,13,'#23384C',false,'center');if(i<items.length-1)arrow(px+box+1,y+18,gap-2,0,'solid',color);});}
text(40,22,1520,43,'Brain–Cerebellum Coordination for Wildfire Response',33,'#172C42',true);text(42,66,1500,25,'LLM planning, distributed task allocation, UAV control and ground operations',16,'#657789');
// Environment
panel(40,125,275,535,'Wildfire environment','Shared simulation and feedback','#A15A2B');
text(60,198,235,64,'STATE / OBSERVATION\nFire map, wind, terrain',17,'#273E52',true);text(60,270,235,74,'TEAM STATE\nUAV positions & energy\nPerson positions & coverage',16);text(60,364,235,67,'INPUTS\nUAV moves\nPersonnel movement',16);text(60,452,235,70,'OUTPUTS\nUpdated fire, team state\ncommunication & metrics',16);shape(61,550,232,64,'#FEF5EA','#E3C6AC',true);text(73,558,208,48,'Fire spread & suppression\n600-step episode',15,'#7D4E2E',true);
// LLM
panel(372,125,500,190,'Brain  ·  LLM planner','High-level reasoning and task advice','#A83376');text(393,190,455,55,'IN   Situation summary, known map, team state\nOUT  Task labels + advice / suggested goals',16);shape(393,252,455,44,'#FCF0F7','#E8B9D0',true);text(405,258,430,30,'Explore · Relay · Recharge   /   priorities & targets',15,'#82325B',true);
// Decision
panel(372,373,500,277,'Decision cerebellum  ·  MAPPO','Shared actor, distributed task choice','#315D9F');text(393,433,455,45,'IN   Local obs, teammates, people, known map\nOUT  Per-UAV task: Explore / Relay / Recharge',15.5);chain(393,493,455,['Entity encoders','Mask pool','MLP 256 / 128','3 logits'],'#7B9FCB');text(395,540,450,22,'ACTOR  ·  independent inference per UAV',13,'#315D9F',true);shape(393,573,455,52,'#EFF5FC','#C2D4E8',true);text(405,578,430,42,'Training only: team state  →  Critic MLP  →  V(s)\nCentralized value / shared team reward',13,'#3A5677');
// executor
panel(930,373,330,277,'Execution cerebellum  ·  MAPPO','Task-conditioned UAV control','#31755D');text(949,433,294,46,'IN   UAV observation + task\n         optional target / advice',15);chain(949,493,294,['Obs + task','MLP ×2','9 logits'],'#8FBBAA');text(951,539,290,28,'OUT   8 directions + hover',15,'#226249',true);shape(949,573,294,52,'#EFF8F3','#BFDBCD',true);text(959,578,274,42,'Training only: team features\nCritic MLP  →  V(s)',13,'#3A6553');
// Personnel
panel(930,125,600,190,'Personnel movement model','Joint planning interface + autonomous operation','#9A6B26');text(950,190,555,72,'IN   Personnel state, known fire map, commands\nOUT  Selected waypoint, route, motion, suppression\nGoal source: external brain / agent or self-selection',16);text(950,272,550,28,'Existing pathfinding and automatic local target selection',14,'#795923');
// directions
arrow(315,216,48,0);arrow(315,512,48,0);arrow(872,507,50,0);arrow(1260,512,25,0);arrow(872,220,48,0,'dashed','#A83376');arrow(1100,650,0,50,'solid','#31755D');arrow(1490,315,0,385,'solid','#9A6B26');text(880,478,42,22,'task',12,'#61758A',false,'center');
// feedback bus
shape(40,708,1490,73,'#F7F9FC','#D6DEE7',true);text(57,719,1455,48,'FEEDBACK   Fire evolution, known maps, energy, coverage, AoI and personnel state inform the next decision window.',16,'#41566B');
text(41,809,1510,57,'Current integration: LLM and RL are selectable high-level modes. Dashed path denotes the intended LLM-to-decision-cerebellum handoff;\nLLM-driven personnel goals require the external joint-planning interface. Label-only mode retains local target resolution and charging protection.',14,'#596D80');
// concept connector from LLM down toward RL
arrow(620,316,0,48,'dashed','#A83376');text(636,329,195,22,'proposed handoff',13,'#A83376');
// output execution to environment / personnel above ground explanatory
text(1293,489,190,53,'UAV physical actions\napply to environment',15,'#34516C');
const png=await p.export({slide:s,format:'png',scale:1});await fs.writeFile(root+'/.slide_build/preview.png',new Uint8Array(await png.arrayBuffer()));
const draft=root+'/.slide_build/draft.pptx';await (await PresentationFile.exportPptx(p)).save(draft);
const {finalizePresentation}=await import(pathToFileURL(skill+'/container_tools/artifact_tool_utils.mjs').href);
await finalizePresentation({workspaceDir:root,candidatePath:draft,finalPath:root+'/output/brain_cerebellum_architecture.pptx',pythonExecutable:'/Users/xiangjutao/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3',integrityValidatorPath:skill+'/container_tools/inspect_presentation_package_integrity.py',layoutValidatorPath:skill+'/container_tools/inspect_presentation_layout_geometry.py',layoutArgs:['--expected-slide-size-emu','15240000,8572500'],explicitTotalSlideCount:1,verifyArtifactToolImport:true,receiptPath:root+'/.slide_build/validation.json'});
