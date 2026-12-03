from pathlib import Path
from copy import deepcopy
from zipfile import ZipFile
from hashlib import sha256
import sys
import json
import shutil
from lxml import etree

SKILL = Path('/Users/xiangjutao/.codex/plugins/cache/openai-primary-runtime/documents/26.1026.10807/skills/documents')
sys.path.insert(0, str(SKILL / 'scripts'))
from docx_ooxml_patch import NS, _qn

BASE = Path('/Users/xiangjutao/Desktop/brain/output/forest_fire_project_request_20261106')
REF = Path('/Users/xiangjutao/Library/Containers/com.tencent.xinWeChat/Data/Documents/xwechat_files/wxid_hllq7hmfh08522_40e4/temp/RWTemp/2026-11/d5591e0ef4d12dfd4c739932daa5b06a/空地机器人采算中心.docx')
OUT = BASE / '森林火场人机协同智能决策_重点科技计划项目需求表.docx'

CONTENT = [
    ['森林火场人机协同智能决策关键技术及系统'],
    ['森林防灭火与应急救援'],
    ['关键核心技术攻关'],
    [
        '1.研究森林火场人机协同分层决策技术。面向火势动态蔓延、信息不完备及无人机续航受限等问题，构建大模型高层联合规划与多智能体强化学习低层执行相结合的架构，协同安排无人机侦察、通信中继、回充和地面人员作业任务。',
        '2.研究可变延迟下的大小脑自适应协同技术。综合火情变化、人员通信覆盖、剩余能量、任务进展与历史响应延迟，学习选择本地执行、请求大模型并沿用旧计划、请求大模型并切换本地策略，协调规划收益、等待代价与调用成本。',
        '3.研究异步指令复核与连续执行技术。根据回答返回时的指令年龄和现场变化，判断采纳新计划或重新生成本地计划；建立失联、超时、晚到及任务失效处理机制，使请求等待期间的现场行动持续推进。',
        '4.研制人机协同仿真验证系统。集成火场推演、任务调度、指令通信送达、可视化回放和效果评价功能，在统一观测与执行条件下验证调用时机、等待方式及返回复核的作用。',
    ],
    [
        '1.拟形成智能决策与仿真验证系统1套，支持不少于4架无人机、10名地面人员在100×100栅格场景中协同运行，具备任务下发、轨迹回放和全过程日志功能。',
        '2.拟形成多智能体强化学习执行、三动作调用门控及二动作返回复核模型，完成无有效旧计划、长等待、超时、晚到和失联等情形的功能验证。',
        '3.拟在不少于30个独立测试火场、固定延迟、波动延迟及集中拥塞3类条件下开展评测；统一场景、底层控制和观测协议，以相同调用预算比较自适应、固定及随机混用策略。',
        '4.拟定性能目标：相对纯本地策略，平均累计过火格数降低不低于5%；相对始终请求大模型策略，调用次数减少不低于20%且平均累计过火格数不增加。人员平均通信覆盖率和无人机耗尽数不劣于相应基线，并报告配对差值及95%置信区间。',
        '5.拟申请发明专利1项、软件著作权1项，发表学术论文1～2篇，形成可复现实验数据与技术报告。',
    ],
    [
        '面向森林草原防灭火、应急救援能力建设与生态安全保护需求，本项目研究复杂火场中的无人机与地面人员协同决策，为火情侦察、通信保障及作业调度提供技术支撑。',
        '针对远程推理与通信等待造成的计划滞后问题，研究大模型规划和本地快速控制的协同机制，提高信息不完备、链路波动条件下的行动连续性，为人工智能在应急指挥场景中的应用提供可验证的技术基础。',
    ],
    [
        '1.面向我省林草防火、应急救援与重点林区管理场景，提供协同调度、仿真推演和训练评估工具，为提升火情处置效率与人员通信保障能力提供支撑。',
        '2.形成可与无人机平台、通信装备及应急指挥软件对接的决策模块，带动智能控制、系统集成和仿真测试服务协同发展。',
        '3.拟以软件模块授权、平台集成和技术服务等方式推进转化，先开展仿真验证，再结合实际装备与用户需求组织试点，逐步拓展巡护和其他应急协同场景。',
    ],
    [
        '已建立森林火场仿真与网页可视化平台，具备火势演化、无人机侦察与通信覆盖、人员移动灭火、能量补给等功能；已有任务条件多智能体近端策略优化（MAPPO）执行模型、启发式与强化学习任务分配基线，以及外部智能体联合规划和人员指令通信送达接口。',
        '已完成固定10步模拟延迟下的7组对照预实验，覆盖3个开发场景、21次运行，每次600步。由Codex承担规划与状态门控的方案，相对纯强化学习平均累计过火格数减少8.63%；相对始终请求大模型并沿用旧计划等待的方案，调用次数减少23.33%。全部轨迹已通过归档答案重放核验。',
        '现有结果为小样本开发预实验，尚未完成学习门控及返回复核模型的训练验证。已形成可变延迟下三动作门控与二动作复核方案；后续将完善观测和执行协议，开展独立场景评测及实际链路适配，当前技术基础以仿真研究为主。',
    ],
]

contract = (BASE / 'qa/artifact.md').read_text()
assert sha256(REF.read_bytes()).hexdigest() in contract
shutil.copy2(REF, BASE / 'qa/working-copy.docx')

with ZipFile(BASE / 'qa/working-copy.docx') as z:
    infos = z.infolist()
    parts = {i.filename: z.read(i.filename) for i in infos}

root = etree.fromstring(parts['word/document.xml'])
rows = root.xpath('/w:document/w:body/w:tbl[1]/w:tr', namespaces=NS)

# Remove the final label's tiny first-line offset so its eight characters wrap 4 + 4.
label_indent = rows[7].findall('w:tc', NS)[0].find('w:p/w:pPr/w:ind', NS)
label_indent.attrib.pop(_qn('w', 'firstLine'), None)

def rewrite_paragraph(p, text):
    nodes = p.xpath('.//w:t', namespaces=NS)
    assert nodes
    nodes[0].text = text
    for node in nodes[1:]:
        node.text = ''

for index, (row, texts) in enumerate(zip(rows, CONTENT)):
    cell = row.findall('w:tc', NS)[1]
    existing = cell.findall('w:p', NS)
    patterns = [deepcopy(p) for p in existing]
    for i, text in enumerate(texts):
        if i < len(existing):
            p = existing[i]
        else:
            p = deepcopy(patterns[0])
            for a in list(p.attrib):
                if a.endswith('paraId') or a.endswith('textId'):
                    del p.attrib[a]
            for marker in p.xpath('.//w:bookmarkStart|.//w:bookmarkEnd', namespaces=NS):
                marker.getparent().remove(marker)
            cell.append(p)
        rewrite_paragraph(p, text)
    for extra in existing[len(texts):]:
        cell.remove(extra)
    # Keep each field label with its complete content instead of splitting it across pages.
    trpr = row.find('w:trPr', NS)
    if trpr is None:
        trpr = etree.Element(_qn('w', 'trPr'))
        row.insert(0, trpr)
    if trpr.find('w:cantSplit', NS) is None:
        trpr.append(etree.Element(_qn('w', 'cantSplit')))

parts['word/document.xml'] = etree.tostring(root, xml_declaration=True, encoding='UTF-8', standalone=True)
with ZipFile(OUT, 'w') as z:
    for info in infos:
        z.writestr(info, parts[info.filename])

with ZipFile(REF) as a, ZipFile(OUT) as b:
    changed = [name for name in a.namelist() if a.read(name) != b.read(name)]
assert changed == ['word/document.xml'], changed

(BASE / 'qa/content.json').write_text(json.dumps(CONTENT, ensure_ascii=False, indent=2))
(BASE / 'qa/package-check.json').write_text(json.dumps({'changed_parts':changed,'reference_sha256':sha256(REF.read_bytes()).hexdigest(),'output_sha256':sha256(OUT.read_bytes()).hexdigest(),'characters_by_cell':[sum(map(len, x)) for x in CONTENT]},ensure_ascii=False,indent=2))
print(OUT)
print('Total content characters:', sum(len(p) for cell in CONTENT for p in cell))
