from pathlib import Path
from copy import deepcopy
from zipfile import ZipFile
from hashlib import sha256
import json
from lxml import etree

BASE = Path('/Users/xiangjutao/Desktop/brain/output/forest_fire_project_request_20261106')
SOURCE = BASE / '森林火场人机协同智能决策_重点科技计划项目需求表.docx'
OUT = BASE / '森林火场人机协同_重点科技计划项目需求表_大小脑协同研究版.docx'
QA = BASE / 'qa/research-focus'
QA.mkdir(exist_ok=True)
NS = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}

CONTENT = [
    ['面向森林火场人机协同的大小脑协同决策关键技术研究'],
    ['森林防灭火与应急救援'],
    ['关键核心技术攻关'],
    [
        '1.研究大模型与多智能体强化学习相结合的分层决策机制。面向森林火场中无人机侦察、通信中继与地面人员作业的联合需求，以大模型作为“大脑”开展态势理解、任务分解和团队规划，以强化学习策略作为“小脑”承担无人机局部决策与快速执行，研究高层任务语义向低层行为策略的映射方法，实现团队目标与个体行动的协调。',
        '2.研究大小脑能力互补与自适应协同方法。分析大模型全局推理与强化学习局部响应在不同任务和态势下的适用条件，研究依据任务复杂度、火情变化和执行进展调整决策分工与协同方式的方法，在通信、能量和计算资源约束下兼顾任务效果与决策效率。',
        '3.研究执行反馈驱动的大小脑闭环协同优化机制。围绕高层计划与实际行动之间的偏差，研究基于火情探索、人员覆盖和任务进展的反馈评价方法，区分规划不足、执行受限与任务收益尚未显现等因素，为任务调整和后续决策提供依据；通过对照与消融实验验证反馈对协同效果和跨场景适应能力的作用。',
    ],
    [
        '1.拟形成面向森林火场人机协同的大小脑协同决策框架与方法1套，涵盖分层决策、能力互补与自适应协同、执行反馈与闭环优化，明确各环节的作用及适用条件。',
        '2.拟在不少于30个独立测试火场开展评测，覆盖不同初始火情、人员分布与资源配置；设置启发式、纯强化学习、固定大模型规划及固定混用等对照，开展协同方式与反馈机制的消融研究。',
        '3.拟定任务效果目标：相对纯强化学习策略，平均累计过火格数降低不低于5%，人员平均通信覆盖率不下降，无人机能量耗尽数不增加；在统一场景、观测与执行条件下报告配对差值及95%置信区间。',
        '4.拟定协同效率目标：相对持续调用大模型的策略，大模型调用次数减少不低于20%，且平均累计过火格数不增加；结合实际调用量与计算成本评价协同收益，在相同调用预算下比较自适应协同与固定混用方法。',
        '5.拟申请发明专利1项、软件著作权1项，发表学术论文1～2篇，形成可复现实验数据与研究报告。',
    ],
    [
        '面向森林草原防灭火、应急救援能力建设与生态安全保护需求，本项目研究无人机与地面人员协同中的智能决策问题，为复杂火场下的火情侦察、通信保障和作业调度提供方法支撑。',
        '针对应急任务对全局判断与快速响应的双重需求，研究大模型知识推理与多智能体强化学习自主决策的协同机制，探索高层规划与现场行动相互促进的方法，为人工智能参与复杂应急任务提供可验证的研究基础。',
    ],
    [
        '1.为我省森林防火、应急救援及重点林区管理提供人机协同决策方法，支撑无人机与地面力量的联合调度、任务推演和训练评估。',
        '2.为无人机、应急通信和智能指挥等相关产业提供大小脑协同算法基础，促进通用大模型与行业专用决策模型的结合，推动研究成果向应急应用转化。',
        '3.拟通过算法授权、联合研发与技术服务等方式开展成果转化，在后续装备适配和场景验证的基础上，拓展森林巡护及其他应急协同任务。',
    ],
    [
        '已围绕森林火场人机协同开展大模型任务规划与任务条件多智能体近端策略优化（MAPPO）执行研究，建立了包含火势演化、无人机侦察与通信覆盖、人员移动灭火、能量补给的仿真环境，形成启发式和强化学习任务分配基线，具备比较不同高层规划与低层执行组合的研究条件。',
        '已完成7组策略对照预实验，覆盖3个开发场景、21次运行。在固定10步模拟延迟、每次600步的条件下，由Codex承担规划与状态门控的方案，相对纯强化学习平均累计过火格数减少8.63%；相对始终请求大模型并沿用旧计划等待的方案，调用次数减少23.33%。上述结果为进一步研究大小脑互补与协同提供了初步线索。',
        '已形成自适应调用、执行反馈评价及协同优化的研究方案。现有证据仍来自小样本仿真预实验，学习型协同与反馈模型的效果尚待训练和独立场景验证；后续将围绕协同机制的有效性、收益来源与适用范围开展系统研究。',
    ],
]

with ZipFile(SOURCE) as z:
    infos = z.infolist()
    parts = {i.filename: z.read(i.filename) for i in infos}
root = etree.fromstring(parts['word/document.xml'])
rows = root.xpath('/w:document/w:body/w:tbl[1]/w:tr', namespaces=NS)
assert len(rows) == len(CONTENT) == 8
for row, texts in zip(rows, CONTENT):
    cell = row.findall('w:tc', NS)[1]
    paragraphs = cell.findall('w:p', NS)
    for i, text in enumerate(texts):
        if i < len(paragraphs):
            p = paragraphs[i]
        else:
            p = deepcopy(paragraphs[0])
            for a in list(p.attrib):
                if a.endswith('paraId') or a.endswith('textId'):
                    del p.attrib[a]
            for marker in p.xpath('.//w:bookmarkStart|.//w:bookmarkEnd', namespaces=NS):
                marker.getparent().remove(marker)
            cell.append(p)
        text_nodes = p.xpath('.//w:t', namespaces=NS)
        assert text_nodes
        text_nodes[0].text = text
        for t in text_nodes[1:]:
            t.text = ''
    for p in paragraphs[len(texts):]:
        cell.remove(p)

parts['word/document.xml'] = etree.tostring(root, xml_declaration=True, encoding='UTF-8', standalone=True)
with ZipFile(OUT, 'w') as z:
    for info in infos:
        z.writestr(info, parts[info.filename])

with ZipFile(SOURCE) as a, ZipFile(OUT) as b:
    changed = [name for name in a.namelist() if a.read(name) != b.read(name)]
    assert changed == ['word/document.xml']
    original_root = etree.fromstring(a.read('word/document.xml'))
    for path in ['/w:document/w:body/w:sectPr', '/w:document/w:body/w:p', '//w:tblPr', '//w:tblGrid', '//w:trPr', '//w:tcPr', '//w:tr/w:tc[1]']:
        assert [etree.tostring(n) for n in original_root.xpath(path, namespaces=NS)] == [etree.tostring(n) for n in root.xpath(path, namespaces=NS)], path

fulltext = ''.join(root.xpath('//w:t/text()', namespaces=NS))
assert not any(x in fulltext for x in ['三动作', '二动作', '超时', '晚到', '日志', '接口', '可变延迟'])
assert all(x in fulltext for x in ['大小脑协同', '分层决策', '能力互补', '执行反馈', '拟定任务效果目标', '小样本仿真预实验'])
(QA / 'content.json').write_text(json.dumps(CONTENT, ensure_ascii=False, indent=2))
(QA / 'package-check.json').write_text(json.dumps({'source':str(SOURCE),'source_sha256':sha256(SOURCE.read_bytes()).hexdigest(),'output':str(OUT),'output_sha256':sha256(OUT.read_bytes()).hexdigest(),'changed_parts':changed,'characters_by_cell':[sum(map(len,c)) for c in CONTENT]}, ensure_ascii=False, indent=2))
(QA / 'artifact.md').write_text((BASE / 'qa/artifact.md').read_text() + '''

## User-requested research-focus revision
The user requested emphasizing big-brain/small-brain collaboration itself instead of variable delay and engineering implementation. The original reference remains the visual authority. The immediately preceding output is the working source, retaining its verified row-flow and label repair. All eight right-cell slots are reviewed; the demand name, research contents, assessment, strategic alignment, industry section and foundation are revised. Research contents use 3 paragraphs instead of 4, reusing source patterns. All other package parts and page/table/label structures remain byte-identical to the preceding output. Existing figures remain qualified development-pilot evidence, not trained-model or generalization results. Proposed performance and publication goals remain explicitly prospective.
Content evidence also includes workspace_snapshot/docs/人机协同_反馈归因模型设计与训练方案_20261101.md, which describes planned, unvalidated feedback research. It is not treated as completed work.
''')
print(OUT)
print('Total content characters:', sum(len(p) for c in CONTENT for p in c))
