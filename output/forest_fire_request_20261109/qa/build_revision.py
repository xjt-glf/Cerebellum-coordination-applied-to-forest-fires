from pathlib import Path
from copy import deepcopy
from zipfile import ZipFile
from hashlib import sha256
import json
import sys
from lxml import etree

BASE = Path('/Users/xiangjutao/Desktop/brain/output/forest_fire_request_20261109')
QA = BASE / 'qa'
SOURCE = Path('/Users/xiangjutao/Desktop/brain/output/forest_fire_project_request_20261106/森林火场人机协同_重点科技计划项目需求表_大小脑协同研究版.docx')
FOUNDATION = Path('/Users/xiangjutao/Library/Containers/com.tencent.xinWeChat/Data/Documents/xwechat_files/wxid_hllq7hmfh08522_40e4/temp/drag/第三部分  申报单位研究基础.docx')
OUT = BASE / '森林火场通导随动部署与大小脑协同_项目需求表_教师意见修订版.docx'
SKILL = Path('/Users/xiangjutao/.codex/plugins/cache/openai-primary-runtime/documents/26.1104.22356/skills/documents')
sys.path.insert(0, str(SKILL / 'scripts'))
from docx_ooxml_patch import NS, _qn

LINKS = {
    'FirstNet': 'https://firstnet.gov/newsroom/blog/firstnet-deployables-provide-demand-coverage-public-safety',
    'RESPOND-A': 'https://cordis.europa.eu/project/id/883371',
    '《关于加强极端场景应急通信能力建设的意见》': 'https://sdca.miit.gov.cn/zwgk/zcwj/wjfb/art/2025/art_84ba5783df894978990c53708f998572.html',
}

CONTENT = [
    ['面向森林火场的通导随动部署与大小脑协同决策关键技术研究'],
    ['应急通信导航保障与森林防灭火'],
    ['关键核心技术攻关'],
    [
        '1.研究面向救援人员的通导资源随动部署方法。针对山地林区遮挡严重、人员分散移动与网络覆盖不足等问题，建立人员位置、作业任务与通信导航需求的关联模型，联合优化无人机部署位置、服务对象和中继接替，使通导资源随队伍移动与任务变化动态调整，保障人员位置回传、指挥信息交互和导航辅助。',
        '2.研究支撑“网随人动”的大小脑协同决策机制。在已有随动组网研究基础上，以大模型统筹火场态势、人员任务和通导保障优先级，以强化学习策略快速调整无人机驻留位置与运动行为，研究全局部署规划与局部动态响应的协同方法，协调侦察、中继和补给任务，提升人员持续作业过程中的通导保障能力。',
        '3.研究面向保障效果的反馈与协同优化方法。利用人员覆盖、连续失联、任务进展和剩余能量等反馈，分析规划与实际保障效果之间的偏差，研究薄弱区域识别、任务调整与大小脑自适应协同，提高分队分散、汇合、转移及无人机补给接替过程中的服务连续性，兼顾通导保障、救援任务效果与决策成本。',
    ],
    [
        '1.拟形成面向救援人员的通导随动部署与大小脑协同决策方法1套，覆盖需求感知、部署规划、局部执行和反馈优化，支撑人员通信、位置回传与导航辅助业务。',
        '2.拟在不少于30个独立场景开展评测，覆盖队伍分散、汇合、转移及中继补给接替；在相同无人机数量、观测和执行条件下，与既有随动部署、纯强化学习及固定大小脑协同等方法进行对照。',
        '3.拟定保障目标：相对既有随动部署基线，人员平均通信覆盖率提高不低于5个百分点，按场景统计的最长连续失联时长均值降低不低于20%；同步评价位置回传成功率、导航辅助服务可用率和无人机能量耗尽情况。',
        '4.拟定协同效率目标：相对持续调用大模型的策略，调用次数减少不低于20%，且人员平均通信覆盖率不下降、平均累计过火格数不增加；通过同预算对照与消融实验分析协同收益。',
        '5.拟申请发明专利1项、软件著作权1项，发表学术论文1～2篇，形成可复现实验数据与研究报告。',
    ],
    [
        '国际方面：美国FirstNet利用系留无人机空中基站与卫星回传补充应急通信覆盖；欧盟RESPOND-A围绕5G、无人机协同及定位跟踪，研究救援人员的持续连接与态势感知。二者分别为机动通信覆盖、人员定位与多技术协同保障提供对标对象。',
        '国家需求方面：工业和信息化部等十四部门《关于加强极端场景应急通信能力建设的意见》明确部署无人机空中通信、定位导航及人工智能等技术研发。本项目面向山地林区和灾后网络受损环境，服务前突救援人员保底通信、位置掌握与协同指挥需求。',
        '本项目重点：在“网随人动”的通导随动部署基础上，研究大小脑协同对人员任务与保障需求的联合理解和动态决策，围绕队伍移动时的覆盖连续性、中继轮换与资源约束开展验证，形成面向我国森林应急救援业务的智能通导保障方法。',
    ],
    [
        '1.面向我省林区救援与应急通信保障需求，提高人员移动、队伍分散和网络受损条件下的通信与导航服务能力，为现场指挥和协同作业提供支撑。',
        '2.为应急无人机、通导一体化终端和指挥平台提供随动部署与智能决策方法，带动相关装备、算法和测试服务发展。',
        '3.依托既有研究及示范基础，通过联合研发、技术许可和应用验证推进成果转化，逐步拓展至森林巡护、地震与洪涝等应急场景。',
    ],
    [
        '北京邮电大学在应急指挥通信网络、通导一体化组网与边缘智能等领域具有长期研究积累。相关团队依托网络与交换技术全国重点实验室、应急管理部相关重点实验室及泛网无线通信教育部重点实验室等平台，具备5G物联网综合测试、无线分布式存储和开放无线通信试验条件，形成了理论研究、算法设计、装备验证与场景应用相衔接的科研基础。',
        '王莉教授长期从事应急通信网络与智能决策研究，主持国家级、省部级及企业科研项目28项，牵头的国家重点研发计划项目“山地茂密林区等恶劣环境的应急指挥通信网络及终端装备”已结题。发表SCI论文100余篇，申请或授权国家发明专利100余项，获中国通信学会自然科学一等奖、中国电子学会科技进步一等奖、中国指挥与控制学会科学技术一等奖等多项奖励。',
        '团队围绕“网随人动”，形成按需覆盖的通导组网与快速接入、多跳传存协同与可靠传输、带宽自适应传算联动与智能决策等系列成果，相关技术应用于华为鼎桥、海能达等企业的15型装备，编制应急通信行业标准2项；在内蒙古阿尔山、广东鼎湖山、云南轿子雪山等典型林区开展通信测试与救援应用示范。这些积累为进一步开展通导随动部署与大小脑协同研究提供了理论、装备、人才和场景支撑。',
    ],
]

with ZipFile(SOURCE) as z:
    infos = z.infolist()
    original = {i.filename: z.read(i.filename) for i in infos}
parts = dict(original)
root = etree.fromstring(parts['word/document.xml'])
rows = root.xpath('/w:document/w:body/w:tbl[1]/w:tr', namespaces=NS)

for row, texts in zip(rows, CONTENT):
    cell = row.findall('w:tc', NS)[1]
    existing = cell.findall('w:p', NS)
    for i, text in enumerate(texts):
        if i < len(existing):
            p = existing[i]
        else:
            p = deepcopy(existing[0])
            for a in list(p.attrib):
                if a.endswith('paraId') or a.endswith('textId'):
                    del p.attrib[a]
            for marker in p.xpath('.//w:bookmarkStart|.//w:bookmarkEnd', namespaces=NS):
                marker.getparent().remove(marker)
            cell.append(p)
        nodes = p.xpath('.//w:t', namespaces=NS)
        assert nodes
        nodes[0].text = text
        for n in nodes[1:]:
            n.text = ''
    for p in existing[len(texts):]:
        cell.remove(p)

# Embed traceable official sources without adding a separate reference page to the form.
REL_NS = 'http://schemas.openxmlformats.org/package/2006/relationships'
R_NS = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
relroot = etree.fromstring(parts['word/_rels/document.xml.rels'])
existing_ids = {r.get('Id') for r in relroot}
for j, (label, target) in enumerate(LINKS.items(), 1):
    rid = f'rIdTeacherSource{j}'
    assert rid not in existing_ids
    relation = etree.SubElement(relroot, f'{{{REL_NS}}}Relationship')
    relation.attrib.update({'Id':rid, 'Type':R_NS + '/hyperlink', 'Target':target, 'TargetMode':'External'})
    matches = [t for t in root.xpath('//w:t', namespaces=NS) if label in (t.text or '')]
    assert len(matches) == 1, label
    t = matches[0]
    run = t.getparent()
    p = run.getparent()
    before, after = t.text.split(label, 1)
    index = p.index(run)
    rpr = run.find('w:rPr', NS)
    def make_run(value):
        new = etree.Element(_qn('w','r'))
        if rpr is not None:
            new.append(deepcopy(rpr))
        txt = etree.SubElement(new, _qn('w','t'))
        txt.text = value
        return new
    p.remove(run)
    additions = []
    if before:
        additions.append(make_run(before))
    link = etree.Element(_qn('w','hyperlink'))
    link.set(f'{{{R_NS}}}id',rid)
    linked_run = make_run(label)
    linked_rpr = linked_run.find('w:rPr',NS)
    if linked_rpr is None:
        linked_rpr = etree.Element(_qn('w','rPr'))
        linked_run.insert(0,linked_rpr)
    underline = etree.SubElement(linked_rpr,_qn('w','u'))
    underline.set(_qn('w','val'),'single')
    link.append(linked_run)
    additions.append(link)
    if after:
        additions.append(make_run(after))
    for offset, element in enumerate(additions):
        p.insert(index+offset,element)

parts['word/document.xml'] = etree.tostring(root, xml_declaration=True, encoding='UTF-8', standalone=True)
parts['word/_rels/document.xml.rels'] = etree.tostring(relroot, xml_declaration=True, encoding='UTF-8', standalone=True)
with ZipFile(OUT, 'w') as z:
    for info in infos:
        z.writestr(info,parts[info.filename])

changed = [name for name in original if original[name] != parts[name]]
assert set(changed) == {'word/document.xml','word/_rels/document.xml.rels'}
oldroot = etree.fromstring(original['word/document.xml'])
for path in ['/w:document/w:body/w:sectPr','/w:document/w:body/w:p','//w:tblPr','//w:tblGrid','//w:trPr','//w:tcPr','//w:tr/w:tc[1]']:
    assert [etree.tostring(n) for n in oldroot.xpath(path,namespaces=NS)] == [etree.tostring(n) for n in root.xpath(path,namespaces=NS)], path
fulltext = ''.join(root.xpath('//w:t/text()',namespaces=NS))
assert not any(x in fulltext for x in ['清华','星网','辰安','中信科','可变延迟','Codex','国际领先'])
assert all(x in fulltext for x in ['网随人动','通导随动部署','王莉','15型装备','28项','拟定保障目标'])

(QA/'content.json').write_text(json.dumps(CONTENT,ensure_ascii=False,indent=2))
(QA/'source-map.json').write_text(json.dumps({
    'foundation_document':str(FOUNDATION),
    'foundation_document_sha256':sha256(FOUNDATION.read_bytes()).hexdigest(),
    'foundation_evidence':{'platforms':'source rendered page 13','projects_and_counts':'pages 4 and 9','awards':'page 10','follow_person_network_and_equipment':'pages 10 and 11','forest_demonstrations':'page 7'},
    'external_sources':LINKS,
    'cross_check_award':'https://www.china-cic.cn/upload/202505/12/75de2c4fa0f44aeda07b02048f77786a.pdf',
    'source_boundaries':['Foundation statistics are taken from the supplied proposal, not presented as a new institutional census.','No claims of international priority or superiority.','Navigation is proposed service scope; it is not claimed to have been measured in the existing forest-fire simulator.','Five percentage-point coverage and twenty-percent outage reduction are drafting targets, not completed results.']
},ensure_ascii=False,indent=2))
(QA/'package-check.json').write_text(json.dumps({'source_sha256':sha256(SOURCE.read_bytes()).hexdigest(),'output_sha256':sha256(OUT.read_bytes()).hexdigest(),'changed_parts':changed,'content_characters':[sum(map(len,c)) for c in CONTENT]},ensure_ascii=False,indent=2))
print(OUT)
print('Characters by field:',[sum(map(len,c)) for c in CONTENT])
print('Total content characters:',sum(len(p) for c in CONTENT for p in c))
