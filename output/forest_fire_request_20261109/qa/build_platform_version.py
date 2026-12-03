from pathlib import Path
from copy import deepcopy
from zipfile import ZipFile
from hashlib import sha256
import json
from lxml import etree

BASE = Path('/Users/xiangjutao/Desktop/brain/output/forest_fire_request_20261109')
QA = BASE / 'qa/platform-version'
QA.mkdir(exist_ok=True)
SOURCE = BASE / '森林火场通导随动部署与大小脑协同_项目需求表_教师意见修订版.docx'
OUT = BASE / '森林扑火调度与通导随动组网智能平台_项目需求表.docx'
REFERENCE = Path('/Users/xiangjutao/Desktop/brain/output/forest_fire_project_request_20261106/qa/working-copy.docx')
NS = {'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
assert sha256(REFERENCE.read_bytes()).hexdigest() == '8c4f551e338c4efe1ff6c37be1b093106df099b0bcb61ea48f60341c91eab7e6'

content = json.loads((BASE / 'qa/content.json').read_text())
content[0] = ['森林扑火调度与通导随动组网智能平台']
content[1] = ['森林防灭火与应急通信导航保障']
content[3] = [
    '1.研制大小脑协同的扑火调度智能体。融合火情、人员位置和任务状态，生成无人机侦察、通信中继、补给接替与地面扑火力量协同调度方案，通过大模型全局规划和强化学习快速执行，提高任务分配与动态调整能力。',
    '2.实现面向扑火人员的通导随动组网。根据队伍移动、分散作业和通信需求，动态调整无人机部署位置、服务对象和中继接替安排，使通信覆盖随人员和任务变化持续调整，保障指挥信息传递、人员位置回传与导航辅助。',
    '3.建立森林扑火调度与通导随动组网智能平台。集成火场态势展示、扑火力量调度、通导资源部署和任务执行反馈，实现调度智能体与随动组网联动，通过平台与现场信息交互，完成保障薄弱区域识别、部署方案调整及任务效果评估。',
]
content[4] = [
    '1.建成森林扑火调度与通导随动组网智能平台1套，具备火场态势展示、扑火任务分配、无人机通导部署、任务下发、执行反馈与效果评估功能。',
    '2.具备不少于4架无人机与10名地面人员的协同调度能力，支持侦察、中继、补给3类无人机任务及人员任务下发，完成不少于30个独立火场仿真场景的功能与性能验证。',
    '3.拟定通导保障目标：相对同资源配置的既有随动部署方案，人员平均通信覆盖率提高不低于5个百分点，按场景统计的最长连续失联时长均值降低不低于20%；具备人员位置回传和导航辅助功能。',
    '4.拟定智能调度目标：相对持续调用大模型的策略，大模型调用次数减少不低于20%，且人员平均通信覆盖率不下降、平均累计过火格数不增加。',
    '5.申请发明专利1项、软件著作权1项，发表学术论文1～2篇。',
]
content[5][2] = '本项目拟建立森林扑火调度与通导随动组网智能平台，将火场态势、扑火力量和通导资源统一组织，结合大小脑协同调度与“网随人动”保障，提高队伍移动、中继轮换和多点作业条件下的通信连续性与扑火协同能力。'
content[6] = [
    '1.通过平台建设，提升我省森林火场人员调度、无人机部署和通导保障能力，为扑火力量协同作业、现场指挥与人员安全保障提供支撑。',
    '2.促进应急无人机、通导一体化终端与指挥软件协同应用，带动智能调度、随动组网和应急通信相关装备及服务发展。',
    '3.面向林草防火部门、消防救援队伍和重点林区，开展平台应用验证、系统集成及技术服务，逐步拓展森林巡护和其他应急救援场景。',
]
content[7][2] = content[7][2].replace('这些积累为进一步开展通导随动部署与大小脑协同研究提供了理论、装备、人才和场景支撑。', '这些积累为扑火调度智能体研制、通导随动组网能力形成及平台建设提供了理论、装备、人才和场景支撑。')

with ZipFile(SOURCE) as z:
    infos = z.infolist()
    original = {i.filename:z.read(i.filename) for i in infos}
parts = dict(original)
root = etree.fromstring(parts['word/document.xml'])
oldroot = deepcopy(root)
rows = root.xpath('/w:document/w:body/w:tbl[1]/w:tr',namespaces=NS)
for ri,(row,texts) in enumerate(zip(rows,content)):
    cell = row.findall('w:tc',NS)[1]
    paragraphs = cell.findall('w:p',NS)
    assert len(paragraphs) == len(texts)
    for pi,(p,text) in enumerate(zip(paragraphs,texts)):
        current = ''.join(p.xpath('.//w:t/text()',namespaces=NS))
        if current == text:
            continue
        assert not p.xpath('.//w:hyperlink',namespaces=NS), (ri,pi)
        nodes=p.xpath('.//w:t',namespaces=NS)
        nodes[0].text=text
        for t in nodes[1:]:
            t.text=''

parts['word/document.xml']=etree.tostring(root,encoding='UTF-8',xml_declaration=True,standalone=True)
with ZipFile(OUT,'w') as z:
    for i in infos:
        z.writestr(i,parts[i.filename])
changed=[n for n in parts if parts[n]!=original[n]]
assert changed==['word/document.xml']
for path in ['/w:document/w:body/w:sectPr','/w:document/w:body/w:p','//w:tblPr','//w:tblGrid','//w:trPr','//w:tcPr','//w:tr/w:tc[1]','//w:hyperlink']:
    assert [etree.tostring(n) for n in oldroot.xpath(path,namespaces=NS)] == [etree.tostring(n) for n in root.xpath(path,namespaces=NS)],path
text=''.join(root.xpath('//w:t/text()',namespaces=NS))
assert '关键技术研究' not in text
assert all(s in text for s in ['扑火调度智能体','通导随动组网智能平台1套','王莉','15型装备'])
assert not any(s in text for s in ['清华','辰安','星网','可变延迟'])

(QA/'content.json').write_text(json.dumps(content,ensure_ascii=False,indent=2))
(QA/'package-check.json').write_text(json.dumps({'source':str(SOURCE),'source_sha256':sha256(SOURCE.read_bytes()).hexdigest(),'output':str(OUT),'output_sha256':sha256(OUT.read_bytes()).hexdigest(),'changed_parts':changed,'characters_by_field':[sum(map(len,c)) for c in content]},ensure_ascii=False,indent=2))
(QA/'artifact.md').write_text((BASE/'qa/artifact.md').read_text()+f'''

## Platform-oriented revision requested by user
Working source: {SOURCE}
SHA256: {sha256(SOURCE.read_bytes()).hexdigest()}
The original WeChat temporary template has expired. The retained working-copy.docx has been verified byte-for-byte by its original SHA256 and used for comparison. The user now requests a named platform and matching the sample's deliverable/function/acceptance style. Name changed to 森林扑火调度与通导随动组网智能平台. The agent is a core component; big/small-brain coordination is the technical approach; mobile communication/navigation networking is a platform capability. Research contents are recast as three outcome-oriented items: develop the dispatch agent, implement follow-person networking, build the integrated platform. Metrics emphasize the platform, functions, scale and proposed performance. Completed institutional foundations and official benchmark paragraphs/links remain unchanged except the final project-support sentence. No new awards, affiliations, completed field deployment or measured improvements are asserted. Four UAVs and ten personnel are proposed platform scale already present in the prior project record; thirty scenarios are prospective simulation validation. Source style, page geometry, table, labels, existing relations and all non-document package parts remain byte-identical. All target numbers remain proposal targets.
''')
print(OUT)
print('Total characters:',sum(len(p) for c in content for p in c))
