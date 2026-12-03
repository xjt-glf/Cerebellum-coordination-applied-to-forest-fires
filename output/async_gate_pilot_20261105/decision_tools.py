"""Transport and JSON formatting only; every choice is explicitly supplied by Codex."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent/'runs'
def e(x,y):return {'task':'explore','target':[x,y]}
def r(i):return {'task':'relay','rescuer_id':i}
def rt(x,y):return {'task':'relay','target':[x,y]}
def c(x,y):return {'task':'charge','target':[x,y]}
def p(ids,task,target=None,sector='any',ttl=160):
 d={'person_ids':list(ids),'task':task,'valid_for_ticks':ttl}
 if target is not None:d['target']=target
 if task=='contain':d['approach_sector']=sector
 return d
def plan(u,people,review):return {'plan':{'uavs':u,'people':people,'review':review}}
def gate(reason,decision=None):
 if decision is None:return {'gate':'L','reason':reason}
 return dict(gate='QR',reason=reason,**decision)
def submit(answers):
 for ticket,response in answers.items():
  path=ROOT/'inbox'/(ticket+'.json')
  assert not path.exists() and not (ROOT/'processed'/path.name).exists(),ticket
  tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(response));tmp.replace(path)
 print('Submitted',list(answers))
def pending(n=8):
 seen={f.stem for d in ['inbox','processed'] for f in (ROOT/d).glob('*.json')}
 rows=[x for x in map(json.loads,(ROOT/'public_prompts.jsonl').read_text().splitlines()) if x['ticket'] not in seen]
 rows.sort(key=lambda x:(x['frame']['t'],x['ticket']))
 for x in rows[:n]:
  x.pop('sha256',None);print(json.dumps(x,separators=(',',':')))
 print('Unanswered',len(rows))
