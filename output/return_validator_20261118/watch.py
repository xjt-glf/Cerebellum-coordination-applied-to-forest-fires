"""Read-only progress. Does not reveal test outcomes before model freeze."""
from collections import Counter
from pathlib import Path
from datetime import datetime
import json
r=Path(__file__).resolve().parent
def n(key):
    return len(list(r.glob(key)))
print(datetime.now().isoformat(timespec='seconds'),'| forks',n('train/fork_*_local/forks.json'),'/48 local;',n('train/fork_*_policy/forks.json'),'/16 policy')
print('PPO train episodes',n('train/181*/result.json'),'| dev episodes',n('dev/*/result.json'),'| frozen', (r/'formal/candidate.json').is_file())
print('fixed controls',n('sol/runs/*/result.json'),'/1500 | verifier',n('formal/*/complete.json'),'/900 | new direct Sol replies',n('sol/answers/[0-9a-f]*'))
pool=Counter()
for f in r.glob('sol/inbox/*'):
    if f.suffix=='.partial':continue
    try:h=json.loads(f.read_text())['hash']
    except FileNotFoundError:continue
    if not (r/'sol/answers'/h).exists():pool[int(h[:8],16)%3]+=1
print('pending per planner partition',dict(pool))
for log in r.rglob('*.log'):
    if log.stat().st_size:
        contents=log.read_text(errors='replace')
        if 'Traceback' in contents: print('CHECK',log.name,contents.splitlines()[-1])
