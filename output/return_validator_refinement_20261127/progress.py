from collections import Counter
from datetime import datetime
import json
from pathlib import Path
p=Path(__file__).resolve().parent
def files(k):return list(p.glob(k))
pairs=sum(len(json.loads(f.read_text())) for f in files('training/*/progress.json'))
print(datetime.now().isoformat(timespec='seconds'),'| training worlds/profiles closed',len(files('training/*/returns.json')),'| paired 600-step return labels',pairs,'| weights',[x.stem for x in files('models/*.npz')])
print('Small trials complete',dict(Counter('_'.join(f.parent.name.split('_')[3:]) for f in files('pilot/*/validated.json'))),'| confirmations',len(files('confirmation/*/validated.json')),'| direct plans',len(files('sol/answers/[0-9a-f]*')))
for f in files('**/*.log'):
 if 'Traceback (most recent call last)' in f.read_text(errors='replace'):print('ALERT',str(f.relative_to(p)),f.read_text(errors='replace').splitlines()[-1])
