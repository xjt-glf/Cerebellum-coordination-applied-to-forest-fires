"""Display public inbox, grouping byte-identical contexts without changing them."""
import json
from .runtime import ROOT


def main():
    groups={}
    for p in json.loads((ROOT/'pending.json').read_text()):
        key=p['context_sha256']
        if key not in groups:groups[key]=dict(tickets=[],frame=p['frame'])
        groups[key]['tickets'].append(p['ticket'])
    for group in groups.values():
        print(json.dumps(group,ensure_ascii=False,separators=(',',':')))


if __name__=='__main__':main()
