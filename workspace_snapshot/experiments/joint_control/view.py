"""Compact, lossless-source-linked public inbox display; no private data access."""
import copy
import json
from .train import ROOT
from ..mac_gate.run import dumps


def main():
    groups={}
    for p in json.loads((ROOT/'pending.json').read_text()):
        key=p['context_sha256']
        if key not in groups:
            f=copy.deepcopy(p['frame'])
            f['R']=sorted(f['R'],key=lambda x:x[4],reverse=True)[:5]
            missions={m['id']:m for m in f.pop('missions')};teams={}
            for person in f.pop('P'):
                m=missions[person[0]]
                signature=[person[5],person[6],person[7],person[8],person[3],m['outcome'],m['waypoints']]
                group=teams.setdefault(dumps(signature),dict(q=signature,members=[]))
                group['members'].append([person[0],person[1],person[2],person[4],round(m['remaining'],1),round(m['progress'],1),int(m['stalled']),m['window']])
            f['G']=list(teams.values())
            a=f.pop('acceptance_feedback');f['A']=[a['adopted_age'],a['rejected_age'],a['adopted'],a['rejected'],a['last_result']]
            for k in ['rl','gate_history','request_cost','execution_contracts']:f.pop(k)
            f['delay']=[round(f['delay_prediction']['mean'],1),f['delay_prediction']['p90']]
            f.pop('delay_prediction');groups[key]=dict(tickets=[],**f)
        groups[key]['tickets'].append(p['ticket'])
    for g in groups.values():print(dumps(g))


if __name__=='__main__':main()
