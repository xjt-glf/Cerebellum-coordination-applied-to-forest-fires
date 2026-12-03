"""Compact public inbox and serialization of manually authored ablation plans."""
import json
import subprocess
import sys
from .ablation import ROOT


def main():
    if len(sys.argv)>1 and sys.argv[1]=='submit':
        out={}
        for ticket,us,ps,review in json.load(sys.stdin):
            u=[];people=[]
            for a in us:
                d={'task':{'e':'explore','r':'relay','c':'charge'}[a[0]]}
                if len(a)==2:d['rescuer_id']=a[1]
                elif len(a)==3:d['target']=a[1:3]
                u.append(d)
            for a in ps:
                d={'person_ids':a[0],'task':a[1]}
                if len(a)>2:d.update(target=a[2:4],valid_for_ticks=a[4])
                if len(a)>5:d['waypoints']=a[5]
                if len(a)>6:d['approach_sector']=a[6]
                people.append(d)
            out[ticket]={'uavs':u,'people':people,'review':review}
        p=ROOT/'answers.json';p.write_text(json.dumps(out))
        subprocess.run([sys.executable,'-m','workspace_snapshot.experiments.joint_control.ablation','--answers',str(p)],check=True)
    grouped={}
    for p in json.loads((ROOT/'pending.json').read_text()):
        # Identical public frames need only one manually authored answer;
        # the driver safely reuses it for the other variant after hash checking.
        if p['context_sha256'] in grouped:continue
        grouped[p['context_sha256']]=True
        f=p['frame'];ms={m['id']:m for m in f['missions']};groups={}
        for person in f['P']:
            m=ms[person[0]];q=[person[5],person[6],person[7],person[8],m['waypoints']]
            g=groups.setdefault(json.dumps(q),{'q':q,'p':[]})
            g['p'].append([*person[:5],round(m['remaining'],1),round(m['progress'],1),int(m['stalled'])])
        print(json.dumps(dict(k=p['ticket'],t=f['t'],progress=f['progress'],wind=f['wind'],U=f['U'],F=f['F'],
            R=sorted(f['R'],key=lambda x:x[4],reverse=True)[:3],G=list(groups.values()),A=f['acceptance_feedback'],
            delay=[round(f['delay_prediction']['mean'],1),f['delay_prediction']['p90']]),separators=(',',':')))


if __name__=='__main__':main()
