"""Audit the four predecessor scenes, without treating separate trajectories as same-state evidence."""
from collections import Counter
import csv
from .protocol import OLD,OUT,read
def main():
    rows=[]
    for seed in range(19220409,19220413):
        def record(arm,name):return read(next((OLD/'runs'/f'{seed}_{arm}'/'private').glob('*/'+name+'.json')))
        s=record('policy','eval_steps');r=record('reference','eval_steps')
        tr=record('policy','transitions');head=Counter(max(range(3),key=x['probabilities'].__getitem__) for x in tr if x['mask'][1])
        row=dict(seed=seed,actions_L_QH_QR=[sum(x['action']==i for x in tr) for i in range(3)],mode_QH=head[1],legal_QH=sum(x['mask'][1] for x in tr),
                 gate_minus_always_every_100_steps=[s[i]['burned']-r[i]['burned'] for i in range(99,600,100)])
        for arm in ['policy','reference']:
            requests=record(arm,'requests');arr=[x['snapshot_t']+x['wait'] for x in requests if x['adopted']]
            row[arm+'_first_adopt']=arr[0];row[arm+'_adopted']=len(arr)
            row[arm+'_max_gap_including_endpoints']=max(b-a for a,b in zip([0]+arr,arr+[600]));row[arm+'_timeouts']=sum(x['status']=='timeout' for x in requests)
        rows.append(row)
    with (OUT/'prior_diagnosis.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
