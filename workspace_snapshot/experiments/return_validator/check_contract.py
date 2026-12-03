"""Executable checks of event timing, observation parity and fallback at real returns."""
import copy
import json
import numpy as np
import torch
from .common import ROOT,PREVIOUS,gate,atomic,read,obtain
from .engine import apply_return,encode,cycle,accept_all
from ..joint_control.return_gate.core import new_env
from ..mac_gate.runtime import rng_state,restore_rng
import cloudpickle


def main():
    torch.set_num_threads(1)
    checks=[]
    for band in (-1,0,4):
        seed=19241001
        old=PREVIOUS/'runs'/f'{seed}_{band}_0_ranked1'
        e=new_env(seed,band,0);g=gate();events=[]
        pair=[]
        def test(e,f,a,cmd,n,row):
            if pair:return
            blob=cloudpickle.dumps(e);state=rng_state()
            try:
                q=cloudpickle.loads(blob)
                previous=(q.last_adopted,q.has_llm,q.requests,q.adopted,q.rejected)
                cur=q.peek();x=encode(f,cur,cmd)
                polluted=copy.deepcopy(cur);polluted['burned']=1e9;polluted['true_fire_map']=[[1]]
                assert np.array_equal(x,encode(f,polluted,cmd))
                start=q.env.w.t
                fallback=copy.deepcopy(cur['rl'])
                apply_return(q,f,a,cmd,n,False)
                seg=q.execution_log[-1]
                assert json.loads(json.dumps(seg['orders']))==fallback
                assert q.last_returned==q.last_rejected==start and q.last_result==0
                assert (q.last_adopted,q.has_llm,q.requests,q.adopted,q.rejected-1)==previous
                assert q.env.w.t==min(start+20,600)
                assert q.last_choice==('QH' if a==1 else 'QR')
                pair.append(dict(request_t=f['t'],arrival_t=start,end=q.env.w.t,elapsed=row['elapsed'],
                                 rejected_order_source=seg['source'],new_personnel_orders=0))
                q.env.close()
            finally:restore_rng(state)
        while e.env.w.t<600:
            cycle(e,g,accept_all,f'contract_{band}',events,test)
        assert e.fb.eval_steps==read(old/'steps.json')
        base=read(old/'decisions.json')
        assert [(v['t'],v['end'],v['gate']) for v in events]==[(v['t'],v['end'],v['action']) for v in base]
        assert [(v['t'],v['hash'],v['sample']) for v in events if v['gate']]==[(v['t'],v['hash'],v['sample']) for v in read(old/'requests.json')]
        checks.append(dict(seed=seed,band=band,matched_steps=600,matched_gate_decisions=len(base),
                           matched_requests=e.requests,rejection_probe=pair))
        e.env.close()
    atomic(ROOT/'audit/contract.json',checks)

if __name__=='__main__':main()
