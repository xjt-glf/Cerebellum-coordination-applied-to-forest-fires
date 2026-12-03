"""Frozen paired evaluation. Every distinct planner snapshot has an archived human-readable reply."""
import copy
import json
import time

import torch
from . import planning_loop as loop, three_action as three, train
from . import request_value as rv
from ..mac_gate import run
from ..mac_gate.runtime import actors, restore_rng, rng_state

OUT=rv.ROOT/'development'
INBOX=OUT/'inbox'
ANS=OUT/'answers'


class Episode(loop.Episode):
    def advance(self, model):
        restore_rng(self.rng)
        while self.env.w.t<600 and self.pending is None:
            f=self.public()
            x=rv.timing_inputs(f)
            request=self.mode.startswith('always')
            score=None
            reserved=False
            if model is not None:
                reserved=self.retry_due
                mu,sd,w,b,margin=model
                with torch.no_grad():
                    score=float(((torch.from_numpy(x)-mu)/sd)@w+b+margin)
                request=score>0 or self.retry_due
                self.retry_due=not request or not f['delay_prediction']['available']
            available=f['delay_prediction']['available']
            a=(1 if self.has_llm else 2) if request and available else 0
            row=dict(t=f['t'],features=x.tolist(),mask=[True,available and self.has_llm,available],
                     action=a,value=score,reserved_request=reserved,policy_hash=self.policy_hash,policy_version=1)
            if a==0:
                self.background(min(train.LOCAL_WINDOW,600-f['t']),f)
                self.finish_cycle(row,0)
                continue
            self.requests+=1
            self.last_request=f['t']
            self.wait_action=three.ACTIONS[a]
            f['wait']=copy.deepcopy(f['wait_candidates'][self.wait_action])
            _,protected=train.ex.background_orders(self.env,f,self.has_llm,always_old=a==1)
            f['execution_contracts']=[[int(self.env.ages[i]),i in protected,
                f['t']-self.last_adopted if self.last_adopted is not None else 600] for i in range(4)]
            ctx=dict(protocol_version=loop.VERSION,frame=f)
            p=dict(ticket=f'{self.key}-{self.cycle:03d}',context_sha256=train.sha(ctx),**ctx)
            self.pending=dict(public=p,row=row,sample=self.net.sample(f,f['delay_prediction']))
            run.append(three.ROOT/'public_prompts.jsonl',p)
        self.rng=rng_state()


def episode(seed,arm,extra):
    torch.set_num_threads(1)
    mode=f'{arm}_{extra}'
    dest=OUT/f'{seed}_{mode}';dest.mkdir(exist_ok=True,parents=True)
    (dest/'private').mkdir(exist_ok=True);INBOX.mkdir(exist_ok=True);ANS.mkdir(exist_ok=True)
    three.ROOT=train.ROOT=dest;three.VERSION=loop.VERSION
    final=dest/'result.json'
    if final.exists():return
    # Public event/answer logs regenerated from the durable, content-addressed plan cache.
    for filename in ['public_prompts.jsonl','responses.jsonl']:
        (dest/filename).write_text('')
    e=Episode(seed,mode,1008+rv.DEV.index(seed),*actors())
    e.net=rv.service(seed+70000,extra);model=None
    e.retry_due=False
    if arm=='gate':
        ck=torch.load(rv.ROOT/'timing.pt',map_location='cpu',weights_only=True)
        assert ck['format']=='paired-ridge'
        model=(ck['mean'],ck['scale'],ck['weights'],ck['intercept'],ck['margin']);e.policy_hash=rv.digest(rv.ROOT/'timing.pt')
    else:e.policy_hash='always-request'
    while e.env.w.t<600:
        e.advance(model)
        if e.pending:
            p=e.pending['public'];h=p['context_sha256']
            if not (ANS/h).exists():
                # Same content may occur in two arms; use separate pending filenames.
                run.atomic(INBOX/p['ticket'],p)
                while not (ANS/h).exists():time.sleep(.2)
            a=json.loads((ANS/h).read_text())
            assert a['hash']==h
            e.respond(dict(ticket=p['ticket'],context_sha256=h,plan=a['plan']),None)
            (INBOX/p['ticket']).unlink(missing_ok=True)
    run.atomic(final,e.finish())


if __name__=='__main__':
    import sys
    episode(int(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
