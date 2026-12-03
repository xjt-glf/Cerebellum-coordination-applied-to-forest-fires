"""Post-test diagnosis only; never used to select or train a candidate."""
import gzip,json,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import cloudpickle,torch
from . import diagnose as dg
from .collect_revision import returns
from .compact_value import CompactPolicy
from .evaluate_value import ROOT as EVAL,CHECKPOINT
from ..mac_gate.runtime import rng_state,restore_rng

def one(seed,t):
    torch.set_num_threads(1);low,high,driver=dg.models();policy=CompactPolicy(CHECKPOINT)
    m=next(r for r in dg.jsonl(EVAL/'private/metrics.jsonl') if r['seed']==seed and r['mode']=='accept_all');result=[]
    def capture(e,p):
        if p['request_frame']['t']!=t:return
        saved=rng_state();blob=cloudpickle.dumps(e)
        (dg.ROOT/'diagnosis'/f'fresh_{seed}_{t}.pkl.gz').write_bytes(gzip.compress(blob,compresslevel=1))
        action,detail=policy.decide(p['request_frame'],p['arrival_frame'],p['plan'],p['elapsed'])
        result.append(dict(seed=seed,request_t=t,arrival_t=p['arrival_frame']['t'],selected_action=action,prediction=detail,outcomes=returns(blob)))
        restore_rng(saved)
    e=dg.replay(EVAL,m,low,high,driver,capture);e.env.close();assert len(result)==1
    result[0]['source_replay_identical']=True;print(json.dumps(result[0]),flush=True);return result[0]

def main():
    assert json.loads((EVAL/'status.json').read_text())['phase']=='complete'
    with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(one,s,t) for s,t in [(19024017,20),(19024041,20),(19024003,502)]]
        rows=[f.result() for f in futures]
    policy=CompactPolicy(CHECKPOINT)
    e=cloudpickle.loads(gzip.decompress((dg.ROOT/'diagnosis/accept_all_arrival.pkl.gz').read_bytes()));p=e.verify_pending
    action,details=policy.decide(p['request_frame'],p['arrival_frame'],p['plan'],p['elapsed']);e.env.close()
    result=dict(test_outcomes_not_used_for_training=True,selected_cases='Two original-verifier test rejections and the sole new-verifier test rejection',
        continuation='One action for 20 steps, then common frozen RL only. NOT the original PPO/LLM closed loop.',
        cases=rows,original_harmful_human_rejection=dict(action=action,details=details))
    (dg.ROOT/'diagnosis/posthoc_fresh_cases.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':main()
