"""Registration and isolation checks for a reused scene panel."""
from .common import ROOT,SEEDS,GATE_SHA,PREVIOUS,read,atomic,digest
from .train import DEV,PPO_SEEDS
from ..joint_control.return_gate.sealed import signatures


def register():
    old=read(PREVIOUS/'sealed/candidate.json')
    assert all(old[k]==v for k,v in signatures().items())
    assert old['checkpoint_sha256']==GATE_SHA and len(SEEDS)==len(set(SEEDS))==50
    warm=range(19020000,19020016)
    split={'historical_warm_start':list(warm),'current_forks':list(range(19241001,19241009)),
           'online_training':list(PPO_SEEDS),'candidate_selection':list(DEV)}
    prior=set(SEEDS)
    for group in split.values():
        assert prior.isdisjoint(group)
        prior.update(group)
    spec=dict(frozen_gate=old,seeds=list(SEEDS),original_seed_panel='previously evaluated with bare PPO',
        repeats=[0,1,2],network_seed='seed + 70000 + repeat * 1000003',steps=600,
        profiles={'-1':'original natural latency','0':[0,9],'1':[10,19],'2':[20,29],'3':[30,39],'4':[40,50]},
        arms=['rl','always_hold','frozen_ppo','frozen_ppo_with_verifier'],
        reject='after successful delivery, discard new command, fresh local RL for 20 steps or until horizon; no new personnel command',
        accept='execute delivered command for 20 steps or until horizon',
        timeouts={'natural':40,'fixed_bands':50},planner='direct GPT-6.1 Sol following unchanged public protocol',
        unit='paired scene, average of three streams; 50 scenes per profile',
        main_table='original natural profile',strict_win='sum of three terminal burn counts strictly lower than bare PPO',
        strict_target='50/50 in each table; also intersection across all six',
        seed_split=split,training_reward='negative newly burned cells to step 600',
        selection='rank PPO checkpoints on separate development seeds by strict wins then lower mean paired terminal burn; selection before final verifier rollouts',
        metrics=['burned cells at step 600','mean step coverage','mean step exploration','0.5*(coverage+exploration)','requests','adoptions','rejections'])
    p=ROOT/'protocol.json'
    if p.exists():assert read(p)==spec
    else:atomic(p,spec)

if __name__=='__main__':register()
