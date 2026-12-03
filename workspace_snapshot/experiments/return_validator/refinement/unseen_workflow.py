"""Replay the two known eight-world cohorts and assess v8 on fresh wildfire worlds."""
import time
from . import small,summary
from .runtime import ROOT,read,atomic,digest
from .unseen_opening import VERSION,CALS,NEW
from .first_workflow import FRESH as RECENT,OLD
from .future_workflow import independent


def known_panel(source,name,seeds):
    dest=ROOT/name;dest.mkdir(exist_ok=True)
    for s in seeds:
        for b in small.PROFILES:
            d=f'{s}_{b}_0_accept';parent=ROOT/source/d
            assert (parent/'validated.json').exists()
            if not (dest/d).exists():(dest/d).symlink_to(parent,target_is_directory=True)
            assert (dest/d).resolve()==parent.resolve()
    return independent(VERSION,name,seeds)


def run():
    spec=ROOT/'unseen_protocol.json'
    config=dict(candidate=VERSION,training_new_screen_worlds=list(NEW),older_regression=list(OLD),
        recent_regression=list(RECENT),independent_calibration=list(CALS),
        confirmation=small.PANELS['confirmation'][0],profiles=small.PROFILES,
        primary='600-step terminal burned cells; no worse on each unique world/profile, strict improvement in at least two worlds per panel',
        declared_during_training_before_opening_new_panel=True,
        observation='First request at t=0, first response >=15 steps, fire still unreported; extra spatial features only use public coarse unknown counts and issued orders.')
    if spec.exists():assert read(spec)=={**config,'confirmation':list(config['confirmation']),'profiles':list(config['profiles'])}
    else:atomic(spec,config)
    p=ROOT/'pilot'/f'{VERSION}.json'
    while not p.exists():
        if (ROOT/'sol/PLANNING_PAUSED').exists():return
        time.sleep(5)
    summary.render()
    if not read(p)['passed']:return
    for source,name,seeds in [('independent_v7','v7_regression',RECENT),('independent_v6','v6_regression',OLD)]:
        assessed=known_panel(source,name,seeds);summary.render()
        if not assessed['passed']:return
    result=independent(VERSION,'independent_v8',CALS)
    path=ROOT/'models'/f'{VERSION}.json';m=read(path)
    assert m['sha256']==digest(path.with_suffix('.npz'))
    m.update(calibration_passed=result['passed'],calibration_state='completed',calibration_path=f'independent_v8/{VERSION}.json')
    atomic(path,m);summary.render()
    if not result['passed']:return
    small.run('confirmation','accept',7)
    small.run('confirmation',VERSION,7)
    small.score('confirmation',VERSION);summary.render()


if __name__=='__main__':run()
