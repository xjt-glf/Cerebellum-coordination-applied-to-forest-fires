"""Four paired arms using the frozen twenty-step scheduler and a fresh answer store."""
import json
import shutil
import subprocess
import sys
from pathlib import Path
from workspace_snapshot.experiments.joint_control import gate20_four_eval as trial
from workspace_snapshot.experiments.joint_control.three_action_report import digest

OUT = Path(__file__).resolve().parent
PROFILES = {19220409: 0, 19220410: 0, 19220411: -2, 19220412: -2}

def register():
    for directory in ('runs', 'inbox', 'answers'):
        (OUT/directory).mkdir(exist_ok=True)
    checkpoint = trial.SOURCE/'policy_2.pt'
    manifest = dict(profiles=PROFILES, low='base distance and queues', high='bursty link severity 2',
        arms=trial.ARMS, horizon=600, local_steps=20, timeout=40, environment=trial.gate.VERSION,
        checkpoint_sha256=digest(checkpoint), runtime_manifest_sha256=digest(trial.RUNTIME/'manifest.json'),
        seeds_fixed_before_rollout=True, all_seeds_reported=True, primary='terminal fire-affected cells',
        planner='In-session Codex, direct explicit orders from anonymized public observations; no generated drafts, no prior answer bank. Only byte-identical content hashes share a plan.',
        local='Frozen RL or H3 task labels, same resolver, autonomous personnel', validator='accept all successful legal returns',
        source_sha256={p.name:digest(p) for p in [Path(__file__),OUT/'planner_io.py',Path(trial.__file__),Path(trial.gate.__file__),Path(trial.three.__file__),Path(trial.rv.__file__)]})
    path=OUT/'protocol.json'
    payload=json.dumps(manifest,indent=2)
    if path.exists():
        assert path.read_text()==payload
    else:
        path.write_text(payload)
    if not (OUT/'policy_2.pt').exists():
        shutil.copyfile(checkpoint, OUT/'policy_2.pt')
    assert digest(OUT/'policy_2.pt')==manifest['checkpoint_sha256']

if __name__=='__main__':
    if len(sys.argv)>1:
        seed=int(sys.argv[1]);trial.OUT=OUT;trial.PROFILE=PROFILES[seed]
        trial.rollout(seed,sys.argv[2])
    else:
        register()
        jobs=[subprocess.Popen([sys.executable,__file__,str(s),arm]) for s in PROFILES for arm in trial.ARMS]
        failures=[p.wait() for p in jobs]
        if any(failures):raise SystemExit(str(failures))
