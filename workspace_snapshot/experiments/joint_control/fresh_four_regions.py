"""Account for seed 19200013 by nearest ignition center, after all planning."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
from . import fresh_four as f
from .diagnose_four_arm_failures import region_labels


def main():
    torch.set_num_threads(1)
    root = f.ROOT
    low, high = f.actors()
    gate = f.Gate()
    gate.load_state_dict(torch.load(f.loop.SOURCE, map_location='cpu', weights_only=False)['model'])
    driver = SimpleNamespace(gate=gate, updates=4)
    answers = {a['ticket']:a for a in map(json.loads,(root/'19200013_plans.jsonl').read_text().splitlines())}
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        f.three.ROOT = f.train.ROOT = Path(tmp)
        f.three.VERSION = f.loop.VERSION
        for mode in f.MODES[2:]:
            episode = f.Episode(19200013, mode, 1007, low, high)
            env = episode.env
            centers = env.e.fire_seeds
            labels = region_labels(env)
            masks = [labels == i for i in range(len(centers))]
            initial = [int(((env.e.grid['burning_state'] == 3) & mask).sum()) for mask in masks]
            first = [None] * len(centers)
            def observe(environment):
                episode.hook(environment)
                for i,mask in enumerate(masks):
                    if first[i] is None and ((environment.e.grid['burning_state'] == 3) & mask).sum() > initial[i]:
                        first[i] = environment.w.t
            env._audit_hook = observe
            while env.w.t < 600:
                episode.advance(driver)
                if episode.pending:
                    pub = episode.pending['public']
                    answer = answers[pub['ticket']]
                    assert pub['context_sha256'] == answer['context_sha256']
                    episode.respond(answer,driver)
            affected = env.e.grid['burning_state'] > 0
            metrics = json.loads((root/'private'/episode.key/'metrics.json').read_text())
            assert affected.sum() == metrics['burned_cells']
            results.extend(dict(mode=mode, center=list(map(int,center)), affected=int((affected & mask).sum()),
                                first_extinguished=t) for center,mask,t in zip(centers,masks,first))
    (root/'19200013_regions.json').write_text(json.dumps(results,indent=2))
    print(results)

if __name__=='__main__': main()
