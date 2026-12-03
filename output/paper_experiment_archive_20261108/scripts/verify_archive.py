"""Independent, read-only archive checks. No simulator/policy/training imports.

Numerical verification uses Python's csv/math/statistics, independently of the
pandas-based builder. Run from any directory; emits a compact JSON result.
"""
import csv
import gzip
import hashlib
import json
import math
import re
import statistics
import struct
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]

def rows(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as f:
        return list(csv.DictReader(f))

def close(a, b, context):
    assert math.isclose(float(a), float(b), abs_tol=1e-7, rel_tol=0), (context, a, b)

def main():
    manifest = json.loads((ROOT/'source_manifest.json').read_text())['files']
    assert len({x['archive_path'] for x in manifest}) == len(manifest)
    for f in manifest:
        data = (ROOT/f['archive_path']).read_bytes()
        assert len(data) == f['bytes']
        assert hashlib.sha256(data).hexdigest() == f['sha256'], f['archive_path']

    inventory = rows(ROOT/'run_inventory.csv')
    by_id = {r['run_id']: r for r in inventory}
    assert len(by_id) == len(inventory) == 71
    paths = sorted(ROOT.glob('0*/tables/time_series.csv.gz'))
    trajectories = {}
    duplicate_count = 0
    for path in paths:
        grouped = defaultdict(list)
        for r in rows(path):
            grouped[r['run_id']].append(r)
        for rid, series in grouped.items():
            if rid in trajectories:
                assert trajectories[rid] == series, ('reused baseline mismatch', rid)
                duplicate_count += 1
                continue
            trajectories[rid] = series
            assert [int(s['t']) for s in series] == list(range(1, 601)), rid
            m = by_id[rid]
            ex, cv = [], []
            last_burn = -1
            last_requests = -1
            last_ex = -1
            for s in series:
                t = int(s['t']); burn = float(s['burned']); requests = int(s['requests_so_far'])
                ex.append(float(s['exploration'])); cv.append(float(s['coverage']))
                assert 0 <= ex[-1] <= 1 and 0 <= cv[-1] <= 1
                assert burn >= last_burn and requests >= last_requests and ex[-1] >= last_ex
                close(s['mean_exploration_pct'], math.fsum(ex)*100/t, (rid,t,'exploration'))
                close(s['mean_coverage_pct'], math.fsum(cv)*100/t, (rid,t,'coverage'))
                close(s['fusion_pct'], (math.fsum(ex)+math.fsum(cv))*50/t, (rid,t,'fusion'))
                last_burn, last_requests, last_ex = burn, requests, ex[-1]
            close(m['burned_cells'], last_burn, (rid,'burn endpoint'))
            close(m['mean_exploration_pct'], statistics.fmean(ex)*100, (rid,'exploration mean'))
            close(m['mean_coverage_pct'], statistics.fmean(cv)*100, (rid,'coverage mean'))
            close(m['fusion_pct'], (statistics.fmean(ex)+statistics.fmean(cv))*50, (rid,'fusion mean'))
            close(m['final_exploration_pct'], ex[-1]*100, (rid,'final exploration'))
            assert int(m['llm_requests']) == last_requests
    assert set(trajectories) == set(by_id)
    assert duplicate_count == 6

    numeric = ['burned_cells','mean_exploration_pct','mean_coverage_pct','fusion_pct','llm_requests']
    checked_tables = 0
    for path in sorted(ROOT.glob('0*/tables/*.csv')):
        table = rows(path)
        if not table: continue
        if 'run_id' in table[0]:
            for r in table:
                m = by_id[r['run_id']]
                for c in numeric: close(r[c],m[c],(path.name,r['run_id'],c))
            checked_tables += 1
        if 'n_scenarios' in table[0]:
            if path.name == 'v2_two_scene_means.csv':
                original = rows(path.with_name('v2_two_scene_metrics.csv'))
            else:
                original = rows(path.with_name('per_scene.csv'))
            for r in table:
                selected = [x for x in original if x['policy'] == r['policy']]
                assert len(selected) == len({x['seed'] for x in selected}) == int(r['n_scenarios'])
                for c in numeric:
                    close(r[c], statistics.fmean(float(x[c]) for x in selected), (path.name,r['policy'],c))
            checked_tables += 1

    e1 = '01_llm_planning_and_delay'
    e2 = '02_human_gate_fixed_delay'
    e3 = '03_ppo_gate_variable_delay'
    def get_mean(exp, policy, stem='means'):
        return next(r for r in rows(ROOT/exp/'tables'/f'{stem}.csv') if r['policy']==policy)
    close(get_mean(e1,'instant','v2_two_scene_means')['burned_cells'],459,'headline planning')
    close(get_mean(e2,'human')['burned_cells'],571+2/3,'headline manual gate')
    close(get_mean(e3,'PPO')['llm_requests'],7,'headline PPO requests')
    for r in inventory:
        if r['policy'] in ['RL','H3']: assert int(r['llm_requests']) == 0
    sensitivity = rows(ROOT/e1/'tables/coverage_sensitivity.csv')
    a = next(r for r in sensitivity if r['seed']=='19001002' and r['policy']=='instant')
    assert int(a['extra_person_steps']) == 145
    close(float(a['raw_coverage_pct'])-float(a['audited_coverage_pct']), 145/6000*100, 'coverage audit')

    training = rows(ROOT/'05_ppo_training_and_negative_result/tables/training_updates.csv')
    assert len(training) == 20
    for label,folder in [('First PPO (negative result)','mac_gate_ppo_from_imitation_20261107'),
                         ('Anchored PPO (frozen V1)','mac_gate_ppo_anchored_20261107')]:
        logs = [json.loads(s) for s in (ROOT/'sources/output'/folder/'training_updates.jsonl').read_text().splitlines() if s]
        selected = [r for r in training if r['run']==label]
        assert len(selected) == len(logs)
        cumulative_steps = 0
        for r,log in zip(selected,logs):
            cumulative_steps += log['physical_steps']
            assert int(r['physical_steps']) == cumulative_steps
            close(r['mean_training_return'], statistics.fmean(log['rewards']), 'training returns')
            close(r['request_probability_pct'], log['mean_qr_probability']*100, 'request probabilities')

    figures = json.loads((ROOT/'figure_index.json').read_text())
    assert len(figures) == 13
    for f in figures:
        png = ROOT/f['png']; data = png.read_bytes()
        assert data[:8] == b'\x89PNG\r\n\x1a\n'
        w,h = struct.unpack('>II',data[16:24]); assert w>=2800 and h>=1000
        assert png.with_suffix('.pdf').read_bytes().startswith(b'%PDF-')
        assert ET.parse(png.with_suffix('.svg')).getroot().tag.endswith('svg')
    links = 0
    docs = [p for p in ROOT.rglob('*.md') if 'sources' not in p.relative_to(ROOT).parts]
    for p in docs:
        for href in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if '://' in href or href.startswith('#'): continue
            target = unquote(href.split('#')[0])
            assert (p.parent/target).exists(), ('broken documentation link',str(p),target)
            links += 1
    result = dict(status='passed', source_files_sha256_verified=len(manifest),
        unique_evaluation_trajectories=len(by_id),physical_steps_checked=sum(map(len,trajectories.values())),
        identical_reused_baselines=duplicate_count,tables_independently_checked=checked_tables,
        training_updates_checked=len(training),figures_checked=len(figures),figure_exports_checked=len(figures)*3,
        local_document_links_checked=links,simulation_or_training_invoked=False,
        scope='Archive integrity and numerical correctness only; does not erase documented experimental limitations.')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
