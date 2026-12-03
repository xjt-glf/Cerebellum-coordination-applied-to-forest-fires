"""Secondary timing diagnostic. Primary frozen v7 and its comparisons stay separate."""
from .runtime import ROOT,read,atomic,digest
from . import rare_events,primary

OUT=primary.OUT/'interventions'


def train():
    OUT.mkdir(exist_ok=True)
    bank={}
    for folder in ('training','risk_training'):
        for p in sorted((ROOT/folder).glob('*/returns.json')):
            for r in read(p):
                key=(r['seed'],r['band'],r['arrival'],r['hash'])
                if key in bank:assert bank[key]==r['gain']
                bank[key]=r['gain']
    # Most conservative horizon that retains every strictly beneficial measured training veto.
    horizon=max(key[2] for key,benefit in bank.items() if benefit>0)
    late=[g for k,g in bank.items() if k[2]>horizon]
    spec=dict(primary_checkpoint=read(primary.MANIFEST)['checkpoint'],horizon=horizon,training_pairs=len(bank),
            training_worlds=len({k[0] for k in bank}),training_later=len(late),
            later_positive=sum(x>0 for x in late),later_neutral=sum(x==0 for x in late),later_negative=sum(x<0 for x in late),
            role='Secondary exploratory variant, before opening confirmation outcomes; never used to alter or select the primary v7 result.',
            rule='Within a 600-step episode, adopt all plans whose recorded arrival exceeds the last positive matched training veto. Earlier decisions exactly follow frozen v7.',
            exactness='The original strategy has at most one veto. Before that first veto it matches the control. If it fires after the learned horizon, the variant matches the control both before the veto and for every later step. Otherwise the variant matches the original candidate. Choose the corresponding actually simulated trajectory.')
    p=OUT/'timing_probe_registration.json'
    if p.exists():assert read(p)==spec
    else:atomic(p,spec)
    return spec


def restricted(row,cut):
    if not row['veto'] or row['arrival']<=cut:return row
    return dict(row,saved=0,burn_with_verifier=row['burn_ppo'],veto=0,request=None,arrival=None,actual_delay=None,
                successful_deliveries=row['base_successful_deliveries'])


def evaluate():
    spec=train();cut=spec['horizon'];results={}
    for panel in ['pilot','v6_regression','independent_v7','confirmation']:
        path=ROOT/panel
        if not (path/f'{primary.V}.json').exists():continue
        raw=[];alt=[]
        for d in sorted(path.glob(f'*_{primary.V}/validated.json')):
            cand=d.parent;ref=path/(cand.name[:-len(primary.V)]+'accept')
            row=rare_events.paired_run(ref,cand);raw.append(row)
            alt.append(restricted(row,cut))
        results[panel]=dict(primary=rare_events.metrics(raw),time_limited=rare_events.metrics(alt))
    atomic(OUT/'timing_probe.json',dict(horizon=cut,source=digest(OUT/'timing_probe_registration.json'),panels=results))


if __name__=='__main__':evaluate()
