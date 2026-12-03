"""The isolated planning queue for diagnostic branches and small-panel training."""
import io
import sys
from .. import station

ROOT=station.ROOT.parent/'return_validator_refinement_20261127'
original_submit=station.submit


def check_lines(lines):
    """Check a reported dropped-digit pattern; only the planner can confirm a coordinate."""
    checked=[]
    for line in lines:
        if not line.strip():continue
        fields=line.strip().split(';')
        prefix,raw=fields[:2]
        crew=raw.split('|',1)[1]
        edge=[item for item in crew.split() if ',' in item.split(':',1)[1] and
              int(item.split(':',1)[1].split(',')[0])<=2]
        confirmation=fields[2:] if len(fields)>2 else []
        if edge and confirmation!=['checked '+' '.join(edge)]:
            raise ValueError(f'{prefix}: reread intended ground waypoint(s) against public snapshot: {edge}. '
                             'If intentional append ;checked and repeat the listed group:coordinate tokens. '
                             'If a digit was dropped, correct the unsigned coordinate and send once.')
        if confirmation and not edge:raise ValueError('Unexpected confirmation on a non-edge order')
        checked.append(prefix+';'+raw+'\n')
    return checked


def submit_checked(slot):
    # Activate between panels. Previously signed orders retain first-write semantics.
    if not (ROOT/'sol/CHECK_EDGE_WAYPOINTS').exists():return original_submit(slot)
    lines=check_lines(sys.stdin)
    saved=sys.stdin
    try:
        sys.stdin=io.StringIO(''.join(lines))
        return original_submit(slot)
    finally:sys.stdin=saved


if __name__=='__main__':
    station.DIRECTORY=ROOT/'sol'
    station.LEASES=station.DIRECTORY/'claims'
    station.submit=submit_checked
    station.main()
