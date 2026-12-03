"""Serialize explicitly authored plans from stdin; never select or generate plans."""
import json
import sys
from .runtime import ROOT
from .run import atomic


def main():
    plans=json.load(sys.stdin)
    pending={p['ticket']:p for p in json.loads((ROOT/'pending.json').read_text())}
    for ticket,plan in plans.items():
        assert ticket in pending
        p=pending[ticket]
        atomic(ROOT/'inbox'/f'{ticket}.json',dict(ticket=ticket,context_sha256=p['context_sha256'],plan=plan))
    print(f'Submitted {len(plans)} explicitly authored plans.')


if __name__=='__main__':main()
