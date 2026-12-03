"""Check both grouping reports against an earlier width run's identical control."""
import argparse
import json
from pathlib import Path


PANELS = {
    'original': (16736, '0e3ec55b00e5c4de4eee4fa15379ba077ef188ffb62cbb86e3cf3b84f0628420'),
    'transfer': (13584, '05b01c6cc51d8a0c0411c0f1f394be65680d7ccb3fc02583e4a2ebb503872790'),
}


def verify(group_dir, width_dir):
    for name, (nbytes, digest) in PANELS.items():
        g, w = [json.loads((d / (name + '.json')).read_text()) for d in (group_dir, width_dir)]
        for report in (g, w):
            assert (report['repos'], report['arg_bytes'], report['panel_sha256']) == (32, nbytes, digest), name
            if name == 'transfer':
                assert (report['skipped_repos'], report['skipped_panel_sha256']) == (32, PANELS['original'][1]), name
        control, candidate = g['arms']
        assert candidate != control and w['arms'].count(control) == 1, (name, control)
        old = w['bpb'][w['arms'].index(control)]
        assert old == g['bpb'][0], (name, old, g['bpb'][0])
        print(f'{name}: {nbytes} bytes; frozen control reproduced at {old:.10f}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('group_dir', type=Path)
    p.add_argument('width_dir', type=Path)
    args = p.parse_args()
    verify(args.group_dir, args.width_dir)
