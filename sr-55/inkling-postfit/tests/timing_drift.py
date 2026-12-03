"""Check log-quadratic timing drift and partial postfit logs; no GPU required."""
import math
from pathlib import Path
import runpy

report = runpy.run_path(str(Path(__file__).with_name('read_abba.py')))['report']
rows = []
for slot in range(16):
    keep = slot % 8 in (1, 2, 4, 7)
    ms = 1100 * math.exp(.004 * slot + .0003 * slot**2) / (1.04 if keep else 1)
    rows.append(dict(slot=slot, stage=1, saved_layers=3 if keep else 0, ms=ms))

for omitted in ((), (1,), (15,), (1, 15)):
    r = report([v for v in rows if v['slot'] not in omitted], 32768 * 16)
    assert len(r['pairs']) == 2 - len(omitted)
    assert ('unprofiled_group_speed_ratio' in r) == (15 not in omitted)
    assert all(math.isclose(x, 1.04) for x in r['pairs'])
    if r['pairs']:
        assert math.isclose(r['speed_ratio'], 1.04)
    else:
        assert 'speed_ratio' not in r
print('postfit timing drift and partial-group checks passed')
