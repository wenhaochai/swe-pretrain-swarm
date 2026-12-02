"""Summarize run means, retaining four-run ABBA / BAAB contrasts."""
import json
import math
from pathlib import Path
from statistics import mean, median
import sys


def main(path):
    data = json.loads(path.read_text())
    assert data['parity_batches'] == 24
    assert len(data['runs']) == 16
    for delay in (0,80):
        rows = [r for r in data['runs'] if r['delay_ms']==delay]
        assert ''.join(r['arm'] for r in rows)=='ABBABAAB'
        for r in rows:
            w = r['wait_ms']
            assert len(w)==16 and all(math.isfinite(x) and x>=0 for x in w)
            assert math.isfinite(r['elapsed_ms']) and r['elapsed_ms']>=sum(w)
        for label,metric in [('get ms',lambda r: mean(r['wait_ms'])),
                             ('total ms/item',lambda r:r['elapsed_ms']/16)]:
            def vals(arm,subset):
                return [metric(r) for r in subset if r['arm']==arm]
            deltas = [mean(vals('A',block))-mean(vals('B',block)) for block in [rows[:4],rows[4:]]]
            print(f'{delay} ms sleep; {label}: median A,B; A-B by block:',
                  *(round(x,3) for x in [median(vals('A',rows)),median(vals('B',rows)),*deltas]))


if __name__=='__main__':
    if not __debug__: raise RuntimeError('requires assertions enabled')
    main(Path(sys.argv[1]))
