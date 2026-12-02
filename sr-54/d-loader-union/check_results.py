"""Independently check paired timing summaries and report per-arm timing ranges."""
import json
import math
from pathlib import Path
import statistics
import sys


def check(path):
    data = json.loads(path.read_text())
    rows = data['rows']
    configs = {(b,v,law) for b,v in [(8,128256),(16,128256),(8,32768)] for law in ['uniform','head_tail']}
    assert len(rows) == 6 and {(r['batch'],r['vocab'],r['law']) for r in rows} == configs
    for row in rows:
        assert row['tokens'] == 32768
        pairs = row['cycles']
        assert len(pairs) >= 2 and len(pairs)%2 == 0
        for clock,a_key,b_key,ratio_key,summary in [('ms','A_ms','B_ms','ratio','paired_ratio'),
                    ('thread_ms','A_thread_ms','B_thread_ms','thread_ratio','paired_thread_ratio')]:
            if clock == 'thread_ms' and summary not in row:
                assert all(clock not in p for p in pairs)
                continue
            arms = [[],[]]
            ratios = []
            for i,p in enumerate(pairs):
                order = 'BAAB' if i%2 else 'ABBA'
                assert p['order'] == order
                t = p[clock]
                assert len(t) == 4 and all(math.isfinite(x) and x>0 for x in t)
                for k,arm in enumerate('AB'):
                    arms[k].append(sum(x for x,label in zip(t,order) if label == arm)/2)
                ratios.append(arms[0][-1]/arms[1][-1])
                for v,key in zip([arms[0][-1],arms[1][-1],ratios[-1]],[a_key,b_key,ratio_key]):
                    assert math.isclose(v,p[key],rel_tol=1e-12)
            for v,key in zip([*arms,ratios],[a_key,b_key,summary]):
                assert math.isclose(statistics.median(v),row[key],rel_tol=1e-12)
            print(row['batch'],row['vocab'],row['law'],clock,'A/B median [min,max]',
                  ' '.join(f'{fn(ratios):.2f}' for fn in (statistics.median,min,max)))


if __name__ == '__main__':
    if not __debug__ or len(sys.argv)<2:
        raise SystemExit('run with assertions enabled and at least one results path')
    for arg in sys.argv[1:]:
        check(Path(arg))
