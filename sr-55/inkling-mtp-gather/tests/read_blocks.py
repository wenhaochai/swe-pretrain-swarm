"""Read raw rank-zero [mtp-block] log lines from one pilot on stdin."""
import json
import math
from statistics import geometric_mean
import sys


def report(rows):
    stages = {}
    for r in rows:
        stage, t, b, slot = (r[k] for k in ('stage', 'T', 'B', 'slot'))
        if (any(type(n) is not int or n < 1 for n in (stage, t, b))
                or type(slot) is not int or not 0 <= slot < 16
                or r['selected'] is not (slot % 8 in (1, 2, 4, 7))
                or type(r['ms']) not in (int, float) or not math.isfinite(r['ms']) or r['ms'] <= 0):
            raise ValueError('invalid timing row')
        shape, slots = stages.setdefault(stage, ((t, b), {}))
        if shape != (t, b) or slot in slots:
            raise ValueError('mixed shape or duplicate slot in stage')
        slots[slot] = r['ms']
    result = []
    for stage, ((t, b), slots) in sorted(stages.items()):
        groups = []
        for base in (0, 8):
            if not all(base + s in slots for s in range(8)):
                continue
            dense = geometric_mean(slots[base+s] for s in (0, 3, 5, 6))
            selected = geometric_mean(slots[base+s] for s in (1, 2, 4, 7))
            groups.append(dict(first_slot=base, contains_profiler_update=(base == 0),
                               dense_ms=dense, selected_ms=selected, throughput_ratio=dense/selected))
        result.append(dict(stage=stage, T=t, B=b, tokens_per_step=t*b,
                           observed_slots=sorted(slots), complete_groups=groups))
    return result


if __name__ == '__main__':
    marker = '[mtp-block] '
    print(json.dumps(report(json.loads(line.split(marker, 1)[1]) for line in sys.stdin if marker in line), indent=2))
