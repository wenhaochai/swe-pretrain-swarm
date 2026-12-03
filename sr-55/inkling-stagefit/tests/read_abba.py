"""Read stagefit's [stagefit ABBA] log line on stdin. Never pool training shapes."""
import json
import math
import statistics
import sys


def report(rows):
    slots = {1: {}, 2: {}}
    for r in rows:
        s, k, ms = r['stage'], r['slot'], r['ms']
        if (type(s) is not int or s not in slots or type(k) is not int or not 0 <= k < 8
                or k in slots[s] or r['saved'] is not (k % 4 in (1, 2))
                or type(ms) not in (int, float) or not math.isfinite(ms) or ms <= 0):
            raise ValueError('invalid stagefit timing block')
        slots[s][k] = ms
    result = {}
    for s, blocks in slots.items():
        row = result[s] = dict(observed_slots=sorted(blocks))
        # Predeclared comparison: both ABBA cycles must have completed.
        if len(blocks) == 8:
            split, retained = [statistics.geometric_mean(blocks[k] for k in ks)
                               for ks in ((0, 3, 4, 7), (1, 2, 5, 6))]
            # Stage-local update 20 is profiled only in slot 1. This later
            # complete cycle is a sensitivity check, not the primary ratio.
            later = statistics.geometric_mean(blocks[k] for k in (4, 7)) / statistics.geometric_mean(blocks[k] for k in (5, 6))
            row.update(split_ms=split, retained_ms=retained, speed_ratio=split / retained,
                       unprofiled_cycle_speed_ratio=later,
                       split_tokens_s=262144000 / split, retained_tokens_s=262144000 / retained)
    return result


if __name__ == '__main__':
    text = sys.stdin.read().strip()
    if '[stagefit ABBA]' in text:
        text = text.split('[stagefit ABBA]', 1)[1].strip().splitlines()[0]
    rows = json.loads(text)
    if isinstance(rows, dict):
        rows = rows['train_summary']['stagefit_abba']
    if not isinstance(rows, list):
        raise ValueError('expected a list of stagefit timing blocks')
    print(json.dumps(report(rows), indent=2))
