"""Read a postfit block record (a JSON array, or the trainer's single prefixed line)."""
import json
import math
import statistics
import sys


def report(rows, tokens_per_step, cutoff_step=145):
    slots = {}
    saved_counts = set()
    for r in rows:
        k, ms, n = r['slot'], r['ms'], r['saved_layers']
        if (type(k) is not int or not 0 <= k < 16 or k in slots
                or type(r['stage']) is not int or r['stage'] != 1
                or type(ms) not in (int, float) or not math.isfinite(ms) or ms <= 0
                or type(n) is not int or n not in (0, 3, 6)
                or bool(n) != (k % 8 in (1, 2, 4, 7))):
            raise ValueError('invalid or duplicate postfit timing block')
        if n:
            saved_counts.add(n)
        slots[k] = ms
    if len(saved_counts) > 1:
        raise ValueError('changed retention depth inside a fixed-stage comparison')
    pairs = []
    observations = [[], []]
    for k in (0, 8):
        if not all(k+j in slots for j in range(8)):
            continue
        arms = [[slots[k+j] for j in js] for js in ((0, 3, 5, 6), (1, 2, 4, 7))]
        pairs.append(statistics.geometric_mean(arms[0]) / statistics.geometric_mean(arms[1]))
        for out, arm in zip(observations, arms):
            out.extend(arm)
    result = dict(saved_layers=next(iter(saved_counts), None), observed_slots=sorted(slots), pairs=pairs)
    # Slot 1 contains the profiler. Only label a ratio unprofiled when
    # all slots of the second group contributed to it, even for partial logs.
    if all(k in slots for k in range(8, 16)):
        result['unprofiled_group_speed_ratio'] = pairs[-1]
    clean = [k for k in (0, 8) if all(k+j in slots for j in range(8)) and 16+8*(k+7) < cutoff_step]
    clean_pairs = [statistics.geometric_mean(slots[k+j] for j in (0,3,5,6)) /
                   statistics.geometric_mean(slots[k+j] for j in (1,2,4,7)) for k in clean]
    if clean_pairs:
        result['pre_cutoff_speed_ratio'] = statistics.geometric_mean(clean_pairs)
    result['contains_aux_cutoff_block'] = any(9+8*k <= cutoff_step <= 16+8*k for k in slots)
    if pairs:
        ms = [statistics.geometric_mean(v) for v in observations]
        result.update(split_ms=ms[0], candidate_ms=ms[1], speed_ratio=statistics.geometric_mean(pairs),
                      split_tokens_s=tokens_per_step*1000/ms[0], candidate_tokens_s=tokens_per_step*1000/ms[1])
    return result


if __name__ == '__main__':
    payload = sys.stdin.read().strip()
    if '[postfit ABBA]' in payload:
        payload = payload.split('[postfit ABBA]', 1)[1].strip().splitlines()[0]
    rows = json.loads(payload)
    if isinstance(rows, dict):
        rows = rows['train_summary']['postfit_abba']
    if not isinstance(rows, list):
        raise ValueError('expected a list of postfit timing blocks')
    print(json.dumps(report(rows, 32768*16), indent=2))
