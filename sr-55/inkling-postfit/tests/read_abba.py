"""Read a postfit block record (a JSON array, or the trainer's single prefixed line)."""
import json
import math
import statistics
import sys


def report(rows, tokens_per_step):
    slots = {}
    saved_counts = set()
    for r in rows:
        k, ms, n = r['slot'], r['ms'], r['saved_layers']
        if (type(k) is not int or not 0 <= k < 16 or k in slots or r['stage'] != 1
                or not math.isfinite(ms) or ms <= 0 or type(n) is not int or n < 0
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
    result = dict(saved_layers=next(iter(saved_counts), None), pairs=pairs)
    # At step 132 the 160-update pilot disables the MTP heads and conjugate
    # target path. Only slot 15 crosses this boundary. A complete first pair
    # of cycles is a pre-cutoff sensitivity check, not a replacement primary.
    if all(k in slots for k in range(8)):
        result['pre_cutoff_speed_ratio'] = pairs[0]
    if 15 in slots:
        result['contains_aux_cutoff_block'] = True
    if pairs:
        ms = [statistics.geometric_mean(v) for v in observations]
        result.update(split_ms=ms[0], candidate_ms=ms[1], speed_ratio=statistics.geometric_mean(pairs),
                      split_tokens_s=tokens_per_step*1000/ms[0], candidate_tokens_s=tokens_per_step*1000/ms[1])
    return result


if __name__ == '__main__':
    payload = sys.stdin.read().strip()
    if '[postfit ABBA]' in payload:
        payload = payload.split('[postfit ABBA]', 1)[1].strip().splitlines()[0]
    print(json.dumps(report(json.loads(payload), 32768*16), indent=2))
