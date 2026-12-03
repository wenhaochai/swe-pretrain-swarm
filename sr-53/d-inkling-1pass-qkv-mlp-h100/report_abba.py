"""Audit an intact abba.jsonl, or training stdout containing the same JSON lines."""
import argparse
import json
import math
from pathlib import Path
from statistics import geometric_mean, median


def report(lines, cpu=False):
    setup, rows = [], []
    for line in lines:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if not isinstance(r, dict):
            continue
        if r.get('event') == 'setup':
            setup.append(r)
        elif 'arm' in r and 'pair' in r:
            rows.append(r)
    if len(setup) != 1:
        raise ValueError('need exactly one complete setup header')
    h = setup[0]
    if h['candidate'] != 'pack' or h['cpu_smoke'] != cpu:
        raise ValueError('unexpected candidate or device')
    warm, timed = h['warmup_pairs'], h['timed_pairs']
    if not cpu and (h['shape'] != [8, 8, 32768, 512] or h['checkpoint_loop'] or (warm,timed) != (2,8)):
        raise ValueError('not the submitted 8-GPU configuration')
    if min(warm,timed) <= 0 or warm%2 or timed%2 or len(rows)!=2*(warm+timed):
        raise ValueError('incomplete ABBA cycles')
    times, peaks = {k:[] for k in 'AB'}, {k:[] for k in 'AB'}
    keys = ('loss','gnorm_muon','gnorm_head','gnorm_adam')
    deltas = {k:[] for k in keys}
    warm_deltas = {k:[] for k in keys}
    ratios = []
    for i in range(warm+timed):
        pair=rows[2*i:2*i+2]
        if ''.join(r['arm'] for r in pair)!=('BA' if i%2 else 'AB'):
            raise ValueError(f'wrong arm order at pair {i}')
        a,b=sorted(pair,key=lambda r:r['arm'])
        for r in pair:
            if r['candidate']!='pack' or r['pair']!=i or r['warmup']!=(i<warm):
                raise ValueError(f'incorrect labels at pair {i}')
            values=[r[k] for k in (*keys,'lr_factor','max_rank_step_s','max_rank_peak_bytes')]
            if not all(map(math.isfinite,values)) or r['max_rank_step_s']<=0 or (not cpu and r['max_rank_peak_bytes']<=0):
                raise ValueError(f'invalid diagnostic at pair {i}')
        if a['windows']!=b['windows'] or a['lr_factor']!=b['lr_factor']:
            raise ValueError(f'mismatched inputs at pair {i}')
        target = warm_deltas if i < warm else deltas
        for k in keys:
            target[k].append(abs(a[k]-b[k]))
        if i < warm:
            continue
        for r in pair:
            arm=r['arm']; times[arm].append(r['max_rank_step_s']); peaks[arm].append(r['max_rank_peak_bytes'])
        ratios.append(times['A'][-1]/times['B'][-1])
    # B is already global. These are input tokens, not non-masked targets.
    global_tokens = h['shape'][1] * h['shape'][2]
    return dict(device='CPU smoke only' if cpu else 'submitted GPU diagnostic',shape=h['shape'],
                median_step_ms={k:1000*median(v) for k,v in times.items()},paired_speedup=median(ratios),
                global_input_tokens_per_step=global_tokens,
                timed_input_tokens_per_second={k:global_tokens*timed/sum(v) for k,v in times.items()},
                warmup_max_abs_delta={k:max(v) for k,v in warm_deltas.items()},
                order_medians={'AB':median(ratios[::2]),'BA':median(ratios[1::2])},
                balanced_cycle_speedups=[geometric_mean(ratios[j:j+2]) for j in range(0,timed,2)],
                timed_B_faster=sum(x>1 for x in ratios),timed_pairs=timed,
                max_abs_delta={k:max(v) for k,v in deltas.items()},dual_resident_peak_bytes={k:max(v) for k,v in peaks.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log',type=Path)
    parser.add_argument('--cpu-smoke',action='store_true')
    args=parser.parse_args()
    with args.log.open() as f:
        print(json.dumps(report(f,args.cpu_smoke),indent=2))
