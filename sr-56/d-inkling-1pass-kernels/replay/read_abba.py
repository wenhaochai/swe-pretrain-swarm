"""Read an abba.json as data. Report both adjacent A/B comparisons, not just a pooled median."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite(x):
    return type(x) in (int,float) and math.isfinite(x)


def busy(sample):
    return (isinstance(sample,list) and len(sample)==8 and
            all(isinstance(r,list) and len(r)==3 and type(r[0]) is int and
                finite(r[1]) and 0 < r[1] <= 100 and finite(r[2]) and r[2]>0 for r in sample) and
            len({r[0] for r in sample})==8)


def analyze(report):
    s, rows, samples = report['summary'], report['steps'], report['nvidia_smi']
    require((s['world'],s['batch'],s['seq_len'],s['passes'])==(8,16,32768,1),'unexpected run shape')
    fused = s['order']==['stock','fused','fused','stock']
    order = ['stock','fused','fused','stock'] if fused else [True,False,False,True]
    field = 'arm' if fused else 'checkpoint'
    require(len(s['order'])==4 and all(type(v) is type(w) and v==w for v,w in zip(s['order'],order)), 'unexpected order')
    if fused:
        err = s['op_error']
        require(s['checkpoint_loop'] is True and len(err)==2 and all(finite(x) and x>=0 for x in err) and err[1]<=1,'kernel parity/configuration failed')
    require(len(rows)==32 and len(samples)==4, 'incomplete ABBA report')
    times, peaks = [], []
    gap = 0.
    for b, arm in enumerate(order):
        require(any(busy(sample) for sample in samples[b]),f'no eight-busy-GPU sample in block {b}')
        for i in range(8):
            r = rows[8*b+i]
            require((r['block'],r['step'])==(b,i+1) and r['warmup'] is (i<2) and
                    type(r[field]) is type(arm) and r[field]==arm, 'mismatched step')
            require(finite(r['loss']) and all(finite(r[k]) and r[k]>0 for k in ('step_ms','peak_allocated_gib')), 'invalid metric')
            gap = max(gap,abs(r['loss']-rows[i]['loss']))
        timed = rows[8*b+2:8*b+8]
        times.append(median(r['step_ms'] for r in timed))
        peaks.append(max(r['peak_allocated_gib'] for r in timed))
    require(gap<=0.005,'matched loss check failed')
    ratios = [times[1]/times[0],times[2]/times[3]]
    direction = 'B faster' if max(ratios)<1 else ('A faster' if min(ratios)>1 else 'inconclusive')
    return dict(order=order,block_median_ms=times,block_peak_allocated_gib=peaks,
                paired_B_over_A=ratios,direction_agreement=direction,max_matched_loss_gap=gap)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('report',type=Path)
    print(json.dumps(analyze(json.loads(p.parse_args().report.read_text())),indent=2))
