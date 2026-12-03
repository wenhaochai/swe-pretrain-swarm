"""Audit returned tiles-only stdout, not a trainer. Use python3 -I on an explicit log.
Only complete [stock_bwd] rows can establish the independent replay comparison.
World size, hardware and official dev score require separate judge evidence.
"""
import argparse
import json
import math
import re
from statistics import median


def audit(text):
    rows=[]; admissions=[]; ops=[]; summaries=[]
    for line in text.splitlines():
        if line.startswith('[stock_bwd] '): rows.append(json.loads(line.split(' ',1)[1]))
        elif line.startswith('[replay_summary] '): summaries.append(json.loads(line.split(' ',1)[1]))
        elif line.startswith('[tiles-admit] '):
            m=re.fullmatch(r'\[tiles-admit\] ckpt=([01]) split=([01]) tiles=(16|4) peak_alloc_gib=(\S+) oom=([01]) fatal=([01])',line)
            if not m: raise ValueError('invalid admission line')
            c,s,t,p,o,f=m.groups(); admissions.append((int(c),int(s),int(t),float(p),int(o),int(f)))
        elif line.startswith('[tiles-op] '):
            m=re.fullmatch(r'\[tiles-op\] output_abs=(\S+) state_grad_abs=(\S+) query_grad_relL2=(\S+)',line)
            if not m: raise ValueError('invalid operator line')
            ops.append(tuple(map(float,m.groups())))
    if len(rows)!=4 or [r['tiles'] for r in rows]!=[16,4,4,16]: raise ValueError('incomplete or reordered raw ABBA; no independent timing verdict')
    if any(len(r['ms'])!=11 or len(r['losses'])!=11 or type(r['checkpoint']) is not bool or type(r['arg_bytes']) is not int or r['arg_bytes']<=0 for r in rows): raise ValueError('invalid trajectory metadata')
    if len({(r['checkpoint'],r['arg_bytes']) for r in rows})!=1: raise ValueError('unmatched arms')
    for r in rows:
        if not all(math.isfinite(v) and v>0 for v in r['ms']) or not all(math.isfinite(v) and v>=0 for v in [*r['losses'],r['train_arg_bpb'],r['peak_gib']]): raise ValueError('invalid measurement')
    ms=[median(r['ms'][3:]) for r in rows]; ratios=[ms[0]/ms[1],ms[3]/ms[2]]
    gap=max(max(v)-min(v) for v in zip(*(r['losses'] for r in rows))); bpb=[r['train_arg_bpb'] for r in rows]; db=max(bpb)-min(bpb)
    # Admission prints 3 decimals. Success of both probes is additionally corroborated
    # by reaching replay with the same checkpoint flag, not by printed 62.000 alone.
    last=admissions[-2:]; common=len(last)==2 and [v[2] for v in last]==[16,4] and last[0][:2]==last[1][:2] and bool(last[0][0])==rows[0]['checkpoint'] and all(0<v[3]<=62 and v[4:]==(0,0) for v in last)
    op_ok=len(ops)==1 and ops[0][:2]==(0.,0.) and 0<=ops[0][2]<=1e-5
    parity=max(gap,db)<=.005; peaks=[r['peak_gib'] for r in rows]
    for s in summaries:
        if (s['order']!=[16,4,4,16] or s['steady_ms']!=ms or s['ratios_by_order']!=ratios or s['max_loss_gap']!=gap or s['max_train_arg_bpb_gap']!=db or s['parity_ok']!=parity or s['peak_gib']!=peaks): raise ValueError('printed summary disagrees with raw rows')
    return dict(median_ms=ms,stock_over_short=ratios,loss_range=gap,train_bpb_range=db,train_bpb=bpb,arg_bytes=rows[0]['arg_bytes'],peak_gib=peaks,operator_verified=op_ok,common_admission_verified=common,admitted_policy=last[0][:2] if common else None,positive_comparison_in_returned_log=op_ok and common and parity and min(peaks)>0 and min(ratios)>1)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('log'); a=ap.parse_args()
    with open(a.log) as src: print(json.dumps(audit(src.read()),indent=2))
