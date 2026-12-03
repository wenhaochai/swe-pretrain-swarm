"""Offline D512 abba.json audit. No filesystem access except the explicit input."""
import json
import math
import statistics
import sys

ORDER=['stock','fused','fused','stock']


def audit(data):
    s=data['summary']; steps=data['steps']; samples=data['nvidia_smi']
    if (s['world'],s['passes'],s['checkpoint_loop'],s['batch'],s['seq_len'],s['order'])!=(8,1,True,16,32768,ORDER):
        raise ValueError('not the submitted D512 design')
    if len(steps)!=32 or len(samples)!=4: raise ValueError('incomplete replay')
    for i,r in enumerate(steps):
        b,j=divmod(i,8)
        if (r['block'],r['arm'],r['step'],r['warmup'])!=(b,ORDER[b],j+1,j<2): raise ValueError('step order or warmup mismatch')
        if not all(math.isfinite(r[k]) for k in ('loss','step_ms','peak_allocated_gib')) or min(r['step_ms'],r['peak_allocated_gib'])<=0: raise ValueError('invalid measurement')
    blocks=[steps[i:i+8] for i in range(0,32,8)]
    gap=max(max(rs)-min(rs) for rs in zip(*[[r['loss'] for r in b] for b in blocks]))
    busy=all(any(isinstance(x,list) and len(x)==8 and len({g for g,u,m in x})==8 and all(u>0 and m>0 for g,u,m in x) for x in b) for b in samples)
    if busy!=s['all_8_busy']: raise ValueError('telemetry summary mismatch')
    errors=s['op_error']; op_ok=len(errors)==2 and all(math.isfinite(x) and x>=0 for x in errors) and errors[1]<=1
    med=[statistics.median(r['step_ms'] for r in b[2:]) for b in blocks]; ratios=[med[0]/med[1],med[3]/med[2]]
    return dict(order=ORDER,block_median_ms=med,stock_over_fused_by_order=ratios,
                block_peak_gib=[max(r['peak_allocated_gib'] for r in b[2:]) for b in blocks],
                block_tokens_s=[16*32768*1000/m for m in med],full_range_loss_gap=gap,op_ok=op_ok,all_8_busy=busy,
                faster_in_both_orders_and_gates_pass=gap<=.005 and op_ok and busy and min(ratios)>1.)


def selftest():
    from copy import deepcopy
    s=dict(world=8,passes=1,checkpoint_loop=True,batch=16,seq_len=32768,order=ORDER,all_8_busy=True,op_error=[0.,0.])
    d=dict(summary=s,steps=[dict(block=b,arm=a,step=j+1,warmup=j<2,loss=5.-j*.1,step_ms=(1000 if j<2 else 10+b%3),peak_allocated_gib=9) for b,a in enumerate(ORDER) for j in range(8)],nvidia_smi=[[[[g,60,1234] for g in range(8)]] for _ in ORDER]);
    for i,m in enumerate((100,80,90,110)):
        for r in d['steps'][i*8+2:i*8+8]: r['step_ms']=m
    ok=audit(d); assert ok['block_median_ms']==[100,80,90,110] and ok['faster_in_both_orders_and_gates_pass']
    x=deepcopy(d); x['steps'][10]['loss']+=.004; x['steps'][18]['loss']-=.004
    assert not audit(x)['faster_in_both_orders_and_gates_pass'] and audit(x)['full_range_loss_gap']>.0079
    x=deepcopy(d); x['nvidia_smi'][1]=[]; x['summary']['all_8_busy']=False; assert not audit(x)['faster_in_both_orders_and_gates_pass']
    x=deepcopy(d)
    for r in x['steps'][26:]: r['step_ms']=85
    assert not audit(x)['faster_in_both_orders_and_gates_pass']
    x=deepcopy(d); x['steps'].pop()
    try: audit(x)
    except ValueError: pass
    else: raise AssertionError('incomplete replay accepted')
    print('PASS synthetic audit: valid, opposite loss drift, missing telemetry, order reversal, truncated replay')


if __name__=='__main__':
    if sys.argv[1:]==['--selftest']: selftest()
    else:
        with open(sys.argv[1]) as src: print(json.dumps(audit(json.load(src)),indent=2))
