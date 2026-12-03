"""Audit a returned train log, without importing its payload. python -I audit_footer.py LOG"""
import base64
import json
import math
from pathlib import Path
import statistics
import sys
import zlib


def audit(log):
    def values(tag): return [s[len(tag):] for s in log.splitlines() if s.startswith(tag)]
    packed,=values('[view-evidence-v1] '); compressed=base64.b64decode(packed,validate=True)
    d=zlib.decompressobj(); raw=d.decompress(compressed,32768)
    if not d.eof or d.unused_data: raise ValueError('incomplete or oversized evidence')
    e=json.loads(raw); rows=e['rows']; order=['stock','squeeze','squeeze','stock']
    if [r['view'] for r in rows]!=order: raise ValueError('wrong replay order')
    for r in rows:
        if r['tiles']!=16 or r['arg_bytes']<=0 or any(r[k]!=rows[0][k] for k in ('checkpoint','split_checkpoint','arg_bytes')): raise ValueError('unmatched arms')
        if len(r['ms'])!=11 or len(r['losses'])!=11 or not all(math.isfinite(v) and v>0 for v in r['ms']): raise ValueError('invalid timing')
        if not all(math.isfinite(v) and v>=0 for v in [*r['losses'],r['train_arg_bpb'],r['peak_gib']]): raise ValueError('invalid quality or peak')
    ms=[statistics.median(r['ms'][3:]) for r in rows]; ratios=[ms[0]/ms[1],ms[3]/ms[2]]
    loss=max(max(v)-min(v) for v in zip(*(r['losses'] for r in rows))); bpbs=[r['train_arg_bpb'] for r in rows]; db=max(bpbs)-min(bpbs)
    peaks=[r['peak_gib'] for r in rows]; expected=dict(order=order,tiles=16,steady_ms=ms,ratios_by_order=ratios,peak_gib=peaks,max_loss_gap=loss,max_train_arg_bpb_gap=db,parity_ok=max(loss,db)<=.005)
    sums=list(map(json.loads,values('[replay_summary] ')))
    if any(any(s[k]!=v for k,v in expected.items()) for s in sums): raise ValueError('inconsistent summary')
    ck,sp=rows[0]['checkpoint'],rows[0]['split_checkpoint']; probes=e['admission'] or []; gates=e['operator'] or []
    admitted=len(probes)>=2 and all(p[:3]==[ck,sp,view] and p[4:]==[0,0] and 0<p[3]<=62 for p,view in zip(probes[-2:],order[:2]))
    exact=gates==[[d,q,[0.,0.,0.]] for d,q in ((1,1),(2,3),(4,3),(4,1))]
    return dict(**expected,arg_bytes=rows[0]['arg_bytes'],hardware=e['hardware'],world=e['world'],summary_present=bool(sums),operator_exact=exact,common_admission=admitted,positive_h100_pair=(e['world']==8 and 'H100' in e['hardware'] and e['width']==1024 and exact and admitted and expected['parity_ok'] and min(peaks)>0 and min(ratios)>1))


if __name__=='__main__': print(json.dumps(audit(Path(sys.argv[1]).read_text()),indent=2))
