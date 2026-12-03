"""Compare ID-to-metadata setup only. No train or dev input, model weights or scorer timing."""
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time

here=Path(__file__).resolve().parent
sys.path[:0]=[str(here),'/opt/start/data_ref']
import torch
from score_cu import build
from score_dense_meta import dense_meta


def measure(fn):
    for _ in range(3):fn()
    torch.cuda.synchronize()
    baseline=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter_ns()
    for _ in range(16):fn()
    torch.cuda.synchronize()
    return dict(wall_us_per_call=(time.perf_counter_ns()-start)/16000,
                peak_extra_allocated_bytes=torch.cuda.max_memory_allocated()-baseline)


def run(native,tmp):
    if native and not (torch.cuda.is_available() and torch.cuda.get_device_capability()==(9,0) and 'H100' in torch.cuda.get_device_name()):raise RuntimeError('requires native H100; no timing')
    dev='cuda' if native else 'cpu'
    if not native:torch.set_num_threads(1)
    alt=build(tmp);rows=[];eos=127
    for b,t in ((1,4096),(1,32768),(2,16384)):
        x=torch.arange(b*t,device=dev).reshape(b,t)
        for pattern,mask in [('none',x<0),('sparse',x%1021==19),('adjacent',x%7<2),('all',x>=0)]:
            ids=torch.where(mask,eos,3);segs=b+int(mask[:,:-1].sum())
            for inf in (False,True):
                with (torch.inference_mode() if inf else torch.no_grad()):
                    def compact():return alt.build_doc_meta(alt._score_cu(ids,eos),ids.numel(),16,0.37)
                    def dense():return dense_meta(ids,eos,16,0.37)
                    a,c=compact(),dense();assert len(a)==len(c)==6 and all(i.dtype==j.dtype and i.shape==j.shape and torch.equal(i.view(torch.int32),j.view(torch.int32)) for i,j in zip(a,c));exact=sum(i.numel() for i in a);del a,c
                    row=dict(batch=b,length=t,pattern=pattern,segments=segs,inference=inf,exact=exact)
                    if native:
                        arms=dict(compact=compact,dense=dense);blocks=[dict(arm=k,**measure(arms[k])) for k in ('compact','dense','dense','compact')];m=[d['wall_us_per_call'] for d in blocks];assert all(math.isfinite(v) and v>0 for v in m);row.update(blocks=blocks,compact_over_dense=[m[0]/m[1],m[3]/m[2]])
                    rows.append(row)
    return dict(kind='native-meta-setup' if native else 'replay-no-timing',device=torch.cuda.get_device_name() if native else dev,torch=str(torch.__version__),sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(alt.__file__),here/'score_dense_meta.py')},rows=rows)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['replay'],['native'])
    with tempfile.TemporaryDirectory() as tmp:print(json.dumps(run(sys.argv[1]=='native',Path(tmp))))
