"""Audit the post-training benchmark's bf16 distance; no trainer dependency at scoring."""
import json
from pathlib import Path
import sys
import tempfile

import torch

JOB=Path(__file__).resolve().parent/'job';sys.path.insert(0,str(JOB))
def submitted(a: torch.Tensor, b: torch.Tensor) -> int:
    assert a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
    ia = a.detach().view(torch.int16).to(torch.int32)
    ib = b.detach().view(torch.int16).to(torch.int32)
    ia = torch.where(ia < 0, 0x8000 - ia, ia)
    ib = torch.where(ib < 0, 0x8000 - ib, ib)
    return int((ia - ib).abs().amax().item())


def key(x):
    i=x.view(torch.int16).int();return torch.where(i<0,-32768-i,i)


def checked(a,b,chunk=65536):
    if a.dtype!=torch.bfloat16 or b.dtype!=a.dtype or a.shape!=b.shape or a.device!=b.device or chunk<=0:raise ValueError('expected matching bf16 tensors and positive chunk')
    if not a.is_contiguous() or not b.is_contiguous():raise ValueError('contiguous benchmark outputs required')
    a=a.view(-1);b=b.view(-1);worst=torch.zeros((),device=a.device,dtype=torch.int32)
    for i in range(0,a.numel(),chunk):
        x=key(a[i:i+chunk]);y=key(b[i:i+chunk]);bad=(x.abs()>=0x7f80)|(y.abs()>=0x7f80)
        worst=torch.maximum(worst,torch.where(bad,65536,(x-y).abs()).amax())
    result=int(worst.item());return None if result==65536 else result


def main(out):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    values=torch.arange(65536).short().view(torch.bfloat16)
    finite=values[torch.isfinite(values)];v=finite[torch.argsort(finite.float())].contiguous()
    # The two zero encodings occupy adjacent positions, but share one ordinal.
    expected=torch.arange(v.numel(),dtype=torch.int32);z=(v==0).nonzero().flatten();assert z.tolist()==[32639,32640];expected[z[1]:]-=1;expected-=32639
    assert torch.equal(key(v),expected);assert checked(v[:-1],v[1:],31)==1
    bad=values[~torch.isfinite(values)];assert (key(bad).abs()>=0x7f80).all() and len(bad)==256
    assert checked(bad,bad) is None and checked(v[:0],v[:0])==0
    def pair(i,j):
        a=values[i:i+1];b=values[j:j+1];return dict(encodings=[i,j],submitted=submitted(a,b),checked=checked(a,b))
    cases=[pair(*p) for p in ((0,32768),(32769,0),(32769,1),(32639,65407),(32640,32640),(32705,32705),(32768,32769))]
    assert [r['checked'] for r in cases]==[0,1,2,65278,None,None,1]
    a=torch.randn(2049,2048).bfloat16();b=a.clone();b[0,0]=a[0,0].nextafter(torch.full((),float('inf'),dtype=a.dtype))
    rows=[]
    with tempfile.TemporaryDirectory() as td:
        for tag,fn in [('submitted',submitted),('checked',checked),('checked',checked),('submitted',submitted)]:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],profile_memory=True) as prof:res=fn(a,b)
            assert res==1;path=Path(td)/'trace.json';prof.export_chrome_trace(str(path));events=[e for e in json.loads(path.read_text())['traceEvents'] if e.get('name')=='[memory]' and e['args']['Device Type']==0];live=peak=0
            for e in sorted(events,key=lambda e:e['ts']):
                live+=e['args']['Bytes'];peak=max(peak,live);assert live>=0
            assert live==0;rows.append(dict(tag=tag,peak=peak))
    assert rows[:2]==rows[2:][::-1];print(cases,rows,flush=True)
    with out.open('x') as f:json.dump(dict(finite_encodings=len(v),nonfinite_encodings=len(bad),cases=cases,shape=list(a.shape),chunk=65536,rows=rows),f,indent=1)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('requires assertions')
    torch.manual_seed(54);main(Path(sys.argv[1]))
