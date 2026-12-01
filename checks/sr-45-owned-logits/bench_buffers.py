"""Synthetic CPU replay of the row-buffer operations; no training or dev data."""
import json
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'sr-45/owned-logits'))
from pointer import SessionPointer
import rendercopy as rc


@torch.no_grad()
def main():
    torch.set_num_threads(2); torch.manual_seed(141)
    reports=[]
    for T,V in [(1024,8192),(2048,16384)]:
        ids=torch.arange(T)%71 + 1
        enter, leave, eos=V-1,V-2,V-3
        for start in range(96,T,256): ids[start]=enter;ids[min(start+31,T-1)]=leave
        tok=SimpleNamespace(special_tokens={'<tool_call>':enter,'</tool_call>':leave}, pb=[b'x']*V)
        k=torch.arange(V); ptr=SessionPointer(32,k,k.repeat(3,1)).eval(); bonus=rc.Bonus().eval()
        h=torch.randn(T,32); base=torch.randn(T,V); reference=None; times={False:[],True:[]}
        for n in range(5):
            for ip in ([False,True] if n%2==0 else [True,False]):
                inp=base.clone(); tic=time.perf_counter()
                p=ptr.apply_to_logits(ids,h,inp,enter,leave,-1,eos=eos,inplace=ip)
                out=rc.apply_bonus(ids,tok,p,bonus,eos_id=eos,inplace=ip)
                z=out.view(1,T,V) if ip else torch.cat([out.view(1,T,V)],dim=0)
                dt=time.perf_counter()-tic
                if n: times[ip].append(dt)
                assert (inp.data_ptr()==p.data_ptr())==ip and (p.data_ptr()==out.data_ptr())==ip
                if not ip: assert torch.equal(inp,base)
                if reference is None: reference=z.clone()
                assert torch.equal(z,reference)
                del inp,p,out,z
        reports.append(dict(T=T,V=V,dense_buffer_MiB=T*V*4/(2**20),
            baseline_median_ms=1000*statistics.median(times[False]), owned_median_ms=1000*statistics.median(times[True]),
            timed_samples_per_arm=4, cpu_threads=2, bitwise_equal=True))
    print(json.dumps(reports, indent=2))


if __name__=='__main__':main()
