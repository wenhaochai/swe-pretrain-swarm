"""Locate the short-sequence limit of the storage saving (one scoring window)."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from check_return import alloc, bpb


class Projection:
    bos_id=None
    def __init__(self,table,w,context,dtype): self.table,self.w,self.context,self.dtype=table,w,context,dtype
    def logits(self,ids):
        h=self.table[ids.flatten()]; w=self.w.bfloat16()
        out=torch.empty(h.shape[0],w.shape[0],dtype=self.dtype)
        for i in range(0,len(h),4096):
            z=h[i:i+4096]@w.T
            out[i:i+4096]=z.float() if self.dtype==torch.float32 else z
            del z
        return out[None]


def main(path):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(55)
    v,d=2048,64; table=torch.randn(v,d).bfloat16();w=torch.randn(v,d); rows=[]
    with tempfile.TemporaryDirectory() as td:
        for n in (65,2048,2049,4096,4097,8193):
            ids=torch.randint(v,(n,)).tolist(); hs=[]; peaks=[]
            for arm in 'ABBA':
                model=Projection(table,w,n,torch.float32 if arm=='A' else torch.bfloat16)
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],profile_memory=True) as prof: bits=bpb.token_bits(model,ids,'cpu')
                row=alloc(prof,Path(td)/'p.json');assert row['retained']==0
                hs.append(hashlib.sha256(bits.tobytes()).hexdigest());peaks.append(row['peak'])
            assert len(set(hs))==1 and peaks[:2]==peaks[2:][::-1]
            rows.append(dict(n=n,abba_peak=peaks,bits_sha256=hs[0])); print(rows[-1],flush=True)
    with path.open('x') as f: json.dump(rows,f,indent=1)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('assertions required')
    main(Path(sys.argv[1]))
