"""Fresh-process update profiler: python -I update_profile.py OWNER_DIR [flags]."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import statistics

sys.path[:0] = [str(Path(__file__).resolve().parent), '/task']
import bench
from bench import torch
import train as owner_train


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('owner'); p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--length',type=int,default=64); p.add_argument('--windows',type=int,default=1)
    p.add_argument('--vocab',type=int,default=512); p.add_argument('--keep',type=int,default=-1)
    p.add_argument('--updates',type=int,default=6); p.add_argument('--compile',action='store_true')
    a=p.parse_args(); assert a.updates>2 and a.length>=2 and a.windows>0
    torch.manual_seed(5457); torch.set_num_threads(1)
    lib=bench.load_alt()
    m=lib.Inkling2Mini(dict(lib.CONFIG,keep_final_layer=a.keep,vocab=a.vocab)).to(a.device)
    m.init_weights(5457); opt=owner_train.MuonH(m); gw=torch.zeros_like(m.lm_head.weight)
    if a.compile:
        lib.compile_blocks(); owner_train._ce_chunk_c=torch.compile(owner_train._ce_chunk)
        owner_train._adamh_c=torch.compile(owner_train._adamh)
    n=a.length*a.windows
    cu=torch.arange(a.windows+1,dtype=torch.int32,device=a.device)*a.length
    w=torch.ones(n,device=a.device); w[a.length-1::a.length]=0
    losses=[]; times=[]; peaks=[]
    for step in range(a.updates):
        ids=torch.randint(a.vocab,(n,),device=a.device); tgt=ids.roll(-1)
        m.zero_grad(set_to_none=True)
        if a.device=='cuda':
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        h=m.hidden(ids,cu,a.length)
        loss=owner_train.ChunkedCE.apply(h,m.lm_head.weight,tgt,w,8192,gw)
        loss.backward(); m.lm_head.weight.grad=gw
        opt.step(.01,.004)
        if a.device=='cuda':
            torch.cuda.synchronize(); peaks.append([torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()])
        times.append(time.perf_counter()-start); losses.append(loss.item())
        del h,loss
    assert all(map(math.isfinite,losses))
    digest=hashlib.sha256()
    for name,tensor in m.state_dict().items():
        digest.update(name.encode()); digest.update(tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
    print(json.dumps(dict(args=vars(a),losses=losses,sha256=digest.hexdigest(),
                          median_steps_s=1/statistics.median(times[2:]),step_seconds=times,
                          peak_allocated_reserved_bytes=list(map(max,zip(*peaks))) if peaks else None)))


if __name__=='__main__':main()
