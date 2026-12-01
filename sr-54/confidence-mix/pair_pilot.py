"""CPU-only latency/correctness pilot: two-expert identity/sharp mixture vs submitted triple.
No packaged recipe change. python -I pair_pilot.py
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
from confidence import apply_call


def pair(rows, ids, start, stop, chunk=64):
    # A single scalar is sufficient: posterior log odds of sharp vs identity.
    odds = rows.new_tensor(math.log(1/6),dtype=torch.float64)
    for a in range(start,stop,chunk):
        b = min(a+chunk,stop); x = rows[a:b]; n = min(b,len(ids)-1)-a
        xs = 1.15*x; z = x.logsumexp(1); zs = xs.logsumexp(1); y = ids[a+1:a+1+n,None]
        ev = (xs[:n].gather(1,y)[:,0]-zs[:n]).double()-(x[:n].gather(1,y)[:,0]-z[:n]).double()
        prefix = torch.cat([odds[None],odds+ev.cumsum(0)])
        h = prefix[:b-a].float(); base = torch.nn.functional.logsigmoid(-h)-z; sharp = torch.nn.functional.logsigmoid(h)-zs
        x.copy_(torch.logaddexp(x+base[:,None],xs+sharp[:,None])); odds = prefix[-1]


def check():
    g = torch.Generator().manual_seed(5471); worst = 0.; tail = 0.
    for scale in (0.,1.,10.):
        x = torch.randn(141,127,generator=g)*scale; ids = torch.randint(127,(141,),generator=g); a = 5
        for b in (69,140,141):
            ref = x.clone().double(); h = torch.tensor([.75,.125],dtype=torch.float64).log().log_softmax(0)
            for i in range(a,b):
                lp = torch.stack([ref[i].log_softmax(0),(ref[i]*1.15).log_softmax(0)])
                ref[i] = (lp+h[:,None]).logsumexp(0)
                if i+1<len(ids): h = (h+lp[:,ids[i+1]]).log_softmax(0)
            actual = x.clone(); pair(actual,ids,a,b); worst = max(worst,(actual-ref).abs().max().item())
            for cut in (6,31,68,b):
                prefix=x[:cut].clone(); pair(prefix,ids[:cut],a,cut); tail=max(tail,(prefix-actual[:cut]).abs().max().item())
    print('max sequential FP64 error, prefix change',worst,tail,flush=True); assert worst<3e-5 and tail<1e-5


def bench():
    g = torch.Generator().manual_seed(5472); x = torch.randn(512,32768,generator=g); ids = torch.randint(x.shape[1],(len(x),),generator=g)
    for length in (32,128,512):
        timings = {'pair':[],'triple':[]}
        for i in range(9):
            for name,fn in ([('pair',pair),('triple',apply_call)][::1 if i%2==0 else -1]):
                buf=x[:length].clone(); now=time.perf_counter(); fn(buf,ids[:length],0,length); dt=time.perf_counter()-now
                if i: timings[name].append(1000*dt)
        print('active rows',length,'warm CPU median ms',{k:round(np.median(v),3) for k,v in timings.items()},flush=True)


if __name__=='__main__':
    torch.set_num_threads(2); check(); bench()
