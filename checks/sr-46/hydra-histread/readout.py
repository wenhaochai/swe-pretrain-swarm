"""Exact sparse suffix histograms. No carried model, table, or state. FP32 head output."""
from collections import Counter
import math
import numpy as np
import torch


def blocks(row, eos, chunk=128, cap=.8):
    """Yield log bonus odds by row/token; chunk bounds working memory, not history."""
    assert chunk > 0 and 0 < cap <= 1
    tables = {}; tail = (); positions = []; tokens = []; logs = []; active = []
    for i,x in enumerate(map(int,row)):
        if x == eos:
            tables.clear(); tail=()
        else:
            for k in (1,2,4,8):
                if len(tail)<k: break
                key=tail[-k:]; cell=tables.get(key)
                if cell is None: cell=tables[key]=[0,Counter()]
                cell[0]+=1; cell[1][x]+=1
            tail=(tail+(x,))[-8:]; odds={}; inv_a=1.
            for k in (1,2,4,8):
                if len(tail)<k: break
                cell=tables.get(tail[-k:])
                if cell is None: continue
                n,counts=cell; factor=inv_a*.25
                for token,hits in counts.items(): odds[token]=odds.get(token,0.)+factor*hits
                inv_a*=1+n*.25
            if odds:
                scale=(cap/(1-cap))/(inv_a-1) if cap<1 and inv_a>1/(1-cap) else 1.
                j=len(active); active.append(i)
                for token,r in odds.items():
                    positions.append(j); tokens.append(token); logs.append(math.log(r*scale))
        if (i+1)%chunk==0 or i+1==len(row):
            if active:
                yield (np.asarray(active,np.int64),np.asarray(positions,np.int64),
                       np.asarray(tokens,np.int64),np.asarray(logs,np.float32))
            active=[]; positions=[]; tokens=[]; logs=[]


def mix_(z,ids,eos,chunk=128,cap=.8):
    """Add Z*B/A to the original unnormalized token mass, once per nonzero B."""
    assert z.dtype==torch.float32 and z.shape[:2]==ids.shape
    for b,row in enumerate(ids.detach().cpu().numpy()):
        for payload in blocks(row,eos,chunk,cap):
            i,j,t,log_r=[torch.as_tensor(x,device=z.device) for x in payload]
            norm=z[b].index_select(0,i).logsumexp(-1); src=i[j]
            z[b,src,t]=torch.logaddexp(z[b,src,t],norm[j]+log_r)
    return z
