"""Matched byte-level TRAIN screen; not a submission or a 32K proxy."""
import gzip, itertools, json, math, sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
here = Path(__file__).resolve().parent
sys.path[:0] = [str(here.parent/'static-late-wide/recipe'), str(here), '/task']
import model as M
from native_panel import panel
from nanotb import score

T = 64
orders = [(4,8,16,32,8,-1), (4,8,16,8,32,-1)]

def samples():
    rng = np.random.default_rng(4949); crops = []; windows = []
    with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
        for line in itertools.islice(f, 512):
            raw = json.loads(line)['text'].encode()
            if len(raw)>T:
                i = rng.integers(len(raw)-T); crops.append(list(raw[i:i+T+1]))
    for text, spans, n in panel(score):
        raw = text.encode(); boundaries = np.cumsum([0]+[len(c.encode()) for c in text]); bits = np.zeros(len(raw),bool)
        for a,b in spans: bits[boundaries[a]:boundaries[b]] = True
        assert bits.sum()==n
        # Sample one contiguous block ending at an argument byte per draw; score only
        # its final 16 positions in arguments. Deduplicate overlapping target bytes.
        pos = np.flatnonzero(bits); pos=pos[pos>=T]; ends=rng.choice(pos,min(8,len(pos)),replace=False); seen=set(); rows=[]
        for end in ends:
            start=end-T; picks=[j for j in range(end-15,end+1) if bits[j] and j not in seen]; seen.update(picks)
            if picks: rows.append((torch.tensor(list(raw[start:end+1])), torch.tensor(picks)-start-1))
        assert rows; windows.append(rows)
    return torch.tensor(crops), windows

def fit(seed, order, crops):
    c=dict(M.CONFIG,window_schedule=order,heads=4,kv_heads=4,hidden=48,head_dim=64,mlp_dim=64,layers=6,vocab=256,eos_id=256)
    torch.manual_seed(seed); net=M.MHGAU(c); net.reset_parameters(seed); opt=torch.optim.AdamW(net.parameters(),lr=.001)
    co,si=M.rope_tables(T,32,c['rope_theta'],'cpu'); cu,mx,pos,keep=M.doc_boundaries_and_pos(crops[:1,:T],256)
    for step,idx in enumerate(np.random.default_rng(seed+491).choice(len(crops),96,replace=False)):
        z=crops[idx]; opt.zero_grad(); h=net.hidden(z[:-1],co,si,keep,cu,mx); loss=F.cross_entropy(net.lm_head(h),z[1:]); assert loss.isfinite(); loss.backward(); opt.step()
        if (step+1)%32==0: print(seed,order,step+1,float(loss.detach()),flush=True)
    return net.eval()

@torch.no_grad()
def evaluate(net,order,windows):
    for layer,w in zip(net.layers,order,strict=True): layer.window=w
    m=M._M(net,None,'cpu',T); rows=[]
    for blocks in windows:
        bits=0.; n=0
        for z,j in blocks:
            logits=m.logits(z[:-1][None])[0,j]; bits+=F.cross_entropy(logits,z[j+1],reduction='sum').item()/math.log(2); n+=len(j)
        rows.append([bits,n])
    return np.array(rows)

def main():
    out=Path(sys.argv[1]); torch.set_num_threads(1); crops,windows=samples(); records=[]
    for seed in ([int(sys.argv[2])] if len(sys.argv)>2 else (0,1)):
        assert seed in (0,1)
        cells=[]
        for train in orders:
            net=fit(seed,train,crops); cells.extend(evaluate(net,test,windows) for test in orders)
        a,b,c,d=[r[:,0] for r in cells]; n=cells[0][:,1]; assert all(np.array_equal(r[:,1],n) for r in cells)
        draw=np.random.default_rng(49).integers(24,size=(5000,24)); record=dict(seed=seed,target_bytes=int(n.sum()),cells=[r[:,0].sum()/n.sum() for r in cells])
        for key,x in [('matched',d-a),('switch_on_early',b-a),('switch_on_late',d-c),('interaction',(d-c)-(b-a))]:
            record[key]=dict(delta=x.sum()/n.sum(),negative_repos=int((x<0).sum()),ci=np.quantile(x[draw].sum(1)/n[draw].sum(1),[.025,.975]).tolist())
        records.append(record); print(record,flush=True)
    with out.open('x') as f: json.dump(records,f,indent=2); f.write('\n')

if __name__=='__main__': main()
