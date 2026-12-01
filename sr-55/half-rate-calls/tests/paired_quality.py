"""CPU mechanism test only. python -I -B paired_quality.py /workspace/event-hourglass
A byte vocabulary with atomic call delimiters; real MHGAU, no pointer or TTA.
Train and holdout repositories are disjoint; samples are call-centered, not the judge distribution.
"""
import argparse, copy, gzip, hashlib, json, math, os, random, re, sys
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='', NANOTB_TRITON_CPU='0', NANOTB_CPU_BF16_TEST='0', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import numpy as np
import torch
from torch.nn import functional as F

T=160
O,C,E=256,257,258
OPEN,CLOSE=b'<tool_call>',b'</tool_call>'
RX=re.compile(rb'<tool_call>\s*\{[^{}]*?"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',re.S)

def sample(row,rng):
    text=row['text'].encode(); spans=list(RX.finditer(text))
    for m in rng.sample(spans,min(12,len(spans))):
        a,b=m.span(1); start=m.start(); end=m.end()-len(CLOSE)
        if a-start+10>T or b<=a: continue
        # Prefix never crosses a previous close/open: state starts inactive.
        pre=text[max(0,start-rng.randint(4,32)):start].split(CLOSE)[-1].split(OPEN)[-1]
        ids=list(pre)+[O]+list(text[start+len(OPEN):end])+[C]; off=len(pre)+1+a-start-len(OPEN)
        flags=np.zeros(len(ids),dtype=bool); flags[off:off+b-a]=True
        # Every input is T bytes/tags long; padding is after the final scored byte.
        valid=min(T,len(ids)-1); ids=ids[:T+1]+[E]*max(0,T+1-len(ids)); mask=np.zeros(T,dtype=bool); mask[:valid]=flags[1:valid+1]
        if mask.any(): yield (ids,mask,valid)

def main():
    p=argparse.ArgumentParser(); p.add_argument('source',type=Path); p.add_argument('--steps',type=int,default=240); p.add_argument('--seed',type=int,default=55); args=p.parse_args(); sys.path.insert(0,str(args.source.resolve())); import model as M
    torch.set_num_threads(1); torch.manual_seed(args.seed); rng=random.Random(3901); train=[]; hold=[]; tr=set(); te=set()
    with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
        for i,line in enumerate(f):
            if i==768: break
            r=json.loads(line); repo=r['repo_key']; held=int.from_bytes(hashlib.sha256(repo.encode()).digest()[:2],'little')%5==0
            group=hold if held else train; keys=te if held else tr
            for x in sample(r,rng): group.append((repo,*x)); keys.add(repo)
    assert not tr&te and len(te)>=4
    hold=rng.sample(hold,min(384,len(hold))); print('train/hold calls, repos:',len(train),len(hold),len(tr),len(set(x[0] for x in hold)),flush=True)
    cfg=dict(M.CONFIG,vocab=259,hidden=48,heads=2,kv_heads=2,head_dim=64,gate_groups=2,mlp_dim=96,layers=4,seq_len=T,eos_id=999,bos_id=998,eot_id=E,window_schedule=(64,-1))
    fixed=M.MHGAU(cfg); event=copy.deepcopy(fixed); event.c.update(call_open_id=O,call_close_id=C); nets=[fixed,event]; opts=[torch.optim.AdamW(n.parameters(),lr=.002) for n in nets]; rope=M.rope_tables(T,32,cfg['rope_theta'],'cpu'); order=random.Random(args.seed)
    def batch(rows):
        ids=torch.tensor([r[1] for r in rows]); mask=torch.from_numpy(np.stack([r[2] for r in rows])); valid=torch.arange(T)<torch.tensor([r[3] for r in rows])[:,None]; return ids,mask,valid
    def loss(n,ids):
        cu,mx,pos,keep=M.doc_boundaries_and_pos(ids[:,:-1],999); h=n.hidden(ids[:,:-1].reshape(-1),*(x[pos] for x in rope),keep,cu,mx); return F.cross_entropy(n.lm_head(h).float(),ids[:,1:].reshape(-1),reduction='none').view(-1,T)
    for step in range(1,args.steps+1):
        ids,mask,valid=batch(order.choices(train,k=4)); weight=valid*(.2+.8*mask)
        for n,opt in zip(nets,opts):
            opt.zero_grad(); l=(loss(n,ids)*weight).sum()/weight.sum(); l.backward(); torch.nn.utils.clip_grad_norm_(n.parameters(),1.); opt.step()
        if step in (1,60,120,args.steps):
            acc={}
            with torch.no_grad():
                for n in nets:n.eval()
                for j in range(0,len(hold),4):
                    rs=hold[j:j+4]; ids,mask,_=batch(rs); vals=[(loss(n,ids)*mask).sum(1).double().numpy()/math.log(2) for n in nets];
                    for q,r in enumerate(rs): acc.setdefault(r[0],np.zeros(3))[:] += (vals[0][q],vals[1][q],int(mask[q].sum()))
                for n in nets:n.train()
            arr=np.stack(list(acc.values())); summed=arr.sum(0); bpb=summed[:2]/summed[2]; draws=np.random.default_rng(99).integers(len(arr),size=(2000,len(arr))); boot=arr[draws].sum(1); ci=np.quantile((boot[:,1]-boot[:,0])/boot[:,2],[.025,.975]); print(json.dumps(dict(step=step,bytes=int(summed[2]),fixed=bpb[0],event=bpb[1],delta=bpb[1]-bpb[0],repo_bootstrap_ci=ci.tolist())),flush=True)
if __name__=='__main__': main()
