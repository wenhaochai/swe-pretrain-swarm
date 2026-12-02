"""Short-context paired check on sampled held TRAIN argument targets; see #9547ebc."""
import gzip
import json
from pathlib import Path
import runpy
import numpy as np
import torch
from tokenizers import Tokenizer

p=runpy.run_path(str(Path(__file__).with_name('paired.py')))
from nanotb import score


def main():
    torch.set_num_threads(1)
    T=128; rng=np.random.default_rng(4805)
    tok=Tokenizer.from_file('/data/tokenizer/tokenizer.json'); tok.no_truncation()
    seen=set(); fit=[]; held=[]
    with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
        for line in f:
            r=json.loads(line); key=r['repo_key']
            if not key or key in seen: continue
            text=r['text']; enc=tok.encode(text,add_special_tokens=False); ids=enc.ids
            if len(ids)<67: continue
            if len(seen)<12:
                seen.add(key); continue
            if len(ids)<T+1: continue
            seen.add(key)
            if len(fit)<24: fit.append(np.array(ids,np.int64)); continue
            args=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text)))
            mask=score.model_output_mask(text,np.asarray(enc.offsets),args); targets=np.flatnonzero(mask & (np.arange(len(ids))>0))
            if len(targets)<4: continue
            windows=[]
            for target in rng.choice(targets,4,replace=False):
                lo=int(np.clip(target-T//2,0,len(ids)-T-1)); selection=np.flatnonzero(mask[lo+1:lo+T+1]); assert target-lo-1 in selection
                if len(selection)>16: selection=np.sort(rng.choice(selection,16,replace=False))
                windows.append((torch.tensor(ids[lo:lo+T+1]),torch.tensor(selection)))
            held.append(windows)
            if len(held)==8:break
    assert len(fit)==24 and len(held)==8
    batches=[]
    for _ in range(96):
        ids=fit[int(rng.integers(len(fit)))]; lo=int(rng.integers(len(ids)-T)); batches.append(torch.from_numpy(ids[lo:lo+T+1]))
    out={}
    for name,M in [('global',p['control']),('grouped',p['treatment'])]:
        cfg=dict(M.CONFIG,hidden=32,inter=96,layers=2,heads=4,kv_heads=4,head_dim=8)
        net=M.Qwen3(cfg); net.init_weights(0); opt=p['train'].MuonH(net)
        rope=M.rope_tables(T,8,cfg['rope_theta'],'cpu')
        def evalrow(row,sl=None):
            x=row[:-1]; cu,mx=M.doc_boundaries(x[None]); h=net.hidden(x,*rope,cu,mx); y=row[1:]
            if sl is not None: h,y=h[sl],y[sl]
            return torch.nn.functional.cross_entropy((h@net.lm_head.weight.bfloat16().T).float(),y,reduction='none')
        def evaluate():
            with torch.no_grad():
                vs=[torch.cat([evalrow(r,sl) for r,sl in ws]).double() for ws in held]
                return dict(nll=torch.cat(vs).mean().item(),per_repo=[v.mean().item() for v in vs],counts=[v.numel() for v in vs])
        start=evaluate(); train_nll=[]
        for step,row in enumerate(batches):
            net.zero_grad(set_to_none=True); loss=evalrow(row).mean(); loss.backward(); f=p['train'].lr_factor(step,96); opt.step(.01*f,.004*f); train_nll.append(loss.item())
        out[name]=dict(start=start,end=evaluate(),mean_first16=float(np.mean(train_nll[:16])),mean_last16=float(np.mean(train_nll[-16:])))
        print(name,out[name],file=p['sys'].stderr,flush=True)
    print(json.dumps(out,indent=2))

if __name__=='__main__': main()
