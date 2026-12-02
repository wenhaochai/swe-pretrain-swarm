"""Short-context paired check on sampled held TRAIN argument targets; see #fe01116."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
import torch
from tokenizers import Tokenizer

here=Path(__file__).resolve().parent
sys.path[:0]=[str(here/'recipe'), '/task']
import model, train
import importlib.util
parent=here.parent/'native-adaptive-output'/'recipe'
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod
control=load_module('control_model',parent/'model.py')
control.A=load_module('control_adaptive',parent/'adaptive.py')
assert model.A.SHORT==1024 and control.A.SHORT==4096
from nanotb import score


def fixture(panel,rng,tok,T):
    seen=set(); fit=[]; held=[]
    with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
        for line in f:
            r=json.loads(line); key=r['repo_key']
            if not key or key in seen: continue
            text=r['text']; enc=tok.encode(text,add_special_tokens=False); ids=enc.ids
            if len(ids)<67: continue
            if len(seen)<12+64*panel:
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
    return fit,held


def main():
    torch.set_num_threads(1)
    panel,seed=map(int,sys.argv[1:]); assert (panel in (0,1) and seed in (0,1)) or (panel,seed)==(2,2)
    T=128; rng=np.random.default_rng(4805+panel)
    tok=Tokenizer.from_file('/data/tokenizer/tokenizer.json'); tok.no_truncation()
    fit,held=fixture(panel,rng,tok,T)
    batches=[]
    for _ in range(96):
        ids=fit[int(rng.integers(len(fit)))]; lo=int(rng.integers(len(ids)-T)); batches.append(torch.from_numpy(ids[lo:lo+T+1]))
    out={}
    counts=np.bincount(np.concatenate(fit),minlength=model.CONFIG['vocab'])
    for name,M in [('4k',control),('1k',model)]:
        cfg=dict(M.CONFIG,hidden=32,inter=96,layers=2,heads=4,kv_heads=4,head_dim=8)
        net=M.Qwen3(cfg)
        net.configure(counts)
        net.init_weights(seed); opt=train.MuonH(net)
        rope=M.rope_tables(T,8,cfg['rope_theta'],'cpu')
        def evalrow(row,sl=None):
            x=row[:-1]; cu,mx=M.doc_boundaries(x[None]); h=net.hidden(x,*rope,cu,mx); y=row[1:]
            if sl is not None: h,y=h[sl],y[sl]
            if sl is not None:
                lp=M.A.log_probs(h,net.lm_head.weight,net.bias,net.ordinal)
                return -lp.gather(1,y[:,None]).squeeze(1)
            gw=torch.empty_like(net.lm_head.weight); net.lm_head.weight.grad=gw
            return M.A.RoutedCE.apply(h,net.lm_head.weight,y,torch.ones(len(y)),64,gw,net.bias,net.ordinal,M.A.SHORT,M.A.BLOCK)
        def evaluate():
            with torch.no_grad():
                vs=[torch.cat([evalrow(r,sl) for r,sl in ws]).double() for ws in held]
                return dict(nll=torch.cat(vs).mean().item(),per_repo=[v.mean().item() for v in vs],counts=[v.numel() for v in vs])
        start=evaluate(); train_nll=[]
        for step,row in enumerate(batches):
            net.zero_grad(set_to_none=True); loss=evalrow(row).mean(); loss.backward(); f=train.lr_factor(step,96); opt.step(.01*f,.004*f); train_nll.append(loss.item())
        out[name]=dict(start=start,end=evaluate(),mean_first16=float(np.mean(train_nll[:16])),mean_last16=float(np.mean(train_nll[-16:])))
        print(name,out[name],file=sys.stderr,flush=True)
    print(json.dumps(out,indent=2))

if __name__=='__main__': main()
