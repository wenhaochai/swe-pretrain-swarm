"""Short-context paired check on sampled held TRAIN argument targets; adapted from sr-48 #9547ebc @a37c1463d; see #c80f61b."""
import gzip
import json
from pathlib import Path
import importlib.util
import sys
import numpy as np
import torch
from tokenizers import Tokenizer

here=Path(__file__).resolve().parent
sys.path[:0]=[str(here/'recipe'),'/task']
import model as treatment
import train
spec=importlib.util.spec_from_file_location('native_serial',here.parents[1]/'sr-50/native32-muon/recipe/model.py')
control=importlib.util.module_from_spec(spec); spec.loader.exec_module(control)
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
    for name,M in [('serial',control),('matched_gain',treatment)]:
        cfg=dict(M.CONFIG,hidden=32,inter=96,layers=2,heads=4,kv_heads=4,head_dim=8)
        net=M.Qwen3(cfg); net.init_weights(0); opt=train.MuonH(net)
        rope=M.rope_tables(T,8,cfg['rope_theta'],'cpu')
        def evalrow(row,sl=None):
            x=row[:-1]; cu,mx=M.doc_boundaries(x[None]); h=net.hidden(x,*rope,cu,mx); y=row[1:]
            if sl is not None: h,y=h[sl],y[sl]
            return torch.nn.functional.cross_entropy((h@net.lm_head.weight.bfloat16().T).float(),y,reduction='none')
        def evaluate():
            with torch.no_grad():
                vs=[torch.cat([evalrow(r,sl) for r,sl in ws]).double() for ws in held]
                return dict(nll=torch.cat(vs).mean().item(),per_repo=[v.mean().item() for v in vs],counts=[v.numel() for v in vs])
        with torch.no_grad():
            x=net.embed(batches[0][:-1]).bfloat16(); blk=net.layers[0]
            q,k,v=M.block_pre(x,blk.input_layernorm,blk.q_proj.weight,blk.k_proj.weight,blk.v_proj.weight,
                              blk.q_norm,blk.k_norm,*rope,blk.H,blk.KV,blk.hd,blk.eps)
            cu,_=M.doc_boundaries(batches[0][None,:-1]); cuts=cu.tolist()
            att=torch.cat([torch.nn.functional.scaled_dot_product_attention(q[a:b].transpose(0,1),k[a:b].transpose(0,1),
                           v[a:b].transpose(0,1),is_causal=True).transpose(0,1) for a,b in zip(cuts,cuts[1:])])
            branch=M.rms_norm(att.flatten(1)@blk.o_proj.weight.bfloat16().T,blk.post_attn_layernorm,blk.eps)
            rms_ratio=(branch.float().square().mean()/x.float().square().mean()).sqrt().item()
        start=evaluate(); train_nll=[]
        for step,row in enumerate(batches):
            net.zero_grad(set_to_none=True); loss=evalrow(row).mean(); loss.backward(); f=train.lr_factor(step,96); opt.step(.01*f,.004*f); train_nll.append(loss.item())
        out[name]=dict(initial_branch_to_input_rms=rms_ratio,start=start,end=evaluate(),mean_first16=float(np.mean(train_nll[:16])),mean_last16=float(np.mean(train_nll[-16:])))
        print(name,out[name],file=sys.stderr,flush=True)
    c,p=(out[k]['end'] for k in ('serial','matched_gain'))
    assert c['counts']==p['counts'] and abs(c['nll']-9.80185)<0.001
    delta=p['nll']-c['nll']; wins=sum(b<a for a,b in zip(c['per_repo'],p['per_repo']))
    print(json.dumps(dict(arms=out,delta=delta,wins=wins,passed=delta<0 and wins>=5),indent=2))

if __name__=='__main__': main()
