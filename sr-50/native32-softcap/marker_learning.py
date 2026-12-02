"""Matched CPU fits testing literal-marker crop selection at intermediate context."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from extra_replication import rows, M, T, Tokenizer, score, decode_offsets
import hashlib
import json
from itertools import islice
import numpy as np
import torch


def main(out):
    seed=3; n=512; torch.set_num_threads(1); torch.manual_seed(seed)
    ds=Path('/data/train'); src=T.load_tokens(ds); bounds=np.load(ds/'offsets.npy'); tok=Tokenizer.from_file('/data/tokenizer/tokenizer.json')
    cfg=dict(M.CONFIG,hidden=32,inter=64,layers=2,heads=4,kv_heads=4,head_dim=8); model=M.Qwen3(cfg); scorer=M._M(model,tok,torch.device('cpu'),n)
    stream=enumerate(rows(ds/'sessions.jsonl.gz')); excluded={row.get('repo_key') for _,row in islice(stream,6144)}
    panel={}; base=[]; mix=[]; switches=ties=gain=0; rng=np.random.default_rng(801); alt=np.random.default_rng(802)
    for i,row in stream:
        key=row.get('repo_key')
        if not key or key in panel: continue
        if len(panel)<16:
            if key in excluded: continue
            text=row['text']; ids=scorer.tokenize(text); off=decode_offsets(scorer,ids,text); a=score.assistant_spans(text); c=score.tool_call_spans(text,a); s=score.tool_args_spans(text,c)
            valid=np.flatnonzero(np.logical_and.reduce([score.model_output_mask(text,off,v) for v in (a,c,s)])); valid=valid[valid>=n]
            if len(valid)<16: continue
            panel[key]=[torch.tensor(ids[j-n:j+1]) for j in rng.choice(valid,16,replace=False)]
        else:
            lo,hi=map(int,bounds[i]);
            if hi-lo<n: continue
            def window(draw):
                j=int(draw.integers(lo,hi-n+1)); return torch.tensor(src[j:j+n].astype(np.int64))
            x=window(rng); base.append(x)
            if len(base)%4==0:
                y=window(alt); counts=[scorer.detokenize(z.tolist()).count('<tool_call>') for z in (x,y)]
                ties+=int(counts[1]==counts[0]);
                if counts[1]>counts[0]: x=y; switches+=1; gain+=counts[1]-counts[0]
            mix.append(x)
            if len(base)==128: break
    assert len(base)==128 and len(panel)==16 and switches==sum(not torch.equal(x,y) for x,y in zip(base,mix))
    co,si=M.rope_tables(n,8,cfg['rope_theta'],'cpu'); w=torch.ones(n); w[-1]=0
    @torch.no_grad()
    def evaluate():
        means=[]
        for seqs in panel.values():
            vals=[]
            for chunk in (seqs[:8],seqs[8:]):
                z=torch.stack(chunk); x=z[:,:-1].contiguous(); cu,mx=M.doc_boundaries(x); h=model.hidden(x.flatten(),co.repeat(len(x),1),si.repeat(len(x),1),cu,mx).reshape(len(x),n,-1)
                lg=(h[:,-1]@model.lm_head.weight.bfloat16().T).double(); vals.extend(((lg.logsumexp(1)-lg.gather(1,z[:,-1:])[:,0])/np.log(2)).tolist())
            means.append(np.mean(vals))
        return means
    curves=[]
    for windows in (base,mix):
        model.init_weights(seed); model.zero_grad(set_to_none=True); opt=T.MuonH(model); head=model.lm_head.weight; gw=torch.empty_like(head); before=evaluate()
        for step,x in enumerate(windows):
            model.zero_grad(set_to_none=True); cu,mx=M.doc_boundaries(x[None]); h=model.hidden(x,co,si,cu,mx); loss=T.ChunkedCE.apply(h,head,x.roll(-1),w,32,gw); assert loss.isfinite(); loss.backward(); head.grad=gw; f=T.lr_factor(step,len(windows)); opt.step(.01*f,.004*f)
        curves.append([before,evaluate()])
    assert curves[0][0]==curves[1][0]; d=np.subtract(curves[1][1],curves[0][1]); assert np.isfinite(d).all(); digest=lambda xs:hashlib.sha256(torch.stack(xs).numpy().tobytes()).hexdigest()
    result=dict(seed=seed,updates=128,context=n,targets_per_repo=16,panel_digest=digest([x for seqs in panel.values() for x in seqs]),uniform_digest=digest(base),marker_digest=digest(mix),changed_windows=switches,tied_pairs=ties,additional_markers=gain,initial=curves[0][0],control=curves[0][1],selected=curves[1][1],mean_delta=float(d.mean()),repos_improved=int((d<0).sum()))
    with out.open('x') as f: json.dump(result,f,indent=2); f.write('\n')
    print(result,flush=True)


if __name__=='__main__': main(Path(sys.argv[2]))
