"""Small matched native TRAIN-only generalization screen. Invoke once per recipe."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from tokenizers import Tokenizer

sys.path[:0] = [str(Path(sys.argv[1]).resolve()), '/task']
import model as M
import train as T
from nanotb import score
from nanotb.appl import decode_offsets


def main(out):
    torch.set_num_threads(1); torch.manual_seed(0)
    cfg=dict(M.CONFIG, hidden=32, inter=64, layers=2, heads=4, kv_heads=4, head_dim=8)
    net=M.Qwen3(cfg); net.init_weights(0); opt=T.MuonH(net); head=net.lm_head.weight
    scorer=M._M(net,Tokenizer.from_file('/data/tokenizer/tokenizer.json'),torch.device('cpu'),64)
    src=T.load_tokens('/data/train'); offsets=np.load('/data/train/offsets.npy'); panel={}; windows=[]
    rng=np.random.default_rng(500); draw=np.random.default_rng(501); n=64
    with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
        for i,line in enumerate(f):
            row=json.loads(line); key=row.get('repo_key')
            if not key or key in panel: continue
            if len(panel)<8:
                text=row['text']; ids=scorer.tokenize(text); off=decode_offsets(scorer,ids,text)
                a=score.assistant_spans(text); c=score.tool_call_spans(text,a); s=score.tool_args_spans(text,c)
                valid=np.flatnonzero(np.logical_and.reduce([score.model_output_mask(text,off,v) for v in (a,c,s)])); valid=valid[valid>=n]
                if len(valid)<4: continue
                j=draw.choice(valid,4,replace=False); panel[key]=[torch.tensor(ids[k-n:k+1]) for k in j]
            else:
                lo,hi=map(int,offsets[i]);
                if hi-lo<n: continue
                # Confirm the packed session indexed by the JSON stream is the same text.
                ids=scorer.tokenize(row['text']); packed=src[lo:hi]
                assert np.array_equal(ids,packed) or np.array_equal(ids,packed[1:-1]) or np.array_equal(ids,packed[:-1]) or np.array_equal(ids,packed[1:])
                j=int(rng.integers(lo,hi-n+1)); windows.append(torch.tensor(src[j:j+n].astype(np.int64)))
                if len(windows)==128: break
    assert len(windows)==128 and len(panel)==8
    co,si=M.rope_tables(n,8,cfg['rope_theta'],'cpu'); w=torch.ones(n); w[-1]=0; gw=torch.empty_like(head)
    @torch.no_grad()
    def assess():
        rows=[]
        for seqs in panel.values():
            vals=[]
            for seq in seqs:
                z=scorer.logits(seq[None,:-1])[0,-1].double(); vals.append(float(z.logsumexp(0)-z[seq[-1]])/np.log(2))
            rows.append(np.mean(vals))
        return rows
    before=assess()
    for step,x in enumerate(windows):
        net.zero_grad(set_to_none=True); cu,mx=M.doc_boundaries(x[None]); h=net.hidden(x,co,si,cu,mx)
        loss=T.ChunkedCE.apply(h,head,x.roll(-1),w,16,gw); assert loss.isfinite(); loss.backward(); head.grad=gw
        factor=T.lr_factor(step,len(windows)); opt.step(.01*factor,.004*factor)
    after=assess(); assert np.isfinite(after).all()
    digest=lambda xs:hashlib.sha256(torch.stack(xs).numpy().tobytes()).hexdigest()
    result=dict(updates=len(windows),input_tokens=n*len(windows),windows_digest=digest(windows),panel_digest=digest([x for ss in panel.values() for x in ss]),targets_per_repo=4,initial_bits_per_target=before,final_bits_per_target=after)
    with out.open('x') as f: json.dump(result,f,indent=2); f.write('\n')
    print(result,flush=True)


if __name__=='__main__': main(Path(sys.argv[2]))
