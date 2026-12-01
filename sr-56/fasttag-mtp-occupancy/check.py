"""Train-only MTP candidate occupancy, no training, scoring or fitted artifacts."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

root,data = map(lambda s: Path(s).resolve(),sys.argv[1:3])
for name,digest in [('train','3e79a1036fb01190cebedc9b10a7a74fd798e449db2aaf63e9c71e7bfeac15e8'),('model','b65db467d555b39b5fd41880cc003651f614ee5ef19912fdba1a412d585f17eb'),('atomic_tagger','d474c9a423792c007593fde80a4a6796e6296a5a5d8f2acba7c178aafa2eb432')]:
    assert hashlib.sha256((root/(name+'.py')).read_bytes()).hexdigest()==digest
sys.path[:0]=[str(root),'/task']; import train
src,off=train.load_source_tokens(data/'train'); dec=train.SourceDecoder(str(data/'tokenizer/tokenizer.json'))
tok=train.fit_copy_tokenizer(src,off,dec,4096,32,5657,slice_toks=1024,max_mb=4.)
tagger=train.ToolArgsTokenTagger(tok); assert tagger.enabled
torch.set_num_threads(1)
lut=torch.tensor([0,0,0,0,0,.5,1,1,0,.42]); cap=3072
rows=[]
for seed in (56,57):
    parts=[]; cats=[]
    for i in np.random.default_rng(seed).choice(len(off),64,replace=False):
        text,b,e=dec.decode_body(src,*map(int,off[i])); ids=tok.encode(text); assert tok.decode(ids)==text
        x=np.asarray(([tok.bos_id] if b else [])+ids+([tok.eos_id] if e else []),np.uint16)
        parts.append(x);cats.append(tagger.tag_session_slice(x,0,len(x)))
    edges=np.cumsum([0]+list(map(len,parts)));offs=np.column_stack((edges[:-1],edges[1:]))
    tokens=np.concatenate(parts); labels=np.concatenate(cats)
    _,hashes,shards,_,nsh=train.compute_prompt_hashes_and_shards(tokens,offs,tagger,16,seed)
    for T,B in [(16384,16),(32768,8)]:
        for ep in range(3):
            bins,bounds,cost=train.pack_epoch_sharded_bins(offs,T,shards,nsh,None,hashes,True,128,ep,[1024,2048,4096,8192,2048,-1]*2)
            perm=train.build_serpentine_workmatched_perm(bounds,cost,B,B//8,64,seed+1000,ep)
            steps=[]
            for ids in perm.reshape(-1,8,B//8):
                candidates=[[],[]]
                for rankbins in ids:
                    arr=[train.assemble_and_tag_bin_fast(tokens,labels,bins[i],T,tok.bos_id,tok.eos_id) for i in rankbins]
                    _,cat,valid=train.build_dense_targets(*map(np.stack,zip(*arr)),tok.eos_id)
                    w=lut[torch.from_numpy(cat.astype(np.int64))]; v=torch.from_numpy(valid)
                    candidates[0].append(w[1:]*(v[:-1]&v[1:]))
                    candidates[1].append(w[2:]*(v[:-2]&v[1:-1]&v[2:]))
                horizons=[]
                for ranks in candidates:
                    sel=[torch.topk(r,cap,sorted=False).values for r in ranks];pool=torch.topk(torch.cat(ranks),cap*8,sorted=False).values
                    counts=[int((q>0).sum()) for q in sel]; mass=sum(float(q.double().sum()) for q in sel); pooled=float(pool.double().sum())
                    assert counts==[min(cap,int((r>0).sum())) for r in ranks] and pooled>=mass
                    horizons.append(dict(nonzero=counts,mass=mass,pooled=pooled))
                steps.append(horizons)
            rows.append(dict(seed=seed,T=T,B=B,epoch=ep,bins=len(bins),pad=len(perm)-len(bins),steps=steps))
print(json.dumps(rows,indent=2))
