"""Count near/far causal pairs in packed held TRAIN sessions; no attention timings."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'recipe'))
import train
from inkling_attn_fused import _build_far_pack

REL = 1024


def measure(ids,eos,real):
    cu,mx,pos,_ = train.M.doc_boundaries_and_pos_np(ids[None],eos)
    lengths=np.diff(cu).astype(np.int64)
    f=(lengths-REL).clip(0)
    pairs=int((lengths*(lengths+1)//2).sum()); far=int((f*(f+1)//2).sum())
    fq=(pos>=REL); fp=(pos+1-REL).clip(0)
    assert pairs==int((pos+1).sum()) and far==int(fp.sum())
    ds,de=(torch.from_numpy(np.repeat(x,lengths)) for x in (cu[:-1],cu[1:]))
    pack=_build_far_pack(ds,de,len(ids),REL,mx)
    if f.sum():
        qi,ki,cf,mf=pack
        assert np.array_equal(qi.numpy(),np.flatnonzero(fq))
        assert np.array_equal(ki.numpy(),np.flatnonzero(de.numpy()-np.arange(len(ids))>REL))
        assert np.array_equal(np.diff(cf.numpy()),f[f>0]) and mf==int(f.max())
    else: assert pack is None
    return dict(bins=1,eligible_bins=int(pack is not None),rows=len(ids),real_rows=real,far_rows=int(f.sum()),
                causal_pairs=pairs,far_pairs=far,padding_query_far_pairs=int(fp[real:].sum()))


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit-slice-tokens',type=int,default=4096)
    fit_slice=parser.parse_args().fit_slice_tokens
    torch.set_num_threads(1)
    src,offs=train.load_source_tokens('/data/train');dec=train.SourceDecoder('/data/tokenizer/tokenizer.json')
    held=np.sort(np.random.default_rng(4906).choice(len(offs),128,replace=False))
    tok=train.fit_copy_tokenizer(src,np.delete(offs,held,axis=0),dec,target_vocab=32768,fit_docs=2800,seed=0,slice_toks=fit_slice,system_macro=True)
    docs=[]
    for row in held:
        text,b,e=dec.decode_body(src,*map(int,offs[row]));docs.append(np.array(([tok.bos_id] if b else [])+tok.encode(text)+([tok.eos_id] if e else []),dtype=np.uint16))
    end=np.cumsum([len(x) for x in docs]);panel=np.stack((np.r_[0,end[:-1]],end),1);data=np.concatenate(docs);cats=np.zeros(len(data),np.uint8)
    _,hashes,*_=train.compute_prompt_hashes_and_shards(data,panel,train.ToolArgsTokenTagger(tok),1,1000)
    rows={}
    for t in [16384,32768]:
        bins=train.build_eval_aligned_bins(panel,t,sess_hashes=hashes,ctx_warmup=128,epoch=0)
        counts={}
        for segs in bins:
            ids,_,_=train.assemble_and_tag_bin_fast(data,cats,segs,t,tok.bos_id,tok.eos_id)
            for k,v in measure(ids,tok.eos_id,sum(hi-lo for _,lo,hi,_ in segs)).items():counts[k]=counts.get(k,0)+v
        rows[t]=counts
    print(json.dumps(dict(fit_slice_tokens=fit_slice,panel_sessions=len(held),macro_tokens=len(data),rel_extent=REL,rows=rows,scope='One crop/session; panel-local packing, one shard, epoch zero. Includes padding; not PPS-weighted or wall time.'),indent=2))


if __name__=='__main__':main()
