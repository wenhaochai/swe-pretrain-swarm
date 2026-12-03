"""Native pack geometry on identical uniformly sampled TRAIN sessions, no model or disk cache."""
import contextlib
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'data-ref-v1-15m/recipe'));import train as t


def prepare(seed=4917,exclude_seed=None):
    root='/data/train';info=t.ES.auto_discover_subsets(root);src,off=t.load_source_tokens(root);dec=t.SourceDecoder('/data/tokenizer/tokenizer.json')
    with contextlib.redirect_stdout(sys.stderr):tok=t.fit_copy_tokenizer(src,off,dec,target_vocab=32768,fit_docs=2800,seed=0,max_mb=48,extra_gz_paths=list(info['paths'].values()))
    tag=t.ToolArgsTokenTagger(tok);ids=[];cats=[];full=0
    pool=np.arange(len(off));excluded=[] if exclude_seed is None else np.random.default_rng(exclude_seed).choice(len(off),128,replace=False)
    chosen=np.random.default_rng(seed).choice(np.setdiff1d(pool,excluded),128,replace=False);assert not set(chosen)&set(excluded)
    for i in np.sort(chosen):
        s,hb,he=dec.decode_body(src,*map(int,off[i]));v=np.asarray(([tok.bos_id] if hb else [])+list(tok.encode_to_numpy(s))+([tok.eos_id] if he else []),dtype=np.uint16);j=len(v)-int(v[-1]==tok.eos_id);c=tag.tag_session_slice(v[:j].astype(np.int64),0,len(v));assert len(c)==len(v)
        _,ca,val=t.build_dense_targets(v[None,:],c[None,:],np.ones((1,len(v)),bool),tok.eos_id);full+=int((val&np.isin(ca,[6,7])).sum());ids.append(v);cats.append(c)
    edges=np.cumsum([0]+list(map(len,ids)));offs=np.stack([edges[:-1],edges[1:]],1);ids=np.concatenate(ids);cats=np.concatenate(cats);_,hs,_,_,_=t.compute_prompt_hashes_and_shards(ids,offs,tag,1,0)
    return tok,ids,cats,offs,hs,full


def main():
    tok,ids,cats,offs,hs,full=prepare();rows=[]
    for T in (16384,32768):
        for one in (False,True):
            bins=t.build_eval_aligned_bins(offs,T,one_win_per_sess=one,sess_hashes=hs,epoch=0);nv=na=0
            for b in bins:
                v,c,e=t.assemble_and_tag_bin_fast(ids,cats,b,T,tok.bos_id,tok.eos_id);_,ca,val=t.build_dense_targets(v[None,:],c[None,:],e[None,:],tok.eos_id);nv+=int(val.sum());na+=int((val&np.isin(ca,[6,7])).sum())
            assert 0<na<=full and (one or na==full);pos=len(bins)*T;rows.append(dict(T=T,one_window=one,bins=len(bins),positions=pos,valid=nv,args=na,args_per_position=na/pos,retained=na/full))
    print(json.dumps(dict(sessions=len(offs),full_args=full,rows=rows,scope='Uniform TRAIN sample, single unsharded pool without resampling. Epoch-zero actual segment/target assembly; full-cycle counts, not wall-clock training or BPB.'),indent=2))

if __name__=='__main__':main()
