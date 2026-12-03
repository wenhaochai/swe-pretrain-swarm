"""Count actual v2 band-loop bounds for aligned padding versus extent spacing."""
from collections import Counter
import contextlib
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('far',HERE.parent/'data-v2-padding-far/run.py');far=importlib.util.module_from_spec(spec);spec.loader.exec_module(far);t=far.t;f=far.fused

def main():
    with patch.object(sys,'argv',['train.py','--data','/data/train','--out','unused']):a=t.parse()
    root='/data/train';T=a.seq_len;rel=a.rel_extent;F=f.InklingAttnFused;fm,fn=F.FWD_TILE[:2];bm,bn=F.BWD_TILE[:2];align=fn;assert fm==fn==bn and bn%bm==0 and T%align==0 and align<=rel==a.sliding_window and F.SPLIT_FAR
    info=t.ES.auto_discover_subsets(root);ids,off=t.load_source_tokens(root);dec=t.SourceDecoder('/data/tokenizer/tokenizer.json');measure=far.area.load('data-extra-packed-density').measure
    with contextlib.redirect_stdout(sys.stderr):tok=t.fit_copy_tokenizer(ids,off,dec,target_vocab=32768,fit_docs=2800,seed=0,max_mb=48,extra_gz_paths=list(info['paths'].values()))
    tag=t.ToolArgsTokenTagger(tok);rows=[];ref=json.loads((far.HERE/'results.json').read_text())
    for r in range(4,8):
        for w in range(2):
            counts=Counter()
            def sample(v,c,e):
                pos=int(np.flatnonzero(e)[-1])+1;baseline=None
                for name in ('stock','extent','tile'):
                    x=v.copy()
                    if pos<T and name!='stock':
                        assert x[pos-1]==tok.eos_id and (x[pos:]==tok.eos_id).all();x[pos:]=tok.bos_id
                        if name=='extent':x[pos+rel-1::rel]=tok.eos_id
                        else:x[pos//align*align+align-1::align]=tok.eos_id
                    cu=t.M.doc_boundaries_and_pos_np(x[None,:],tok.eos_id)[0];lens=np.diff(cu);s=torch.from_numpy(np.repeat(cu[:-1],lens));d=torch.from_numpy(np.repeat(cu[1:],lens));fl,_=f._block_bounds(s,d,T,True,rel,fm,fn);bl,bh=f._block_bounds(s,d,T,True,rel,bm,bn);iters=[(np.arange(fm,T+1,fm)-fl.numpy()+fn-1)//fn,(np.arange(bm,T+1,bm)-bl.numpy()+bn-1)//bn,(bh.numpy()-np.arange(0,T,bn)+bm-1)//bm];ff=f._far_index(s,d,rel);idx=None if ff is None else torch.stack(ff[:2]);y,cat,ok=t.build_dense_targets(x[None,:],c[None,:],e[None,:],tok.eos_id)
                    if baseline is None:baseline=iters,idx,y[ok],ok,cat
                    else:
                        assert (idx is baseline[1] is None or torch.equal(idx,baseline[1])) and np.array_equal(ok,baseline[3]) and np.array_equal(y[ok],baseline[2]) and np.array_equal(cat,baseline[4]);assert name!='tile' or all(np.array_equal(j,k) for j,k in zip(iters,baseline[0]))
                    counts[name+'_segments']+=len(lens)
                    for key,it in zip(('fwd','dq','dkv'),iters):counts[name+'_'+key]+=int(it.sum())
                counts['rows']+=1
            measure(info,tok,tag,r,T,w,sample);old=next(z['counts'] for z in ref['rows'] if (z['rank'],z['worker'])==(r,w));assert all(counts[k+'_segments']==old[k+'_all_segments'] for k in ('stock','extent'));rows.append(dict(rank=r,worker=w,counts=dict(counts)))
    print(json.dumps(dict(rows=rows,total=dict(sum((Counter(x['counts']) for x in rows),Counter())),align=align,scope='Actual CPU _block_bounds and _far_index on 128 previously measured TRAIN prefixes. Counts unweighted tile visits per single head/program set, not FLOPs or runtime. Does not establish gradient, GPU-speed or BPB equivalence.'),indent=2))

if __name__=='__main__':main()
