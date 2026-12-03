"""Inspect actual v2 global-layer far-index tuples for matched extra tail spacings."""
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
spec=importlib.util.spec_from_file_location('area',HERE.parent/'data-v2-row-area/run.py');area=importlib.util.module_from_spec(spec);spec.loader.exec_module(area);t=area.t
import inkling_attn_fused as fused

def main():
    assert Path(fused.__file__).resolve().parent==Path(t.__file__).resolve().parent
    with patch.object(sys,'argv',['train.py','--data','/data/train','--out','unused']):a=t.parse()
    rel=a.rel_extent;T=a.seq_len;measure=area.load('data-extra-packed-density').measure;root='/data/train';info=t.ES.auto_discover_subsets(root);ids,off=t.load_source_tokens(root);dec=t.SourceDecoder('/data/tokenizer/tokenizer.json')
    with contextlib.redirect_stdout(sys.stderr):tok=t.fit_copy_tokenizer(ids,off,dec,target_vocab=32768,fit_docs=2800,seed=0,max_mb=48,extra_gz_paths=list(info['paths'].values()))
    tag=t.ToolArgsTokenTagger(tok);rows=[];old=json.loads((HERE.parent/'data-v2-padding-metadata/results.json').read_text())
    for rank in range(4,8):
        for wid in range(2):
            counts=Counter()
            def record(v,c,e):
                pos=int(np.flatnonzero(e)[-1])+1;stock_targets=t.build_dense_targets(v[None,:],c[None,:],e[None,:],tok.eos_id);stock_idx=None
                for name in ('stock','native','extent'):
                    x=v.copy()
                    if name!='stock' and pos<T:
                        assert x[pos-1]==tok.eos_id and (x[pos:]==tok.eos_id).all();x[pos:]=tok.bos_id
                        if name=='native':t._pad_tail_2048(x,pos,T,tok.eos_id)
                        else:x[pos+rel-1:T:rel]=tok.eos_id
                    y,cat,ok=t.build_dense_targets(x[None,:],c[None,:],e[None,:],tok.eos_id);assert np.array_equal(stock_targets[2],ok) and np.array_equal(stock_targets[0][ok],y[ok]) and np.array_equal(stock_targets[1],cat)
                    cu=t.M.doc_boundaries_and_pos_np(x[None,:],tok.eos_id)[0];lens=np.diff(cu);start=np.repeat(cu[:-1],lens);end=np.repeat(cu[1:],lens);f=fused._far_index(torch.from_numpy(start),torch.from_numpy(end),rel);positive=np.maximum(lens-rel,0);counts[name+'_all_segments']+=len(lens);counts[name+'_nonempty_far_segments']+=int((positive>0).sum());counts[name+'_far_tokens']+=int(positive.sum());idx=np.empty((2,0),dtype=np.int64)
                    if f is not None:
                        q,k,fc,mx=f;assert np.array_equal(fc.diff().numpy(),positive) and mx==max(positive);idx=np.stack([q.numpy(),k.numpy()]);assert idx.shape[1]==int(positive.sum());counts[name+'_padding_queries']+=int((idx[0]>=pos).sum())
                    if name=='stock':stock_idx=idx
                    else:assert np.array_equal(idx[:,idx[0]<pos],stock_idx);assert name!='extent' or np.array_equal(idx,stock_idx)
                counts['windows']+=1
            measure(info,tok,tag,rank,T,wid,record);prev=next(r['counts'] for r in old['rows'] if (r['rank'],r['worker'])==(rank,wid));assert counts['stock_all_segments']==prev['stock_segments'] and counts['native_all_segments']==prev['stride_segments'];rows.append(dict(rank=rank,worker=wid,counts=dict(counts)))
    sums=sum((Counter(r['counts']) for r in rows),Counter());print(json.dumps(dict(rows=rows,totals=dict(sums),rel_extent=rel,scope='Same TRAIN prefixes as segment study. Actual frozen _far_index on CPU tensors; no attention kernels timed. Counts once per row, not multiplied by layers or training steps. Equal gather indices do not mean equal cu metadata, near-band work, gradients or BPB.'),indent=2))

if __name__=='__main__':main()
