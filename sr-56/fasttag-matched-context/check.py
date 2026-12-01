import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

root,data=map(lambda s:Path(s).resolve(),sys.argv[1:])
for name,sha in [('train','3e79a1036fb01190cebedc9b10a7a74fd798e449db2aaf63e9c71e7bfeac15e8'),('model','b65db467d555b39b5fd41880cc003651f614ee5ef19912fdba1a412d585f17eb'),('atomic_tagger','d474c9a423792c007593fde80a4a6796e6296a5a5d8f2acba7c178aafa2eb432')]:
    assert hashlib.sha256((root/(name+'.py')).read_bytes()).hexdigest()==sha
sys.path[:0]=[str(root),'/task'];import train
from nanotb import score,appl
for mod,sha in [(score,'e7ad4cdf0de3994d1f161c429a90854ad7c4a3830880a00b235d1c409f621be3'),(appl,'bdc41c3ef1f3c24884cea07de78ab176fcc408fbcbaf03c3aef26c05eb9c84b3')]:assert hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()==sha
src,off=train.load_source_tokens(data/'train'); dec=train.SourceDecoder(str(data/'tokenizer/tokenizer.json'))
tok=train.fit_copy_tokenizer(src,off,dec,4096,32,5657,slice_toks=1024,max_mb=4.);model=SimpleNamespace(detokenize=tok.decode)
ref,fast=train._ReferenceTagger(tok),train.ToolArgsTokenTagger(tok)
assert fast.enabled and ref.enabled

# Reuse one fixed training vocabulary so differing tokenizations do not confound context.
rows=[]
for seed in (56,57):
    parts=[];cats=[];masks=[]
    for ix in np.random.default_rng(seed).choice(len(off),24,replace=False):
        lo,hi=off[ix];text,hb,he=dec.decode_body(src,int(lo),int(hi));ids=tok.encode(text)
        offsets=appl.decode_offsets(model,ids,text);assert tok.decode(ids)==text and offsets is not None
        asp=score.assistant_spans(text);tc=score.tool_call_spans(text,asp);ag=score.tool_args_spans(text,tc)
        mask=np.ones(len(ids),bool)
        for spans in (asp,tc,ag):mask &= score.model_output_mask(text,offsets,spans)
        arr=np.asarray(([tok.bos_id] if hb else [])+ids+([tok.eos_id] if he else []),dtype=np.uint16)
        lab=fast.tag_session_slice(arr,0,len(arr));assert np.array_equal(lab,ref.tag_session_slice(arr,0,len(arr)))
        parts.append(arr);cats.append(lab);masks.append(np.pad(mask,(int(hb),int(he))))
    edges=np.cumsum([0]+list(map(len,parts)));offs=np.column_stack((edges[:-1],edges[1:]))
    tokens=np.concatenate(parts);labels=np.concatenate(cats);judge=np.concatenate(masks)
    _,hashes,_,_,_=train.compute_prompt_hashes_and_shards(tokens,offs,fast,1,seed)
    plans=[]
    for epoch in range(4):
        arms=[]
        for T in (16384,32768):
            bins=train.build_eval_aligned_bins(offs,T,one_win_per_sess=True,sess_hashes=hashes,ctx_warmup=128,epoch=epoch)
            arm=[]
            for segs in bins:
                ids,cat,elig=train.assemble_and_tag_bin_fast(tokens,labels,segs,T,tok.bos_id,tok.eos_id)
                tgt,ct,valid=train.build_dense_targets(ids[None],cat[None],elig[None],tok.eos_id)
                train_arg=np.isin(ct,[6,7,9]) & valid
                pos=warm=boundary=0;good=[];depth=[];pred=[]
                for _,lo,hi,sf in segs:
                    idx=np.flatnonzero(judge[lo:hi]);warm+=int((idx<sf).sum());idx=idx[idx>=sf]
                    dest=pos+idx;ok=dest>0
                    ok[ok] &= (ids[dest[ok]-1]!=tok.eos_id) & (tokens[lo+idx[ok]]!=tok.eos_id)
                    boundary+=int((~ok).sum());q=dest[ok]-1;assert np.array_equal(tgt[q],tokens[lo+idx[ok]]) and valid[q].all()
                    # Depth counts preceding segment tokens, not any previous packed session.
                    good.extend((lo+idx[ok]).tolist());depth.extend(idx[ok].tolist());pred.extend(q.tolist());pos+=hi-lo
                projected=np.zeros(T,bool);projected[pred]=True
                arm.append((np.asarray(good,np.int64),int(np.count_nonzero(np.asarray(depth)>=16384)),T-pos,warm,boundary,int((projected & ~train_arg).sum()),int((~projected & train_arg).sum())))
            arms.append(arm)
        plans.append(arms)
    # Each permutation replicate draws without replacement. Use the full smaller
    # available exposure (in 32K units) on both arms separately in each epoch.
    reps=[]
    for rep in range(32):
        result=[]
        for k,T in enumerate((16384,32768)):
            seen=np.zeros(len(tokens),bool);exposure=occ=deep=pad=warm=boundary=judge_only=train_only=0
            for epoch,arms in enumerate(plans):
                budget=min(len(arms[0])//2,len(arms[1]))*32768
                rng=np.random.default_rng((seed,epoch,k,rep,2026))
                for j in rng.permutation(len(arms[k]))[:budget//T]:
                    idx,dep,pa,wa,bo,jo,to=arms[k][j];seen[idx]=True;exposure+=T;occ+=len(idx);deep+=dep;pad+=pa;warm+=wa;boundary+=bo;judge_only+=jo;train_only+=to
            result.append(dict(T=T,exposure=exposure,occ=occ,unique=int(seen.sum()),deep=deep,padding=pad,warm=warm,boundary=boundary,judge_only=judge_only,train_only=train_only))
        assert result[0]['exposure']==result[1]['exposure']>0 and result[0]['deep']==0
        reps.append(result)
    rows.append(dict(seed=seed,docs=len(parts),source_retokenized=len(tokens),source_arg=int(judge.sum()),bin_counts=[[len(a) for a in arms] for arms in plans],replicates=reps))
print(json.dumps(dict(rows=rows),indent=2))
