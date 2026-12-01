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

# Mirror the trainer's two outer-token flags, but never count them as judge arguments.
parts=[]; cats=[]; masks=[]
for ix in np.linspace(0,len(off)-1,min(16,len(off)),dtype=np.int64):
    lo,hi=off[ix]; text,hb,he=dec.decode_body(src,int(lo),int(hi))
    ids=tok.encode(text); assert tok.decode(ids)==text
    offsets=appl.decode_offsets(model,ids,text); assert offsets is not None
    asp=score.assistant_spans(text); tc=score.tool_call_spans(text,asp); ag=score.tool_args_spans(text,tc)
    mask=np.ones(len(ids),bool)
    for spans in (asp,tc,ag): mask &= score.model_output_mask(text,offsets,spans)
    arr=np.asarray(([tok.bos_id] if hb else [])+ids+([tok.eos_id] if he else []),dtype=np.uint16)
    labels=fast.tag_session_slice(arr,0,len(arr)); assert np.array_equal(labels,ref.tag_session_slice(arr,0,len(arr)))
    parts.append(arr); cats.append(labels); masks.append(np.pad(mask,(int(hb),int(he))))
edges=np.cumsum([0]+[len(x) for x in parts]); offs=np.column_stack((edges[:-1],edges[1:]))
tokens=np.concatenate(parts); labels=np.concatenate(cats); judge=np.concatenate(masks)
assert np.array_equal(np.isin(labels,[6,7]),judge)
_,hashes,_,_,_=train.compute_prompt_hashes_and_shards(tokens,offs,fast,1,56)
rows=[]
for T in (16384,32768):
    seen=np.zeros(len(tokens),bool)
    for epoch in range(4):
        bins=train.build_eval_aligned_bins(offs,T,one_win_per_sess=True,sess_hashes=hashes,ctx_warmup=128,epoch=epoch)
        selected=warm=boundary=exposed=damped=0; prev=int(seen.sum())
        for segs in bins:
            ids,cat,elig=train.assemble_and_tag_bin_fast(tokens,labels,segs,T,tok.bos_id,tok.eos_id)
            targets,ct,valid=train.build_dense_targets(ids[None],cat[None],elig[None],tok.eos_id)
            actual=np.isin(ct,[6,7,9]) & valid; want=np.zeros(T,bool); pos=0
            for _,lo,hi,sf in segs:
                # Work in source-target coordinates, independent of numpy roll.
                idx=np.flatnonzero(judge[lo:hi]); selected+=len(idx); warm+=int((idx<sf).sum())
                idx=idx[idx>=sf]; dest=pos+idx; ok=dest>0
                ok[ok] &= (ids[dest[ok]-1]!=tok.eos_id) & (tokens[lo+idx[ok]]!=tok.eos_id)
                boundary+=int((~ok).sum()); pred=dest[ok]-1; want[pred]=True
                assert np.array_equal(targets[pred],tokens[lo+idx[ok]])
                seen[lo+idx[ok]]=True; pos+=hi-lo
            assert np.array_equal(actual,want); exposed+=int(actual.sum()); damped+=int(((ct==9)&actual).sum())
        assert selected==warm+boundary+exposed
        rows.append(dict(T=T,epoch=epoch,bins=len(bins),selected=selected,warm_suppressed=warm,boundary_suppressed=boundary,valid_arg=exposed,valid_cat9=damped,new_unique=int(seen.sum())-prev,cumulative_unique=int(seen.sum())))
print(json.dumps(dict(sessions=len(parts),all_args=int(judge.sum()),rows=rows),indent=2))
