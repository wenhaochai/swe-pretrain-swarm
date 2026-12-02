"""Train-only audit of first-two-window coverage on a repo-disjoint tokenizer panel."""
import collections
import gzip
import itertools
import json
import os
from pathlib import Path
import sys

import numpy as np


def main(src):
    def audit(ev,args):
        if ev in ('open','os.listdir','os.scandir') and args and isinstance(args[0], (str, bytes, os.PathLike)):
            if Path(os.path.abspath(os.fsdecode(args[0]))).is_relative_to('/data/dev'):
                raise RuntimeError('unexpected dev access')
    sys.addaudithook(audit)
    sys.path.insert(0,src)
    import train as t
    from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes
    from nanotb.appl import decode_offsets
    from nanotb.bpb import plan
    root=Path('/data/train'); front=[]; fit=[]; check=[]
    with gzip.open(root/'sessions.jsonl.gz','rt') as f:
        for i,line in enumerate(itertools.islice(f,1024)):
            doc=json.loads(line); front.append((i,doc.get('repo_key')))
    rng=np.random.default_rng(15103); repos=sorted({r for _,r in front if r});rng.shuffle(repos); held=set(repos[:len(repos)//4]); rng.shuffle(front)
    seen=set()
    for i,r in front:
        if not r or r in seen: continue
        target=check if r in held else fit
        if len(target)<(48 if r in held else 192):target.append(i);seen.add(r)
    assert len(check)==48 and len(fit)==192
    ids,offs=t.load_source_tokens(str(root));dec=t.SourceDecoder('/data/tokenizer/tokenizer.json')
    tok=t.fit_copy_tokenizer(ids,offs[fit],dec,target_vocab=32768,fit_docs=len(fit),seed=15103,max_mb=8)
    class Codec:
        detokenize=staticmethod(tok.decode)
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from compare_estimators import compare
    tag=t.ToolArgsTokenTagger(tok); count=collections.Counter(); by_doc=[]; rows=[]; pooled_bytes=0
    freq=np.full((2,tok.vocab_size),0.5,dtype=np.float64)
    for i in fit:
        text,_,_=dec.decode_body(ids,*map(int,offs[i])); z=np.asarray(tok.encode(text), dtype=np.int64); categories=tag.tag_session_slice(z,0,len(z)); freq[0]+=np.bincount(z,minlength=tok.vocab_size); freq[1]+=np.bincount(z[np.isin(categories,[6,7])],minlength=tok.vocab_size)
    bits=-np.log2(freq/freq.sum(axis=1,keepdims=True))
    with gzip.open(root/'sessions.jsonl.gz','rt') as f:
        for i,line in enumerate(itertools.islice(f,max(check)+1)):
            if i not in check: continue
            text=json.loads(line)['text'];x=tok.encode(text); assert tok.decode(x)==text
            off=decode_offsets(Codec(),x,text); assert off is not None and len(off)==len(x)
            args=tool_args_spans(text,tool_call_spans(text,assistant_spans(text))); mask=model_output_mask(text,off,args); flat=np.asarray(x,dtype=np.int64); cats=tag.tag_session_slice(flat,0,len(flat)); proxy=np.isin(cats,[6,7]); w=plan(len(x),32768,None,x[0]); stop=w[min(1,len(w)-1)][1]; cut=int(off[stop-1,1]); first=sum(len(text[a:min(b,cut)].encode()) for a,b in args if a<cut); total=span_bytes(text,args)
            count.update(dict(docs=1,long_docs=int(len(w)>2),windows=len(w),evaluated_windows=min(2,len(w)),args_bytes=total,early_bytes=first,proxy_early_piece_bytes=int(tok.pb_lens[flat[:stop][proxy[:stop]]].sum()),args_tokens=int(mask.sum()),early_tokens=int(mask[:stop].sum()),tok_fp=int((proxy[:stop] & ~mask[:stop]).sum()),tok_fn=int((~proxy[:stop] & mask[:stop]).sum())))
            by_doc.append(first/total if total else None)
            assert not mask[0]
            if mask[:stop].any():
                windows=[]
                for _,hi,s,_ in w:
                    target=flat[s:hi][mask[s:hi]]; windows.append((len(target),*bits[:,target].sum(axis=1)))
                rows.append(windows);pooled_bytes+=total
    vals=[x for x in by_doc if x is not None];print(json.dumps(dict(sampling=compare(rows,pooled_bytes),sampled_docs=len(rows),sampled_bytes=pooled_bytes,counts=count,median_doc_fraction=float(np.median(vals)),fit_repos=len(fit),eval_repos=len(check),vocab=tok.vocab_size),indent=2))


if __name__=='__main__': main(sys.argv[1])
