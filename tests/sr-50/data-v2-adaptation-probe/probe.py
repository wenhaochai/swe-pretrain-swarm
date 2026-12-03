"""Sample position and retention sensitivity, preserving native BOS/EOS pretag convention."""
import hashlib,json,os,sys
from pathlib import Path
import numpy as np
runtime,cache,out=map(Path,sys.argv[1:]); sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(runtime/'train.py')=='a6626f2d1b230f49934ea50c7da4825ca9371f8e0ea75699ac307c10e70d77f6' and sha(cache)=='2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937'
os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(runtime));import train as tr
sys.argv=[sys.argv[0],'--data','/data','--out','/unused'];args=tr.parse();tok=tr.M.CopyTikTok.load(str(cache));tag=tr.ToolArgsTokenTagger(tok);src,off=tr.load_source_tokens('/data/train');dec=tr.SourceDecoder('/data/tokenizer/tokenizer.json');stored={};rows=[]
for frac in (1.,.75,.55):
    n=int(round(len(off)*frac));idx=np.linspace(0,len(off)-1,n,dtype=np.int64) if n<len(off) else np.arange(n)
    for name,start in [('first',0),('middle',(n-64)//2),('last',n-64)]:
        labels=[]
        for i in idx[start:start+64]:
            if i not in stored:
                text,b,e=dec.decode_body(src,*off[i]);body=tok.encode_to_numpy(text);ids=np.empty(len(body)+int(b)+int(e),np.int64);ids[int(b):int(b)+len(body)]=body
                if b:ids[0]=tok.bos_id
                if e:ids[-1]=tok.eos_id
                end=len(ids)-int(len(ids)>0 and ids[-1]==tok.eos_id);stored[i]=tag.tag_session_slice(ids[:end],0,len(ids))
            labels.append(stored[i])
        assert len(labels)==64;ends=np.cumsum(list(map(len,labels)));offs=np.column_stack((np.r_[0,ends[:-1]],ends));counts,*weights=tr.probe_corpus_adaptation(np.concatenate(labels),offs,args);share=float(sum(counts[6:8])/counts.sum())
        rows.append(dict(retention=frac,block=name,counts=counts.tolist(),argument_share=share,weights=weights));print(frac,name,share,weights,flush=True)
with out.open('x') as f:json.dump(dict(unique_docs=len(stored),defaults=[args.w_tc_shell,args.w_reply,args.anneal_min],blocks=rows),f,indent=2);f.write('\n')
