import hashlib,importlib.util,json,sys,time
from pathlib import Path
from statistics import median
import numpy as np
owner,patched=map(Path,sys.argv[1:3]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(owner/'train.py')=='09e44b1bc4485d8cbe0ddd4cfd632ec912dd3b81985f77cf2fcbf6c1a7e3d9cf' and sha(owner/'model.py')=='f11caf2939da70e881ec658aae37028577dd18bfc5f7e4fd5ae1f7c6763af50f' and sha(patched)=='506ac0c1e88014744d82ebbc094a3cf5424d35ed1b5224ac864baf104f390c60';sys.path.insert(0,str(owner));import train
sp=importlib.util.spec_from_file_location('candidate',patched);cand=importlib.util.module_from_spec(sp);sp.loader.exec_module(cand);sys.path.append('/task');from nanotb.appl import decode_offsets
from nanotb.score import assistant_spans,tool_call_spans,tool_args_spans,model_output_mask,span_bytes
src,off=train.load_source_tokens('/data/train');dec=train.SourceDecoder('/data/tokenizer/tokenizer.json');tok=train.fit_copy_tokenizer(src,off[:512],dec,32768,256,0,max_mb=4.);assert tok.system_bodies
args=(tok.pat_str,tok.mergeable_ranks,tok.special_tokens,tok.vocab_size,tok.bos_id,tok.eos_id,tok.system_bodies);mods=(train.M,cand);wrappers=[];init=[]
for i in range(8):
    pair=[None,None]
    for k in (i%2,1-i%2):
        t=time.perf_counter();codec=mods[k].CopyTikTok(*args);pair[k]=time.perf_counter()-t
        if i==0:
            m=object.__new__(mods[k]._M);m.tok=codec;m._is_custom=True;wrappers.append(m)
    init.append(pair)
a,b=wrappers
for i in range(tok.vocab_size):assert a.detokenize([i])==b.detokenize([i])
for ids in [[],[0,1],list('漢'.encode()),list('🐈'.encode()),[255,255],list('�'.encode())]:
    for make in (list,tuple,iter):assert a.detokenize(make(ids))==b.detokenize(make(ids))
for text in ('','漢🐈é','x�y','x�','<|eot_id|>','\x00'):
    ids=a.tokenize(text);assert ids==b.tokenize(text) and a.detokenize(ids)==b.detokenize(ids)==text
    x,y=[decode_offsets(m,ids,text) for m in wrappers];assert (x is None and y is None) or np.array_equal(x,y)

def prep(m,text):
    ids=list(m.tokenize(text));assert m.detokenize(ids)==text;sp=assistant_spans(text);off=decode_offsets(m,ids,text);assert off is not None and len(off)==len(ids)
    tc=tool_call_spans(text,sp);args=tool_args_spans(text,tc);mo=model_output_mask(text,off,sp);mt=mo&model_output_mask(text,off,tc) if tc else np.zeros(len(ids),bool);ma=mt&model_output_mask(text,off,args) if args else np.zeros(len(ids),bool)
    return ids,off,mo,mt,ma,[span_bytes(text,s) for s in (sp,tc,args)]
rows=[]
for seed in (56,57):
    idx=np.random.default_rng(seed).choice(np.arange(512,len(off)),8,replace=False);texts=[dec.decode_body(src,*map(int,off[i]))[0] for i in idx];counts=None;pairs=[]
    for i in range(5):
        ts=[None,None];out=[None,None]
        for k in ((i+seed)%2,1-(i+seed)%2):
            t=time.perf_counter();out[k]=[prep(wrappers[k],s) for s in texts];ts[k]=time.perf_counter()-t
        assert all(all(np.array_equal(v,w) for v,w in zip(x,y)) for x,y in zip(*out));counts=[sum(len(x[0]) for x in out[0]),sum(int(x[4].sum()) for x in out[0]),sum(x[5][2] for x in out[0])];assert counts[-1]>0
        if i:pairs.append(ts)
    rows.append(dict(seed=seed,docs=len(idx),tokens=counts[0],ranked_positions=counts[1],argument_bytes=counts[2],pairs=pairs,ratio=median(x/y for x,y in pairs)))
print(json.dumps(dict(vocab=tok.vocab_size,build_seconds=init,rows=rows),indent=2))
