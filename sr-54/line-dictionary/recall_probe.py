"""Does shifted half-stride context preserve prior complete 8-token strings?
Same arguments and train-only fit as line_probe.py. No tokenizer artifacts saved.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
import line_probe as lp


def latest(ids, good, query, n):
    # Fixed-length byte strings as dict keys: no probabilistic hash collisions.
    # Prefix at position p can only retrieve sources ending at or before p-n.
    blocked=np.r_[0,np.cumsum(~good)]; raw=memoryview(np.ascontiguousarray(ids)).cast('B'); item=ids.dtype.itemsize
    seen={}; out=np.full(len(query),-1,np.int64); nxt=0
    for j,p in enumerate(query):
        while nxt+n<=p-n+1:
            if blocked[nxt+n]==blocked[nxt]: seen[bytes(raw[nxt*item:(nxt+n)*item])]=nxt
            nxt+=1
        if p+1>=n: out[j]=seen.get(bytes(raw[(p+1-n)*item:(p+1)*item]),-1)
    return out


def test():
    rng=np.random.default_rng(0)
    for n in (1,2,3,8):
        for length in range(2,48):
            ids=rng.integers(3,size=length,dtype=np.int32); good=rng.uniform(size=length)>.2; query=np.arange(length)
            want=[]
            for p in query:
                ok=[s for s in range(p+2-2*n) if good[s:s+n].all() and np.array_equal(ids[s:s+n],ids[p+1-n:p+1])];want.append(max(ok,default=-1))
            assert np.array_equal(want,latest(ids,good,query,n))


def run(root,seed,n=8):
    toks,off=lp.load_source_tokens(root/'train'); dec=lp.SourceDecoder(root/'tokenizer/tokenizer.json')
    sampled=np.random.default_rng(seed).permutation(len(off))[:704]; fit,ev=sampled[:576],sampled[576:]
    tok=lp.fit_copy_tokenizer(toks,off,dec,32768,256,seed,exclude_src_set=set(ev),slice_toks=2048,max_mb=8)
    def doc(d):
        a,b=off[d]; s,hb,he=dec.decode_body(toks,int(a),int(b)); return ('<|begin_of_text|>' if hb else '')+s
    savings=lp.collections.Counter(); dfs=lp.collections.Counter()
    for d in fit:
        _,_,_,matches=lp.encode_record(doc(d),tok); keys=set()
        for a,b,r,k in matches:savings[k]+=b-a-1;keys.add(k)
        dfs.update(keys)
    table=set(sorted([k for k in savings if dfs[k]>=4],key=lambda k:(-savings[k],k))[:2048]);rows=[]
    for d in ev:
        text=doc(d);ids,starts,c2b,matches=lp.encode_record(text,tok);keep=np.ones(len(ids),bool);untouched=keep.copy();prev=0
        for a,b,r,k in matches:
            if k in table and a>=prev: keep[a+1:b]=False;untouched[a:b]=False;prev=b
        mask=np.zeros(len(ids),bool)
        for a,b in lp.tool_args_spans(text,lp.tool_call_spans(text,lp.assistant_spans(text))):
            i=starts.searchsorted(c2b[a]);j=starts.searchsorted(c2b[b],side='right')-1;mask[i:j]=True
        pos=np.flatnonzero(mask);assert np.all(untouched[pos]); i2b=np.flatnonzero(keep);b2i=keep.cumsum()-1
        base=lp.bounds(len(ids))[pos];new=i2b[lp.bounds(len(i2b))[b2i[pos]]]
        src=latest(ids,np.ones(len(ids),bool),pos,n);readable=latest(ids,untouched,pos,n)
        # Entire query prefix must be present too. In practice newly scored tails have long histories.
        valid=(src>=base)&(pos-n+1>=base);oracle=(src>=new)&(pos-n+1>=new)
        pre=np.r_[0,np.cumsum(~untouched)];qok=(pos+1>=n)&(pre[pos+1]==pre[np.maximum(0,pos+1-n)])
        actual=(readable>=new)&(pos-n+1>=new)&qok
        assert np.all(~actual|oracle)
        rows.append([len(pos),valid.sum(),oracle.sum(),actual.sum(),sum(oracle&~valid),sum(valid&~oracle),sum(actual&~valid),sum(valid&~actual)])
    rows=np.asarray(rows);print('tags total/base/oracle/atomic/oracle_gained/lost/atomic_gained/lost; sums',rows.sum(0).tolist());boot=rows[np.random.default_rng(seed+1).integers(len(rows),size=(2000,len(rows)))].sum(1)
    for c in (2,3):print('fraction delta vs base',c,(rows[:,c]-rows[:,1]).sum()/rows[:,0].sum(),np.quantile((boot[:,c]-boot[:,1])/boot[:,0],[.025,.975]).tolist())


if __name__=='__main__':
    test(); run(Path(sys.argv[2]),int(sys.argv[3]))
