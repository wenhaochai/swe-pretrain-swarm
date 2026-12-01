import numpy as np
from tapes import CallTapes


class CallSampler:
    """Pack random whole-call tapes. All sampled docs come from this rank's train split."""
    def __init__(self,toks,cats,offs,tok,seed,rank,p_inc):
        self.toks,self.cats,self.offs=toks,cats,offs
        self.builder=CallTapes(tok)
        self.rng=np.random.default_rng((seed,rank,1009)); self.tok=tok
        lens=offs[:,1]-offs[:,0]; p=p_inc.astype(np.float64)*np.sqrt(lens); self.cdf=np.cumsum(p/p.sum())
        self.pending=[]

    def draw(self):
        while not self.pending:
            d=min(len(self.offs)-1,self.cdf.searchsorted(self.rng.random()))
            a,b=self.offs[d]; x=self.toks[a:b]
            calls=list(self.builder.calls(x)); self.rng.shuffle(calls)
            for s,e in calls[:3]:
                if s>=e: continue
                prefix=self.builder.tape(x,s)
                chunks=list(range(s,e,1536)); self.rng.shuffle(chunks)
                # Choose one chunk per call. Chunking uses the exact same causal anchors at evaluation.
                for q in chunks[:1]:
                    l=max(s,q-768); r=min(e,q+1536)
                    row=np.concatenate([prefix,x[l:r],[self.tok.eos_id]])
                    tags=np.zeros(len(row),np.uint8); tags[len(prefix)+q-l:-1]=self.cats[a+q:a+r]; tags[-1]=1
                    self.pending.append((row,tags))
        return self.pending.pop()

    def batch_row(self,T):
        ids=np.full(T,self.tok.bos_id,dtype=np.int64); cats=np.zeros(T,np.uint8); valid=np.zeros(T,bool)
        n=0
        while n<T:
            row,tags=self.draw()
            if n+len(row)>T and n>0:
                self.pending.append((row,tags)); break
            k=min(len(row),T-n); ids[n:n+k]=row[:k]; cats[n:n+k]=tags[:k]; valid[n:n+k]=True; n+=k
        if n<T:
            ids[n+255::256]=self.tok.eos_id
        return ids,cats,valid
