"""Runtime rank index of eligible role-6/7 targets; no cross-call scoring state."""
import numpy as np

class Index:
    block=256
    def __init__(self,cats,tokens,eos):
        n=len(tokens);assert n==len(cats)
        b=self.block;blocks=(n+b-1)//b;self.n=n
        self.bits=np.zeros(blocks*(b//8),dtype=np.uint8);self.prefix=np.zeros(blocks+1,dtype=np.int64)
        for lo in range(0,n,1<<20):
            hi=min(lo+(1<<20),n);r=cats[lo:hi];mask=((r==6)|(r==7))&(tokens[lo:hi]!=eos)
            mask[1:] &= tokens[lo:hi-1]!=eos;mask[0] &= lo>0 and tokens[lo-1]!=eos
            packed=np.packbits(mask,bitorder='little');self.bits[lo//8:lo//8+len(packed)]=packed
            counts=np.add.reduceat(mask,np.arange(0,len(mask),b),dtype=np.int64);i=lo//b
            self.prefix[i+1:i+1+len(counts)]=self.prefix[i]+np.cumsum(counts)
        self.view=memoryview(self.bits)

    def rank(self,k):
        i,r=divmod(k,self.block);a=i*(self.block//8);q,s=divmod(r,8)
        count=int(self.prefix[i])+int.from_bytes(self.view[a:a+q],'little').bit_count()
        return count+((self.view[a+q]&((1<<s)-1)).bit_count() if s else 0)

    def choose(self,w,nwin,slo,shi,T,warm):
        def value(i):
            a=slo if i==0 else shi-T if i==nwin-1 else slo+i*(T//2)
            return self.rank(a+T)-self.rank(a+max(1,warm if i else 0))
        alt=(w+nwin//2)%nwin
        return alt if value(alt)>value(w) else w
