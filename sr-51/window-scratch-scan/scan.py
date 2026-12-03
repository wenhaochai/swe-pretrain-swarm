"""Exact count with two thread-local byte buffers, no per-token index."""
from threading import local
import numpy as np

class Scan:
    def __init__(self,cats,tokens,eos):
        self.cats=np.asarray(cats);self.tokens=np.asarray(tokens);self.eos=eos;self.local=local()
        assert self.cats.dtype==np.uint8 and self.tokens.ndim==self.cats.ndim==1 and len(tokens)==len(cats)

    def choose(self,w,nwin,slo,shi,T,warm):
        buf=getattr(self.local,'buf',None)
        if buf is None or len(buf[0])<T:
            buf=(np.empty(T,np.uint8),np.empty(T,np.bool_));self.local.buf=buf
        def value(i):
            a=slo if i==0 else shi-T if i==nwin-1 else slo+i*(T//2)
            lo=a+max(1,warm if i else 0);hi=a+T;n=hi-lo
            role=buf[0][:n];valid=buf[1][:n]
            np.bitwise_and(self.cats[lo:hi],254,out=role);np.equal(role,6,out=role)
            np.not_equal(self.tokens[lo:hi],self.eos,out=valid);np.bitwise_and(role,valid,out=role)
            np.not_equal(self.tokens[lo-1:hi-1],self.eos,out=valid);np.bitwise_and(role,valid,out=role)
            return np.count_nonzero(role)
        alt=(w+nwin//2)%nwin
        return alt if value(alt)>value(w) else w
