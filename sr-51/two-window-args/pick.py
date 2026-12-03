"""Best of two same-session grid windows; stock wins ties."""
import numpy as np

def choose(w,nwin,slo,shi,T,warm,cats,tokens,eos):
    def value(i):
        a=slo if i==0 else shi-T if i==nwin-1 else slo+i*(T//2)
        start=a+max(1,warm if i else 0);end=a+T
        r=cats[start:end];return np.count_nonzero(((r==6)|(r==7))&(tokens[start:end]!=eos)&(tokens[start-1:end-1]!=eos))
    alt=(w+nwin//2)%nwin
    return alt if value(alt)>value(w) else w

def test():
    x=np.ones(17,int);r=np.zeros(17,int);assert choose(1,4,0,17,8,2,r,x,99)==1
    r[11:]=7;assert choose(1,4,0,17,8,2,r,x,99)==3
    x[10:]=99;assert choose(1,4,0,17,8,2,r,x,99)==1
