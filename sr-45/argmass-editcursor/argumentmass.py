"""Train-only sidecar. Sample three candidate anchor chunks in proportion to
argument coverage, then place the winning chunk in the supervised part of a
contiguous context. No synthetic examples or reordered tokens.
"""
import numpy as np

class ArgumentMass:
    stride=256
    def __init__(self,cats):
        self.n=len(cats)
        self.mass=np.empty((self.n+self.stride-1)//self.stride,dtype=np.int16)
        for p in range(0,len(self.mass),32768):
            a=np.asarray(cats[p*self.stride:min(self.n,(p+32768)*self.stride)])
            npad=(-len(a))%self.stride
            if npad: a=np.pad(a,(0,npad))
            # Each target receives equal importance regardless of copy label.
            self.mass[p:p+len(a)//self.stride]=np.count_nonzero((a.reshape(-1,self.stride)==6)|(a.reshape(-1,self.stride)==7),axis=1)
    def sample_window(self,lo,hi,T,warm,rng):
        # Evaluate candidate contexts on a compact sidecar. A uniform floor
        # retains negatives and differing tool histories. Candidate multiplicity
        # bounds the change in a window's sampling probability.
        n=hi-lo
        if n<=T:return lo
        starts=rng.integers(lo,hi-T+1,3)
        w=np.array([self.mass[(s+warm+self.stride-1)//self.stride:(s+T)//self.stride].sum(dtype=np.int32) for s in starts],dtype=float)
        w+=max(1.,.22*w.mean()); w/=w.sum()
        return int(starts[rng.choice(3,p=w)])
