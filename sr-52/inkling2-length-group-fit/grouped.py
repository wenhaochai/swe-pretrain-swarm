"""Exact sufficient statistics for the candidate-length slope at fixed temperature."""
import torch


class LengthFit:
    def __init__(self,lengths):
        f=torch.as_tensor(lengths,dtype=torch.float64).log1p()
        std=f.std(unbiased=False)
        self.feature=(f-f.mean())/std if std>0 else torch.zeros_like(f)
        self.values,self.index=self.feature.unique(sorted=True,return_inverse=True)
        self.parts=[]
        self.observed=f.new_zeros(())

    @torch.no_grad()
    def add(self,logits,y,scale):
        if not len(y): return
        prob=(logits.double()*scale).softmax(-1)
        mass=prob.new_zeros(len(y),len(self.values))
        mass.scatter_add_(1,self.index.expand_as(prob),prob)
        self.parts.append(mass)
        self.observed+=self.feature[y].sum()

    @torch.no_grad()
    def solve(self):
        if not self.parts or len(self.values)==1: return 0.
        mass=torch.cat(self.parts)
        lo,hi=-1.,1.
        for _ in range(28):
            mid=(lo+hi)/2
            shift=mid*self.values
            tilted=mass*(shift-shift.max()).exp()
            grad=((tilted@self.values)/tilted.sum(-1)).sum()-self.observed
            if grad>0: hi=mid
            else: lo=mid
        return (lo+hi)/2

    def retained_bytes(self):
        return sum(x.numel()*x.element_size() for x in [*self.parts,self.feature,self.values,self.index,self.observed])
