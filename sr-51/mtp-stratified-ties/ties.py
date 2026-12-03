"""Select systematic midpoints within the existing three MTP priority tiers."""
import torch


def select(w,k):
    # Stable ordering makes each priority tier an ordered run of source positions.
    order=torch.argsort(w,descending=True,stable=True);j=torch.arange(k,device=w.device)
    n1=(w==1.).sum();n2=(w==.5).sum();end=torch.where(j<n1,n1,torch.where(j<n1+n2,n1+n2,len(w)))
    start=torch.where(j<n1,0,torch.where(j<n1+n2,n1,n1+n2));quota=(end.clamp(max=k)-start).clamp_min(1)
    ix=order[start+((2*(j-start)+1)*(end-start))//(2*quota)]
    return w[ix],ix


def test():
    for w in [torch.ones(11),torch.tensor([0.,1.,.5,1.,.5,0.,1.,.5,1.,1.,.5]),torch.zeros(6)]:
        for k in range(1,len(w)+1):
            v,ix=select(w,k);assert len(ix.unique())==k and torch.equal(v,w[ix]) and torch.equal(v.sort().values,w.topk(k).values.sort().values)
    assert select(torch.ones(12),3)[1].tolist()==[2,6,10]

if __name__=='__main__':test()
