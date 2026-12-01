"""Verify the expansion independently of training, using only synthetic rows."""
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
from count_init import spread_map, install


def main():
    gen=torch.Generator().manual_seed(51)
    for rank,dim in [(8,128),(32,512),(48,768)]:
        n=53; k=rank*4; q=spread_map(rank,k)
        torch.testing.assert_close(q@q.T,torch.eye(rank),atol=1e-6,rtol=0)
        di,do=torch.randn(2,n,rank,generator=gen); di[3].zero_(); do[4].zero_()
        torch.testing.assert_close((di@q)@(do@q).T,di@do.T,atol=1e-5,rtol=2e-5)
        al=torch.arange(n)%7!=0; ar=torch.arange(n)%11!=0
        inp,out=torch.randn(2,n,dim,generator=gen); old=[inp.clone(),out.clone()]
        install(inp,out,(di,do,al,ar),[1,2])
        for w,b,d,active in zip((inp,out),old,(di,do),(al,ar)):
            mask=active&(d.norm(dim=1)>0); mask[[1,2]]=False
            assert torch.equal(w[~mask],b[~mask]) and torch.equal(w[:,k:],b[:,k:])
            v=w[mask,:k]; norms=b[mask,:k].norm(dim=1)
            torch.testing.assert_close(v.norm(dim=1),norms)
            torch.testing.assert_close(v/norms[:,None],torch.nn.functional.normalize(d[mask]@q))
        print(f'rank={rank} width={dim} passed')


if __name__=='__main__': main()
