"""Oracle key and probability parity for rank/tile scans, including tile and EOS boundaries."""
from pathlib import Path
import runpy,itertools,numpy as np,torch
root=Path(__file__).resolve().parent
ref=runpy.run_path(str(root/'readout.py')); fast=runpy.run_path(str(root/'ranked.py'))
torch.manual_seed(777);torch.set_num_threads(1);rng=np.random.default_rng(401)

def flat(parts):
    ps=[(i<<16|t,z) for i,t,z in parts]
    if not ps:return np.array([],np.int64),np.array([],np.float32)
    k,z=(np.concatenate(x) for x in zip(*ps));ix=np.argsort(k);assert not np.any(np.diff(k[ix])==0);return k[ix],z[ix]

def odds(row,eos,cap,tile):
    a,b=flat((i[j],t,z) for i,j,t,z in ref['blocks'](row,eos,128,cap));x,y=flat(fast['tiles'](row,eos,cap,tile));assert np.array_equal(a,x) and np.allclose(b,y,atol=3e-6,rtol=0);return len(a)

if __name__=='__main__':
    count=0
    for n in range(9):
        for row in itertools.product((0,1,99),repeat=n):odds(row,99,.8,13); count+=1
    fixtures=[np.tile([65535,65532,9,3,65535,65532,8],4682)[:32768],rng.choice([0,39,88,65535,22,29],size=32768),np.full(32768,65535),np.r_[np.ones(99,int),np.arange(400)%17,np.ones(99,int)]]
    for row in fixtures:
        for cap in (.8,1.):odds(row,39,cap,8192)
    row=rng.integers(0,31,size=513); row[:150]=np.tile([1,2,3,4,5,6,7,8,9,10],15); ids=torch.tensor([row.tolist(),row[::-1].tolist()]);z=torch.randn(2,513,32);cut=299
    for cap in (.8,1.):
        y=fast['mix_'](z.clone(),ids,30,cap,71);r=ref['mix_'](z.clone(),ids,30,128,cap);torch.testing.assert_close(y,r,rtol=0,atol=2e-6)
        for a,b in ((fast['mix_'](z[:,:cut].clone(),ids[:,:cut],30,cap,71),y[:,:cut]),(fast['mix_'](z.flip(0),ids.flip(0),30,cap,71),y.flip(0))):torch.testing.assert_close(a,b,rtol=0,atol=2e-6)
        f=ids.clone();f[:,cut:]=17;torch.testing.assert_close(fast['mix_'](z.clone(),f,30,cap,71)[:,:cut],y[:,:cut],rtol=0,atol=2e-6)
    print(count,'exhaustive rows; four extended rows, including 32K high-ID, all-same and EOS; capped and uncapped odds and logits verified.')
