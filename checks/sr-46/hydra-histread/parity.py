"""Compare sparse bonuses to a dense, backward-scan mixture in probability space."""
from pathlib import Path
import itertools,runpy,numpy as np,torch
r=runpy.run_path(str(Path(__file__).with_name('readout.py')));mix=r['mix_']; blocks=r['blocks'];torch.set_num_threads(1);torch.manual_seed(6091)

def expected(z,row,eos,cap):
    p=z.double().softmax(-1); out=p.clone(); unchanged=torch.ones(z.shape,dtype=torch.bool); start=0; capped=0
    for i,x in enumerate(row):
        if x==eos: start=i+1; continue
        q=p[i]; a=1.
        for k in (1,2,4,8):
            if i+1-start<k: continue
            prev=[row[j+1] for j in range(start+k-1,i) if row[j-k+1:j+1]==row[i-k+1:i+1]]
            if prev:
                cnt=torch.bincount(torch.tensor(prev),minlength=z.shape[-1]);q=(q*4+cnt)/(4+len(prev)); a*=4/(4+len(prev));unchanged[i,prev]=False
        if 1-a>cap:
            capped+=1; w=cap/(1-a); q=(1-w)*p[i]+w*q
        out[i]=q
    return out,unchanged,capped

eos=19; cases=0;maxerr=0.;caps=0
for row in [list(row) for n in range(6) for row in itertools.product([1,2,eos],repeat=n)]+[[1,2,3,4,5,6,7,8,i%3+9]*8 for i in range(3)]+[[1,2,6,1,2,7]*15+[19]*2+[3,3,3]*6,[0]*130,list(np.random.default_rng(508).integers(0,20,220))]:
    ids=torch.tensor([row],dtype=torch.long);z=torch.randn(1,len(row),20)*2.3
    for cap in (.8,1.):
        want,untouched,clipped=expected(z[0],row,eos,cap); y=mix(z.clone(),ids,eos,7,cap)
        actual=y[0].double().softmax(-1);torch.testing.assert_close(actual,want,atol=6e-7,rtol=3e-6)
        assert torch.equal(z[0][untouched],y[0][untouched]);cases+=1;caps+=clipped
        if len(row):maxerr=max(maxerr,(actual-want).abs().max().item())
assert caps>0
row=[3,2,6,3,2,5]*25+[19,19]+[3,2,4]*11;ids=torch.tensor([row,row[::-1]]);z=torch.randn(2,len(row),20);y=mix(z.clone(),ids,eos);cut=71
changed=ids.clone(); changed[:,cut:]=11
for actual,want in [(mix(z.clone(),changed,eos)[:,:cut],y[:,:cut]),(mix(z[:,:cut].clone(),ids[:,:cut],eos),y[:,:cut]),(mix(z.flip(0),ids.flip(0),eos),y.flip(0)),(mix(z.clone(),ids,eos,31),y)]:torch.testing.assert_close(actual,want,atol=2e-6,rtol=0)
for b,seq in enumerate(ids.tolist()):
    starts=[0]+[j+1 for j,v in enumerate(seq) if v==eos];
    for s,e in zip(starts,starts[1:]+[len(seq)]):torch.testing.assert_close(mix(z[b:b+1,s:e].clone(),ids[b:b+1,s:e],eos),y[b:b+1,s:e],atol=2e-6,rtol=0)
assert torch.equal(mix(z.clone(),ids,eos),y)
for b,t in [(0,5),(2,0),(0,0)]:
    zz=torch.empty(b,t,20);assert torch.equal(mix(zz.clone(),torch.empty(b,t,dtype=torch.long),eos),zz)
# Full-size position and id bounds; only compare odds to a dense reference for the tiny observed support.
row=np.resize([65535,21,44,65535,21,99,65534],32768); num=0
for i,j,v,logs in blocks(row,65534):
    assert np.isfinite(logs).all() and np.all(np.bincount(j,weights=np.exp(logs),minlength=len(i))<=4.00001);num+=len(i)
print('Sparse vs dense:',cases,'cases,',caps,'cap activations, max probability error',f'{maxerr:.3g}','; 32K high-ID rows active',num)
print('Unmodified logits outside support, prefix/future, EOS, row, call, chunk and empty-axis checks passed.')
