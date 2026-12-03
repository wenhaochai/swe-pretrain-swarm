"""Full distribution and call isolation, including readout gradients of evidence by time (no autograd)."""
from pathlib import Path
import numpy as np,torch
root=Path(__file__).resolve().parent;exec((root/'mix.py').read_text());exec(Path('/workspace/hydra-copyrank46/rank.py').read_text());exec(Path('/workspace/hydra-causalcopy46/lookup.py').read_text());torch.set_num_threads(1);torch.manual_seed(46)
G=np.array([0.,.05,.2,.5,.8]);eos=10
row=([1,2,3]*12+[1,2,5]*10+[eos,eos]+[3,2,4]*15+[1,2,3,4]*17);ids=torch.tensor([row,row[::-1]]);z=torch.randn(2,len(row),12)*4;z[0,0,-1]=300;z[1,19,0]=-300

def dense(x,y):
    out=x.double().softmax(-1)
    for b,line in enumerate(y.tolist()):
        c,_=lookup(line,eos);post=np.ones(5)/5
        for i,token in enumerate(line):
            if token==eos:post[:]=.2
            if c[i]<0:continue
            p=out[b,i].clone();w=np.dot(post,G);out[b,i]*=1-w;out[b,i,c[i]]+=w
            if i+1<len(line):
                probs=(1-G)*float(p[line[i+1]])+G*(c[i]==line[i+1]);post*=probs;post/=post.sum()
    return out

def run(z,ids,chunk=17):return mix_global_(z.clone(),ids,eos,ranked,chunk)
y=run(z,ids);p=dense(z,ids);err=(y.double().softmax(-1)-p).abs().max().item();assert err<1.5e-6
for i in (1,8,19,50,66,67,68,100,158):
    cut=ids.clone();other=z.clone();cut[:,i:]=6;other[:,i:]=700; a=run(other,cut);torch.testing.assert_close(a[:,:i],y[:,:i],atol=1e-6,rtol=1e-6); torch.testing.assert_close(run(z[:,:i],ids[:,:i]),y[:,:i],atol=1e-6,rtol=1e-6)
    if i<ids.shape[1]:assert not torch.equal(a[:,i:],y[:,i:])
assert torch.equal(run(z[1:],ids[1:]),y[1:]);assert torch.equal(run(z,ids,63),y);assert torch.equal(run(z,ids),y)
x=ids.clone();x[0,:66]=6;zz=z.clone();zz[0,:66]=200;assert torch.equal(run(zz,x)[0,68:],y[0,68:]);assert run(z[:,:0],ids[:,:0]).shape[1]==0
print(f'Global lagged prefix mixer vs independent dense sequential probabilities: max error {err:.8g}. Prefix replacement/truncation, EOS, row, chunk, call replay and empty input passed.')
