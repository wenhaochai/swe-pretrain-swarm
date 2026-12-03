"""Dense probability and isolation checks for the sparse two-witness update."""
from pathlib import Path
import itertools
import runpy
import numpy as np
import torch

root=Path(__file__).resolve().parent
witness=runpy.run_path(str(root/'run.py'))['witnesses']; mod=runpy.run_path(str(root/'readout.py')); candidates,mix=mod['candidates'],mod['mix_']
torch.set_num_threads(1); torch.manual_seed(4616)

def check(row,eos):
    a,c=candidates(row,eos); w=list(witness(row,eos)); assert a.tolist()==[u for u,v,k in w] and c.tolist()==[v for u,v,k in w]

for n in range(9):
    for row in itertools.product((0,1,7),repeat=n):check(row,7)
rng=np.random.default_rng(5314); row=rng.choice([2,9,65535,65534],size=32768); check(row,65534)
seq=[]
for k in (2,4,8):
    for j,token in enumerate([11,11,12,13,14]):seq += [31+j]+list(range(40,40+k))+[token]
    seq += [99,99]
seq=seq*4
ids=torch.tensor([seq,seq[::-1]]); z0=torch.randn((*ids.shape,100))*3; eos=99
expected=z0.double().softmax(-1); support=torch.zeros_like(z0,dtype=torch.bool); conflict=0
for b,row in enumerate(ids.tolist()):
    for i,(a,c,k) in enumerate(witness(row,eos)):
        if a<0: continue
        p=expected[b,i]; support[b,i,a]=True
        if c>=0 and c!=a:
            p.mul_(.8); p[a]+=.1; p[c]+=.1; support[b,i,c]=True; conflict+=1
        else:
            p.mul_(.2); p[a]+=.8
assert conflict>0
r=mix(z0.clone(),ids,eos,chunk=7); assert torch.equal(r[~support],z0[~support]); probs=r.double().softmax(-1)
err=float((expected-probs).abs().max()); torch.testing.assert_close(probs,expected,atol=6e-7,rtol=2e-6)
cut=80; changed=ids.clone(); changed[:,cut:]=0
assert torch.equal(mix(z0.clone(),changed,eos)[:,:cut],r[:,:cut]); assert torch.equal(mix(z0[:,:cut].clone(),ids[:,:cut],eos),r[:,:cut]); assert torch.equal(mix(z0.flip(0),ids.flip(0),eos),r.flip(0)); assert torch.equal(mix(z0.clone(),ids,eos),r)
for b,row in enumerate(ids.tolist()):
    s=0
    for i,x in enumerate(row):
        if x==eos or i+1==len(row):
            j=i+1; assert torch.equal(mix(z0[b:b+1,s:j].clone(),ids[b:b+1,s:j],eos),r[b:b+1,s:j]); s=j
for B,T in ((0,0),(0,8),(2,0)):
    z=torch.empty(B,T,100); assert torch.equal(mix(z.clone(),torch.empty(B,T,dtype=torch.long),eos),z)
print(f'Sparse vs dense max probability error {err:.3g}; {conflict} conflict positions in paired synthetic rows. Exhaustive candidate parity and 32K high-ID row passed. Future, truncation, EOS, batch, call, empty-axis and chunk parity passed.')
