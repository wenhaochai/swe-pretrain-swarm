"""Independent left-prefix oracle, dense probability check, EOS and call isolation."""
from pathlib import Path
import torch, numpy as np
root=Path(__file__).resolve().parent
for fn in ('lookup.py','vector.py'): exec(compile((root/fn).read_bytes(),str(root/fn),'exec'))
def brute(row,eos):
    picked=[];orders=[];start=0
    for i,t in enumerate(row):
        val=-1;order=0
        if t==eos:start=i+1
        else:
            for k in (8,4,2):
                if i-k+1<start:continue
                inds=[j for j in range(start+k-1,i) if row[j-k+1:j+1]==row[i-k+1:i+1]]
                if inds:val=row[inds[-1]+1];order=k;break
        picked.append(val);orders.append(order)
    return picked,orders
rng=np.random.default_rng(1646);torch.manual_seed(1646);torch.set_num_threads(1);eos=10
for n in (0,1,7,32,65):
    for rep in range(20):
        seq=rng.integers(0,5,n).tolist(); seq[::17]=[eos]*len(seq[::17]); a=brute(seq,eos);assert lookup(seq,eos)==a;assert tuple(x.tolist() for x in candidates(seq,eos))==a
seq=([1,2,3,4]*20)+[eos]+([1,2,3,5]*20); rows=torch.tensor([seq,list(reversed(seq))]); z=torch.randn(2,len(seq),13)*3; result=mix_(z.clone(),rows,eos,7); expected=z.double().softmax(-1)
for b,row in enumerate(rows.tolist()):
    picks,orders=brute(row,eos); assert 8 in orders
    for i,c in enumerate(picks):
        if c>=0:expected[b,i]*=.8;expected[b,i,c]+=.2
assert torch.allclose(result.double().softmax(-1),expected,atol=6e-7,rtol=2e-6)
for cut in (1,8,50,80,100):
    ids=rows.clone();ids[:,cut:]=9;zz=z.clone();zz[:,cut:]=0;assert torch.equal(mix_(zz,ids,eos,7)[:,:cut],result[:,:cut])
ids=rows.clone();ids[:,:80]=9;zz=z.clone();zz[:,:80]=0;assert torch.equal(mix_(zz,ids,eos,7)[:,81:],result[:,81:]); assert torch.equal(mix_(z.clone(),rows,eos,7),result); assert torch.equal(mix_(z[1:].clone(),rows[1:],eos,7),result[1:]);print('100 oracle cases, dense mixture, prefix, EOS, row isolation and call replay passed.')
