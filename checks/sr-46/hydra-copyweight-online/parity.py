"""Independent prefix/dense-distribution oracle; compare actual runner scoring too."""
import ast, math, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
assert sys.flags.isolated and not sys.flags.optimize
root=Path(__file__).resolve().parent
for src in (root/'online.py',Path('/workspace/hydra-causalcopy46/lookup.py')):
    exec(compile(src.read_bytes(),str(src),'exec'))
# Load compare alone so tests exercise production masking/scoring, not training.
mod=ast.parse((root/'run.py').read_text()); mod.body=[n for n in mod.body if isinstance(n,ast.FunctionDef) and n.name=='compare']; assert len(mod.body)==1
exec(compile(mod,str(root/'run.py'),'exec'))
eos=10; V=11; grid=[0,.05,.2,.5,.8]; rng=np.random.default_rng(824006)
torch.set_num_threads(1); r={'arms':['raw','fixed','global','per_order']}; m=None

def brute(prefix):
    s=prefix[prefix.index(eos)+1:] if eos in prefix else prefix
    while eos in s:s=s[s.index(eos)+1:]
    for k in (8,4,2):
        for j in range(len(s)-k-1,-1,-1):
            if s[j:j+k]==s[-k:]:return s[j+k],k
    return -1,0

def oracle(seq,base):
    # Direct product of the observed categorical probabilities under each expert.
    # Rebuild from scratch at each prefix; no production lookup or log-ratio update.
    choices=[brute(seq[:i+1]) for i in range(len(seq)-1)]
    losses={k:[] for k in r['arms']}; weights=[]; start=0
    for i,(c,k) in enumerate(choices):
        if seq[i]==eos:start=i
        pred={'raw':base[i]}; ww=[]
        for key in ['fixed','global','per_order']:
            if c<0:w=0.; q=base[i]
            else:
                v=np.ones(len(grid))
                for j in range(start,i) if key!='fixed' else ():
                    prev,pk=choices[j]; y=seq[j+1]
                    if pk and (pk==k or key=='global'):
                        v*=np.array([(1-h)*base[j,y]+h*(y==prev) for h in grid]);v/=v.sum()
                w=.2 if key=='fixed' else float(np.dot(v,grid)/sum(v));q=(1-w)*base[i];q[c]+=w
            assert abs(sum(q)-1.)<2e-14
            pred[key]=q
            if key!='fixed':ww.append(w)
        weights.append(ww)
        for key,q in pred.items():losses[key].append(-math.log2(q[seq[i+1]]))
    return choices,np.array(weights).T,losses

def online(row,nll):
    c,k=lookup(row,eos);return means(row,eos,c,k,nll)
def logits(m,xi):return torch.from_numpy(z)[None]
seen=set(); lengths=(3,8,29,45,60)
for rep in range(101):
    seq=([1,2,3,4]*8+[1,2,9,2,8,eos]+[1,2,5,4]*8) if rep==0 else rng.integers(0,3,lengths[rep%5]).tolist()
    if rep and rep%2==0:seq[::17]=[eos]*len(seq[::17])
    n=len(seq)-1; z=rng.normal(size=(n,V)); z-=z.max(1,keepdims=True); base=np.exp(z);base/=base.sum(1,keepdims=True); nll=-np.log(base[np.arange(n),seq[1:]])
    ch,ww,losses=oracle(seq,base);seen.update(k for c,k in ch);assert list(zip(*lookup(seq[:-1],eos)))==ch
    obs=online(seq[:-1],nll);np.testing.assert_allclose(obs,ww,atol=2e-14,rtol=0)
    mask=(rng.random(n+1)<.4)&(np.array(seq)!=eos); am=mask[1:];om=(~am)&(np.array(seq[1:])!=eos)
    got=compare([(np.array(seq),mask,None)])
    for key,vals in losses.items():
        for name,sel in [('arg_bits',am),('other_bits',om)]:np.testing.assert_allclose(got[key][name],[sum(np.array(vals)[sel])],rtol=2e-14,atol=1e-13)
    if rep==0:
        assert np.max(np.abs(obs[0]-obs[1]))>.05
        for cut in range(n):
            # Keep predictor token at cut, replace its target and its target loss.
            noisy=seq[:cut+1]+[7]*(n-1-cut); pert=nll.copy();pert[cut:]=300
            np.testing.assert_array_equal(online(noisy,pert)[:,:cut+1],obs[:,:cut+1]);np.testing.assert_array_equal(online(seq[:cut+1],nll[:cut]),obs[:,:cut+1])
        j=seq.index(eos); pert=nll.copy();pert[:j]=700
        np.testing.assert_array_equal(online([6]*j+seq[j:-1],pert)[:,j:],obs[:,j:]);np.testing.assert_array_equal(online(seq[j:-1],nll[j:]),obs[:,j:]); saved=obs.copy(); first=seq[:-1];first_loss=nll.copy()
assert seen=={0,2,4,8};np.testing.assert_array_equal(online(first,first_loss),saved)
print('PASS: 101 independent prefix/likelihood-product oracle rows, both scored buckets, all orders, future token/loss perturbation, truncation, EOS reset and row/call isolation.')
