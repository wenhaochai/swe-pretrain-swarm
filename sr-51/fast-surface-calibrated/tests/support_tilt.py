"""Test a causal normalized tilt for tokens outside all prefix copy emissions."""
import hashlib
import sys
from pathlib import Path
pilot=Path(sys.argv.pop(1)); source=pilot.read_bytes()
assert hashlib.sha256(source).hexdigest()=='0955e527818383256bffd6e5abfbc2b86eb4f149e2fcb8bb38511f1a723c091c'
cut=b'calparts=[collect(t)'; assert source.count(cut)==1
import os
fit_len=int(os.environ['PTR_FIT_LENGTH']); assert fit_len in (256,2048)
prefix=source.split(cut)[0]
a=b'a=int(k)*256; pos=torch.from_numpy(choose(q[q//256==k],16)-a); x=torch.from_numpy(ids[a:min(a+256,len(ids)-1)])'
b=b'end=(int(k)+1)*256; a=max(0,end-fit_len); pos=torch.from_numpy(choose(q[q//256==k],16)-a); x=torch.from_numpy(ids[a:min(end,len(ids)-1)])'
assert prefix.count(a)==1
prefix=prefix.replace(a,b).replace(b'if seed==17: assert fp==',b'if fit_len==256 and seed==17: assert fp==')
exec(compile(prefix,str(pilot),'exec'))

@torch.inference_mode()
def collect_lengths(text, limits):
    ids=encode(text); cat=tag.tag_session_slice(ids,0,len(ids)); q=np.flatnonzero(np.isin(cat,[6,7]))-1
    parts=[[] for _ in limits]
    # Require at least 4K tokens available; do not pad short histories.
    for k in choose(np.unique(q[q>=4096]//256),6):
        pos=choose(q[q//256==k],16); end=min((int(k)+1)*256,len(ids)-1); obs=[]
        for limit in limits:
            start=max(0,(int(k)+1)*256-limit); x=torch.from_numpy(ids[start:end]); p=torch.from_numpy(pos-start); y=torch.from_numpy(ids[pos+1]); assert start%64==0
            (nll,base),rec=run(x,p,y,0.,0.,False)
            act=P.call_positions(x,tok.token_to_id('<tool_call>'),tok.token_to_id('</tool_call>'),tok.token_to_id('<|eot_id|>')).numpy()
            # Eval-only stratum: model never receives distance to the realized next token.
            emit=head.emissions[:,x]; j=torch.arange(len(x)); lag=p[:,None]-j[None,:]
            eligible=(emit[:,None,:]==y[None,:,None]).any(0) & (lag>=0)
            distance=lag.masked_fill(~eligible,len(x)+1).amin(1)
            group=torch.where(~eligible.any(1),2,(distance>=256).long()); assert not (x==tok.eos_id).any()
            hf,_=states(x); lm_probs=net.o(hf[p]).float().softmax(1)
            first=torch.full((V,),len(x),dtype=torch.long); first.scatter_reduce_(0,emit.flatten(),j.expand_as(emit).reshape(-1),reduce="amin")
            missing=first[None,:]>p[:,None]; assert torch.equal(missing.gather(1,y[:,None]).flatten(),group==2)
            mass=(lm_probs*missing).sum(1)
            # Check the identity against a real full-distribution pointer row.
            ix=len(p)//2; full,_=run(x,p[ix:ix+1],None,0.,0.,True)
            torch.testing.assert_close(full.exp()[0,missing[ix]].sum(),mass[ix]*rec['lm'][ix],atol=2e-6,rtol=2e-5)
            obs.append((np.stack([nll.numpy(),base.numpy(),rec['lm'].numpy(),rec['gap'].numpy()>=.10,tok.pb_lens[y.numpy()],group.numpy(),mass.numpy()],1).astype(float),np.isin(p.numpy(),act),len(x)))
        mask=np.logical_and.reduce([row[1] for row in obs]); assert np.allclose(obs[0][0][:,1],obs[-1][0][:,1],atol=2e-6)
        for dst,(a,_,n) in zip(parts,obs):
            dst.append((a[mask],n))
    return parts

caltexts=load(25,32,'cal'); cal=np.concatenate([a for text in caltexts for a,n in collect_lengths(text,[4096])[0]])
def best(a,base,global_fit):
    return min(grid,key=lambda z:(losses(a,z if global_fit else base,0. if global_fit else z).sum()+2*z*z,abs(z),z))
base=cal[:,:5]; g=best(base,0.,True); r=best(base[base[:,3]>0],g,False)
def shifted(a,z):
    b=a[:,:5]; odds=np.exp(g+r*b[:,3]); w=b[:,2]/(b[:,2]+odds*(1-b[:,2])); unsupported_p=w*a[:,6]
    # Multiply probabilities of ALL unavailable tokens by exp(z), then normalize.
    return losses(b,g,r)+np.log1p(np.expm1(z)*unsupported_p)-z*(a[:,5]==2)
z=min(grid,key=lambda t:(shifted(cal,t).sum()+2*t*t,abs(t),t))
print('LOCK',len(cal),int((cal[:,5]==2).sum()),g,r,z,flush=True)
exclude=set.union(*rr.values()); h=set.union(*textsets.values()); ids_seen=set.union(*seen.values()); rows=[]
with gzip.open(data,'rb') as f:
    for ordinal,line in enumerate(itertools.islice(f,305,400),306):
        rec=json.loads(line); text=rec['text']; digest=sha(text.encode())
        if rec['repo_key'] in exclude or rec['id'] in ids_seen or digest in h: continue
        ids_seen.add(rec['id']); h.add(digest); windows=collect_lengths(text,[4096])[0]; a=np.concatenate([z for z,n in windows]) if windows else np.empty((0,7)); parts=[]
        for group in range(3):
            b=a[a[:,5]==group]; parts.append([len(b),b[:,4].sum(),shifted(b,0.).sum(),shifted(b,z).sum()])
        rows.append(parts)
        if len(rows)==16: break
assert len(rows)==16
print('ROWS',json.dumps(rows)); print('DONE',seed,fit_len,ordinal,time.monotonic()-start)
