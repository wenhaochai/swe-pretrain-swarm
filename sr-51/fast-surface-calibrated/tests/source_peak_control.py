"""Does a gate fit on 4K train windows transfer to longer held-train contexts?"""
import hashlib
import sys
from pathlib import Path
pilot=Path(sys.argv.pop(1)); source=pilot.read_bytes()
assert hashlib.sha256(source).hexdigest()=='0955e527818383256bffd6e5abfbc2b86eb4f149e2fcb8bb38511f1a723c091c'
cut=b'calparts=[collect(t)'; assert source.count(cut)==1
prefix=source.split(cut)[0]; needle=b'rec.update(gap=gap,lm='; assert prefix.count(needle)==1
exec(compile(prefix.replace(needle,b'rec.update(gap=gap,peak=w.amax(1),lm='),str(pilot),'exec'))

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
            obs.append((np.stack([nll.numpy(),base.numpy(),rec['lm'].numpy(),rec['gap'].numpy()>=.10,tok.pb_lens[y.numpy()],rec['peak'].numpy()],1).astype(float),np.isin(p.numpy(),act),len(x)))
        mask=np.logical_and.reduce([row[1] for row in obs]); assert np.allclose(obs[0][0][:,1],obs[-1][0][:,1],atol=2e-6)
        for dst,(a,_,n) in zip(parts,obs):
            dst.append((a[mask],n))
    return parts

caltexts=load(25,32,'cal'); cal=np.concatenate([a for text in caltexts for a,n in collect_lengths(text,[4096])[0]])
def best(a,base,global_fit):
    return min(grid,key=lambda z:(losses(a,z if global_fit else base,0. if global_fit else z).sum()+2*z*z,abs(z),z))
# Competitor gets both directions; select its direction and slope only on fit.
def branch(a, mask):
    b=a[:,:5].copy(); b[:,3]=mask; return b
base=cal[:,:5]; high=base[:,3]>0; g=best(base,0.,True); r=best(base[high],g,False)
competitors=[]
for direction in (-1,1):
    cutoff=np.quantile(cal[:,5]*direction,1-high.mean()); mask=cal[:,5]*direction>=cutoff
    b=branch(cal,mask); z=best(b[mask],g,False); competitors.append((losses(b,g,z).sum()+2*z*z,direction,cutoff,z))
_,direction,cutoff,z=min(competitors)
print('LOCK agreement and peak',len(cal),int(high.sum()),g,r,direction,cutoff,z,flush=True)
exclude=set.union(*rr.values()); h=set.union(*textsets.values()); ids_seen=set.union(*seen.values()); rows=[]
with gzip.open(data,'rb') as f:
    for ordinal,line in enumerate(itertools.islice(f,232,320),233):
        rec=json.loads(line); text=rec['text']; digest=sha(text.encode())
        if rec['repo_key'] in exclude or rec['id'] in ids_seen or digest in h: continue
        ids_seen.add(rec['id']); h.add(digest); session=[]
        for arm in collect_lengths(text,[4096,32768]):
            a=np.concatenate([v for v,n in arm]) if arm else np.empty((0,6)); b=branch(a,a[:,5]*direction>=cutoff)
            session.append([len(a),a[:,4].sum(),a[:,3].sum(),b[:,3].sum(),losses(a[:,:5],g,0).sum(),losses(a[:,:5],g,r).sum(),losses(b,g,z).sum()])
        rows.append(session)
        if len(rows)==16: break
assert len(rows)==16
print('ROWS',json.dumps(rows)); print('DONE',seed,ordinal,time.monotonic()-start,flush=True)
