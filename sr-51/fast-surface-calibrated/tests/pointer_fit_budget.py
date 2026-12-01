"""Does a gate fit on 4K train windows transfer to longer held-train contexts?"""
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
# Production extracts frozen trunk states once. Include that cost within a fixed
# 12 s single-core wall budget, excluding shared tokenizer/trunk and fit sampling.
start_loop=prefix.index(b'for epoch in range(2):'); end_loop=prefix.index(b'phase("pointer_train")',start_loop)
training=b"""begin=time.perf_counter(); cap=12.; cache=[]
with torch.no_grad():
    for x,p,y in windows:
        hf,hm=states(x); cache.append((x,p,y,hf,hm,net.o(hf[p])))
extracted=time.perf_counter()-begin; steps=targets=0
while time.perf_counter()-begin<cap:
    for i in torch.randperm(len(cache),generator=gen):
        if time.perf_counter()-begin>=cap: break
        x,p,y,hf,hm,lm=cache[i]; st=head.prepare(x,hf,hm,eos_id=tok.eos_id)
        nll,_=head(x,p,lm,st,y); opt.zero_grad(); nll.mean().backward(); torch.nn.utils.clip_grad_norm_(head.parameters(),1.); opt.step(); steps+=1; targets+=len(y)
print('FIT_WALL',time.perf_counter()-begin,'extract',extracted,'steps/targets',steps,targets,flush=True); assert steps>0
"""
prefix=prefix[:start_loop]+training+prefix[end_loop:]; prefix=prefix.replace(b'if fit_len==256 and seed==17: assert fp==',b'if False: assert fp==')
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
            obs.append((np.stack([nll.numpy(),base.numpy(),rec['lm'].numpy(),rec['gap'].numpy()>=.10,tok.pb_lens[y.numpy()]],1).astype(float),np.isin(p.numpy(),act),len(x)))
        mask=np.logical_and.reduce([row[1] for row in obs]); assert np.allclose(obs[0][0][:,1],obs[-1][0][:,1],atol=2e-6)
        for dst,(a,_,n) in zip(parts,obs):
            dst.append((a[mask],n))
    return parts

caltexts=load(25,32,'cal'); cal=np.concatenate([a for text in caltexts for a,n in collect_lengths(text,[4096])[0]])
def best(a,base,global_fit):
    return min(grid,key=lambda z:(losses(a,z if global_fit else base,0. if global_fit else z).sum()+2*z*z,abs(z),z))
g=best(cal,0.,True); r=best(cal[cal[:,3]>0],g,False)
print('LOCK',len(cal),cal[:,3:].sum(0).tolist(),g,r,flush=True)
exclude=set.union(*rr.values()); h=set.union(*textsets.values()); ids_seen=set.union(*seen.values()); rows=[]
with gzip.open(data,'rb') as f:
    for ordinal,line in enumerate(itertools.islice(f,268,350),269):
        rec=json.loads(line); text=rec['text']; digest=sha(text.encode())
        if rec['repo_key'] in exclude or rec['id'] in ids_seen or digest in h: continue
        ids_seen.add(rec['id']); h.add(digest); parts=collect_lengths(text,[4096]); session=[]
        for arm in parts:
            a=np.concatenate([z for z,n in arm]) if arm else np.empty((0,5)); byte=a[:,4].sum(); session.append([len(a),byte,sum(len(z)*n for z,n in arm),sum(len(z) for z,n in arm if n==32768),*[losses(a,gg,rrr).sum() for gg,rrr in [(0.,0.),(g,0.),(g,r)]]]);
        rows.append(session)
        if len(rows)==16: break
assert len(rows)==16
print('ROWS',json.dumps(rows),flush=True)
for label,v in zip([4096],np.array(rows).sum(0)):
    print('RESULT',label,'targets bytes mean_length full32k',int(v[0]),int(v[1]),round(v[2]/v[0],1),int(v[3]),'raw global global+residual BPB',v[4:]/v[1]/math.log(2),flush=True)
print('DONE last_eval_ordinal',ordinal,'seconds',time.monotonic()-start)
