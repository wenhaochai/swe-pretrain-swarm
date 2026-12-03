"""How many exact contexts vs hash rows did the 32 optimizer batches exercise?"""
import ast,hashlib,json,sys
from pathlib import Path
root=Path(__file__).resolve().parent; p=root/'run.py'; h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();out=Path(sys.argv[1]);assert not out.exists()
# Execute only the identical local train-panel builder, never the training loop.
s=p.read_text();prefix=s[:s.index('class SelectLag')];g={'__file__':str(p)};exec(compile(prefix,str(p),'exec'),g)
np=g['np'];x=g['train'][0].numpy();v=g['ev'][0].numpy();mask=g['ev'][2].numpy();stage=g['s'];m=stage.EosHydraNgramMemory(258,32,rows=4096,ngram_dim=80);sizes=m.sizes
assert x.shape==(384,96) and v.shape==(128,96) and mask.sum()==9059
# No byte in a sampled fragment is the reserved EOS. Previous IDs must not cross window starts.
def contexts(x,keep):
    assert (x!=257).all();z=[]
    for k in (1,2):
        y=np.full_like(x,258)
        if k in keep:y[:,k:]=x[:,:-k]
        z.append(y)
    return x,*z
report=dict(script_sha=h(Path(__file__)),run_sha=h(p),sizes=sizes,units='one count per held-out arg prediction per head; repeated optimizer lookups retained',runs={})
for seed in (46111,46112):
    tr=x[np.random.default_rng(seed).integers(0,len(x),size=(32,2)).ravel()]; assert tr.shape==(64,96)
    cell=report['runs'][str(seed)]={}
    for mode,keep in [('unigram',()),('near',(1,)),('far',(2,)),('full',(1,2))]:
        result=cell[mode]=[]
        train=contexts(tr,keep);test=contexts(v,keep)
        for i,(size,mult) in enumerate(zip(sizes,stage.HYDRA_MULTIPLIERS)):
            def indices(a,b,c):
                key=a+259*b+(259**2*c if i>=2 else 0); row=(a*mult[0]+(1+b)*mult[1]+((1+c)*mult[2] if i>=2 else 0))%size
                return key,row
            tk,ti=indices(*train);vk,vi=[u[mask] for u in indices(*test)];ks=np.unique(tk);rs=np.unique(ti);hit=np.isin(vk,ks);rh=np.isin(vi,rs);assert np.all(~hit|rh)
            result.append(dict(train_distinct_keys=len(ks),train_visited_rows=len(rs),held_exact=int(hit.sum()),held_row_only=int((rh&~hit).sum()),held_empty=int((~rh).sum())))
        print(seed,mode,result,flush=True)
assert not stage._DEV_EVENTS
out.write_text(json.dumps(report,indent=2)+'\n')
