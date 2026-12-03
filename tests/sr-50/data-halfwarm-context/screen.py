"""timeout -k 2 900 python -IB /absolute/screen.py /absolute/cached_tok.json /absolute/result.json"""
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

started = time.monotonic()
here = Path(__file__).resolve().parent
ctx = here.parent/'data-shortboost-context'
spec = importlib.util.spec_from_file_location('context_screen',ctx/'screen.py')
k = importlib.util.module_from_spec(spec); spec.loader.exec_module(k)
p,np,torch = k.p,k.np,k.torch
T=128
ARMS=('control','halfwarm')
CELLS=('whole','early','late')
SEEDS=(63121,63122)


def prepare(tr,tok,tdocs,tag):
    # p.document already verified the source BOS/EOS flags, decoding and tag lengths.
    lengths=[len(d[0])+1 for d in tdocs]; end=np.cumsum(lengths)
    offs=np.stack((end-lengths,end),axis=1)
    ids=np.concatenate([np.append(d[0],tok.eos_id) for d in tdocs]).astype(np.uint16)
    # Native pretag call excludes terminal EOS from the input, includes its slot in c_hi.
    cats=np.concatenate([tag.tag_session_slice(d[0],0,L) for d,L in zip(tdocs,lengths,strict=True)])
    assert len(cats)==len(ids) and all(np.array_equal(cats[a:b-1],d[1]) for (a,b),d in zip(offs,tdocs,strict=True))
    _,hashes,_,_,_=tr.compute_prompt_hashes_and_shards(ids,offs,tag,1,381)
    return ids,cats,offs,hashes


def row(tr,ids,cats,offs,segs,bos,eos):
    tx=[]; models=[]; sf_hist={}
    for i,a,b,s in segs:
        l,r=offs[i]; assert i>=0 and l<=a<b<=r
        crop=r-l>T and (a!=l or b!=r)
        if not crop: assert s==0
        tx.append((i,a,b,s//2 if crop else s)); sf_hist[s]=sf_hist.get(s,0)+1
    for segments in (segs,tx):
        x,c,e=tr.assemble_and_tag_bin_fast(ids,cats,segments,T,bos,eos)
        y,ct,v=tr.build_dense_targets(x[None],c[None],e[None],eos)
        # Independent slot-based oracle; no roll/assembler operations from the source.
        X=np.full(T,bos); C=np.zeros(T,np.uint8); E=np.zeros(T,bool); pos=0
        for i,a,b,s in segments:
            L=b-a; X[pos:pos+L]=ids[a:b]; C[pos+s:pos+L]=cats[a+s:b]; E[pos+s:pos+L]=True; pos+=L
        if 0<pos<T and X[pos-1]!=eos: X[pos]=eos
        V=np.zeros(T,bool); V[:-1]=E[1:] & (X[:-1]!=eos) & (X[1:]!=eos)
        for left,right in ((X,x),(C,c),(E,e),(np.r_[X[1:],X[0]],y),(np.r_[C[1:],C[0]],ct),(V,v)):
            assert np.array_equal(left,right)
        models.append((x,y,ct,v,e,c))
    x,y,c,v,e,cs=models[0]; x2,y2,c2,v2,e2,cs2=models[1]
    assert np.array_equal(x,x2) and np.array_equal(y,y2) and np.all(~v|v2) and np.all(~e|e2)
    assert np.array_equal(c[v],c2[v]) and np.array_equal(cs[~(e2&~e)],cs2[~(e2&~e)])
    if segs==tx: assert all(np.array_equal(l,r) for l,r in zip(*models,strict=True))
    return (x,y,c,v,c2,v2),sf_hist


def fixtures(tr,tok):
    b,e=tok.bos_id,tok.eos_id
    ids=(np.arange(310)+30).astype(np.uint16); cats=(np.arange(310)%9).astype(np.uint8)
    offs=np.array([[0,160],[160,288],[288,302],[302,310]])
    ids[[159,287,301,309]]=e; ids[[0,160,288,302]]=b; ids[19]=e
    tests={'full':[(1,160,288,0)],'first_crop':[(0,0,128,0)],'short_pack_padding':[(2,288,302,0),(3,302,310,0)],'odd_crop_eos':[(0,2,130,31)]}
    stats={}
    for name,segs in tests.items():
        pack,_=row(tr,ids,cats,offs,segs,b,e); x,y,c,v,c2,v2=pack
        delta=int((v2&~v).sum()); assert delta==(14 if name=='odd_crop_eos' else 0)
        stats[name]=dict(old=int(v.sum()),added=delta)
    return stats


def stream(tr,tok,data,seed,lut):
    ids,cats,offs,hs=data; batches=[]; H=hashlib.sha256(); plan=[]; hist={}; counts=np.zeros((2,9),np.int64); masses=[0.,0.]
    for epoch in range(3):
        bins=tr.build_eval_aligned_bins(offs,T,one_win_per_sess=True,sess_hashes=hs,ctx_warmup=8192,epoch=epoch,win_jitter=False)
        order=tr.build_serpentine_workmatched_perm([0,len(bins)],tr.compute_bin_costs(bins,T),2,1,1,seed,epoch)
        assert sorted(order.tolist())==list(range(len(bins))) and sorted(i for segs in bins for i,*_ in segs)==list(range(128))
        for j in range(0,len(order),2):
            rows=[]
            for ix in order[j:j+2]:
                seg=bins[ix]; plan.append(seg); r,h=row(tr,ids,cats,offs,seg,tok.bos_id,tok.eos_id); rows.append(r)
                for s,n in h.items(): hist[s]=hist.get(s,0)+n
            x,y,c,v,c2,v2=map(torch.from_numpy,map(np.stack,zip(*rows,strict=True)))
            y,c,v,c2,v2=(a.flatten() for a in (y,c,v,c2,v2))
            for a in (x,y): H.update(a.numpy().tobytes())
            for i,(cat,valid) in enumerate(((c,v),(c2,v2))):
                counts[i]+=np.bincount(cat[valid].numpy(),minlength=9); masses[i]+=float(lut[cat[valid].long()].double().sum())
            batches.append((x,y,((c,v),(c2,v2))))
    assert len(batches)<=192; dif=counts[1]-counts[0]
    stats=dict(updates=len(batches),input_slots=len(batches)*256,plan_sha256=p.sha(json.dumps(plan).encode()),xy_sha256=H.hexdigest(),sf_histogram=hist,
        control_counts=counts[0].tolist(),candidate_counts=counts[1].tolist(),added_counts=dif.tolist(),added=int(dif.sum()),added_arg=int(dif[6:8].sum()),weight_mass=masses)
    return batches,stats


@torch.no_grad()
def evaluate(eb,ep,held,net=None):
    sums=np.zeros((len(held),3,3),np.float64)
    for coords,(x,y,c,v,b) in zip(ep,eb,strict=True):
        arg=v & ((c==6)|(c==7)); pos=torch.arange(T)+1
        nll=p.F.cross_entropy(net(x),y,reduction='none').double() if net is not None else torch.zeros(T,dtype=torch.double)
        assert not v[-1] and torch.equal(b[v]>0,arg[v]); i=coords[0][0]
        for g,m in enumerate((arg,arg & (pos<32),arg & (pos>=32))):
            sums[i,g]+=(int(m.sum()),int(b[m].sum()),float(nll[m].sum()))
    assert np.allclose(sums[:,0],sums[:,1:].sum(axis=1),rtol=1e-12,atol=1e-12)
    out={}
    for g,key in enumerate(CELLS):
        n,B,z=sums[:,g,:].sum(axis=0); out[key]=dict(targets=int(n),raw_bytes=int(B),bearing=int((sums[:,g,1]>0).sum()),nats=z if net is not None else None,bpb=z/(math.log(2)*B) if net is not None and B else None)
    return out,sums


def main(cache,out):
    assert __debug__; torch.set_num_threads(2); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    res=dict(status='incomplete',pairs={},torch_version=str(torch.__version__))
    def save(stage):
        res.update(stage=stage,elapsed_seconds=round(time.monotonic()-started,3)); tmp=out.with_suffix('.tmp'); tmp.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n'); tmp.replace(out)
    save('checking sources and preparing panel')
    base=(p.control/'train.py').read_bytes(); record=json.loads((p.root/'auto/381.json').read_bytes())['files_sha256']
    assert p.sha(base.replace(b'"--target_train_wall", type=float, default=840.0',b'"--target_train_wall", type=float, default=3490.0'))==record['train.py']
    for name in record:
        if name.endswith('.py') and name!='train.py': assert p.sha((p.control/name).read_bytes())==record[name]
    sys.path.insert(0,str(p.control)); import train as tr
    assert Path(tr.__file__).resolve()==p.control/'train.py' and Path(tr.M.__file__).resolve()==p.control/'model.py'
    prev=(k.proxy/'results.json').read_bytes(); assert p.sha(prev)=='3486a505b66a538c629177e07abe489f0f8751bac7b3ee257fc983386cee9311'; lock=json.loads(prev)
    cfgfile=(ctx/'results.json').read_bytes(); assert p.sha(cfgfile)=='23172157a216e5634ba9a9b4c9a8a53467282246f4131383052fc0fed77ff65f'; cfg=json.loads(cfgfile)['model_config']
    lut=p.panel_control_lut(); assert lut.tolist()==lock['control_lut'] and p.sha(cache.read_bytes())==lock['tokenizer_sha256']
    tok=tr.M.CopyTikTok.load(str(cache)); tag=tr.ToolArgsTokenTagger(tok); assert tag.enabled and tok.eos_id==cfg['eos_id'] and tok.vocab_size==cfg['vocab']
    res['fixture_checks']=fixtures(tr,tok)
    split=lock['split']; held=split['held_indices']; train=split['train_indices']; assert len(held)==32 and len(train)==128 and len(set(train+held))==160 and not split['held_train_overlap']
    assert all(not s['held_overlap'] and not s['train_overlap'] for s in split['exclusions'].values())
    src,off=tr.load_source_tokens(str(p.train_dir)); assert len(off)==split['native_rows']; dec=tr.SourceDecoder('/data/tokenizer/tokenizer.json')
    def docs(ix,ev): return [p.document(i,tok,tag,src,off,dec,tr,ev) for i in ix]
    hd=docs(held,True); ep=p.windows(hd,51864,False); assert p.sha(json.dumps(ep).encode())==lock['held_plan_sha256']; eb=list(p.batches(hd,ep,T,tr,tok.eos_id)); data=prepare(tr,tok,docs(train,False),tag)
    support,sums=evaluate(eb,ep,held)
    for i,old in enumerate(lock['seeds']['51862']['per_repo']): assert (held[i],*sums[i,0,:2])==(old['held_native_index'],old['targets'],old['raw_bytes'])
    res.update(held_support=support,held_windows=len(ep),held_plan_sha256=lock['held_plan_sha256'],tokenizer_sha256=lock['tokenizer_sha256'],model_sha256=record['model.py'],control_lut=lut.tolist(),held_keyset_sha256=split['held_keyset_sha256'],train_keyset_sha256=split['train_keyset_sha256'],model_config=cfg)
    ok=all(support[key]['targets']>=n and support[key]['bearing']>=r for key,n,r in [('whole',512,8),('early',64,4),('late',64,4)])
    streams={}
    for seed in SEEDS:
        streams[seed],pair=stream(tr,tok,data,seed,lut); res['pairs'][seed]=pair; pair['arms']={}; ok &= sum(pair['control_counts'][6:8])>=1024 and pair['added_arg']>=32
    if not ok: res['status']='support stop'; save('pre-fit stop'); return
    for seed in SEEDS:
        pair=res['pairs'][seed]; byrepo=[]
        for ai,arm in enumerate(ARMS):
            torch.manual_seed(seed); net=k.Predictor(tr.M,cfg,seed); optim=torch.optim.Adam(net.parameters(),lr=.003)
            init=p.sha(b''.join(t.detach().numpy().tobytes() for t in net.parameters())); assert init==pair.setdefault('init_sha256',init)
            a=pair['arms'][arm]=dict(init_probe=k.probe(net),updates=0); save(f'train {seed} {arm}'); H=hashlib.sha256()
            for x,y,options in streams[seed]:
                for t in (x,y): H.update(t.numpy().tobytes())
                c,v=options[ai]; w=lut[c.long()]*v; ce=p.F.cross_entropy(net(x),y,reduction='none'); loss=(ce*w).sum()/w.sum(); assert torch.isfinite(loss)
                optim.zero_grad(set_to_none=True); loss.backward(); optim.step(); a['updates']+=1
                if a['updates']%16==0: save(f'train {seed} {arm}')
            assert H.hexdigest()==pair['xy_sha256']; a['final_probe']=k.probe(net.eval()); a['scores'],s=evaluate(eb,ep,held,net); byrepo.append(s)
            assert np.array_equal(s[:,:,:2],sums[:,:,:2]); save(f'complete {seed} {arm}')
        pair['delta_bpb']={key:pair['arms']['halfwarm']['scores'][key]['bpb']-pair['arms']['control']['scores'][key]['bpb'] for key in CELLS}
        pair['per_repo']=[]; ds=[]
        for i,index in enumerate(held):
            n,B,z=byrepo[0][i,0]; z2=byrepo[1][i,0,2]; d=(z2-z)/(math.log(2)*B) if B else None
            if B: ds.append(d)
            pair['per_repo'].append(dict(index=index,targets=int(n),raw_bytes=int(B),control_nats=z,halfwarm_nats=z2,delta_bpb=d))
        pair['equal_repo_mean_delta']=float(np.mean(ds)); save(f'paired {seed}')
    vals=list(res['pairs'].values()); ds=[v['delta_bpb']['whole'] for v in vals]; res.update(status='complete',decision='favorable' if max(ds)<0 else 'unfavorable' if min(ds)>0 else 'mixed',mean_delta_bpb={key:float(np.mean([v['delta_bpb'][key] for v in vals])) for key in CELLS},mean_equal_repo_delta=float(np.mean([v['equal_repo_mean_delta'] for v in vals]))); save('finished')


if __name__=='__main__': main(*map(Path,sys.argv[1:]))
