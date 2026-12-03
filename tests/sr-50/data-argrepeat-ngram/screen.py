"""Frozen one-shot runner. See PROTOCOL.md. No count tables are serialized."""
import hashlib, importlib.util, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
started=time.monotonic()
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('localcopy',here.parent/'data-localcopy-context/screen.py')
localcopy=importlib.util.module_from_spec(spec); spec.loader.exec_module(localcopy)
p,np=localcopy.p,localcopy.np
parent=localcopy.parent
SEEDS=(78232,78233)
V=32768
def partition(tr, tok, tag, n):
    es = tr.ES
    def key(line):
        prefix, sep, _ = line.partition(b', "text":')
        row = json.loads(prefix+b'}' if sep else line)
        return es.canon_repo_key(row.get('repo_key') or row.get('repo'))
    keys = [key(line) for line in es._open_gz_lines(str(p.train_dir/'sessions.jsonl.gz'))]
    assert len(keys) == n
    def from_indices(ids): return {keys[i] for i in ids}
    prior = json.loads((parent/'results.json').read_bytes())['split']
    panels = json.loads((p.old/'baseline.json').read_bytes())['panels']
    sets = dict(previous_held=from_indices(prior['held_indices']), previous_train=from_indices(prior['train_indices']),
                allocation_native=from_indices(panels[0]['indices']+panels[1]['indices']),
                fit_native=from_indices(np.random.default_rng(1337).choice(n,5600,replace=False)),
                discovery_native=set(keys[:48]), discovery_extra=set(), fit_extra=set(), allocation_extra=set())
    short_panel = json.loads((here.parent/"data-shortboost-proxy/results.json").read_bytes())["split"]
    for name in ("held_indices", "train_indices"):
        sets["shortboost_"+name] = from_indices(short_panel[name])
    info = es.auto_discover_subsets(str(p.train_dir)); stream = es.ExtraWindowStream(str(p.train_dir),tok,tag,rank=0,world=1,discovered_info=info)
    assert sorted(info['paths']) == prior['selected_extra_streams']
    anonymous = {}; scanned = []
    for sub in sorted((p.train_dir/'extra').iterdir()):
        path = next((sub/f for f in ('sessions.jsonl.gz','traces.jsonl.gz') if (sub/f).is_file()),None)
        if path is None: continue
        ks = [key(line) for line in es._sample_gz_lines(str(path),24)]; scanned.append(sub.name)
        anonymous[sub.name] = ks.count(''); sets['discovery_extra'].update(k for k in ks if k)
        if sub.name in info['paths']:
            assert str(path) == info['paths'][sub.name]; sets['fit_extra'].update(ks[:16])
            # Observe which underlying row the unmodified parent panel acceptor yields.
            original = es._open_gz_lines; latest = None
            def traced(path):
                nonlocal latest
                for raw in original(path):
                    latest = key(raw); yield raw
            with patch.object(es,'_open_gz_lines',traced):
                docs = stream._iter_subset_docs(sub.name)
                for i in range(12):
                    assert f'{sub.name}:{i}' in panels[2]['indices']; next(docs); sets['allocation_extra'].add(latest)
                docs.close()
    assert all('' not in ks and None not in ks for ks in sets.values())
    old=json.loads((here.parent/'data-argonset-context/results.json').read_bytes())['split']
    assert p.sha(json.dumps(sorted(set.union(*sets.values()))).encode())==old['exclusion_keyset_sha256']
    for name in ('held_indices','train_indices'): sets['onset_'+name]=from_indices(old[name])
    sets['halfwarm_exposure']=from_indices(np.random.default_rng(38150).choice(n,96,replace=False))
    local = json.loads((here.parent/'data-localcopy-context/results.json').read_bytes())['split']
    assert p.sha(json.dumps(sorted(set.union(*sets.values()))).encode()) == local['exclusion_keyset_sha256']
    for name in ('held_indices','train_indices'): sets['localcopy_'+name]=from_indices(local[name])
    forbidden = set.union(*sets.values()); seen = set(); chosen = []
    for i0 in np.random.default_rng(78231).permutation(n):
        i = int(i0); k = keys[i]
        if not k or k in seen or k in forbidden: continue
        seen.add(k); chosen.append(i)
        if len(chosen) == 160: break
    held, train = chosen[:32],chosen[32:]; hs,ts = from_indices(held),from_indices(train)
    assert not hs & ts and not (hs|ts) & forbidden
    kh = lambda ks:p.sha(json.dumps(sorted(ks)).encode())
    split = dict(native_rows=n,eligible_repos=len(set(keys)-forbidden-{''}),excluded_repos=len(forbidden),
                 exclusion_keyset_sha256=kh(forbidden),scanned_extra_subsets=scanned,anonymous_discovery_rows=anonymous,
                 exclusions={k:dict(keys=len(s),keyset_sha256=kh(s),held_overlap=len(hs&s),train_overlap=len(ts&s)) for k,s in sets.items()},
                 held_indices=held,train_indices=train,held_train_overlap=len(hs&ts),held_keyset_sha256=kh(hs),train_keyset_sha256=kh(ts))
    return held,train,split


def document(i,tok,tag,src,off,dec,tr):
    text,bos,eos=dec.decode_body(src,*off[i]); assert bos and eos
    ids=np.r_[np.int64(tok.bos_id),tok.encode_to_numpy(text)].astype('int64')
    cats=tag.tag_session_slice(ids,0,len(ids)); rawb=np.zeros(len(ids),np.int32)
    flag=np.full(len(ids),-1,np.int8); caps=np.zeros(2,np.int64)
    for ix in np.split(np.arange(len(ids)),np.flatnonzero(ids==tok.eos_id)+1):
        if not ix.size: continue
        if ids[ix[-1]]==tok.eos_id: ix=ix[:-1]
        if not ix.size: continue
        start=ix[0]; pieces=ids[ix]; lens=tok.pb_lens[pieces]; assert (lens>0).all()
        ends=np.cumsum(lens,dtype=np.int64); raw=b''.join(tok.pb[y] for y in pieces); seen=set()
        for m in tr.ARGS_B.finditer(raw):
            a,b=m.span(1); lo,hi=np.searchsorted(ends,[a,b],side='right'); s=slice(start+lo,start+hi)
            if lo==hi or not np.isin(cats[s],(6,7)).all(): continue
            value=m.group(1); novel=int(value not in seen); seen.add(value); caps[novel]+=1
            assert (flag[s]==-1).all(); flag[s]=novel
            w=np.minimum(ends[lo:hi],b)-np.maximum(ends[lo:hi]-lens[lo:hi],a)
            w[-1]+=b-ends[hi-1]; assert (w>0).all() and w.sum()==len(value); rawb[s]=w
    assert np.array_equal(flag>=0,np.isin(cats,(6,7))) and np.array_equal(flag>=0,rawb>0)
    return (ids,cats,flag,rawb),caps


def stream(docs,eos,seed):
    rng=np.random.default_rng(seed); chunks=[]; plan=[]
    for i,(ids,cats,flag,rawb) in enumerate(docs):
        n=(len(ids)+255)//256
        blocks=[(0,len(ids))] if seed is None else [(256*int(k),min(len(ids),256*int(k)+256)) for k in rng.choice(n,min(n,32),replace=False)]
        for lo,hi in blocks:
            plan.append((i,lo,hi)); pos=np.arange(lo+1,hi); pos=pos[(ids[pos]!=eos)&(ids[pos-1]!=eos)]
            if seed is None: pos=pos[np.isin(cats[pos],(6,7))]
            z=np.where((pos>=lo+2)&(ids[np.maximum(pos-2,0)]!=eos),ids[np.maximum(pos-2,0)],-1)
            chunks.append(np.column_stack((np.full(len(pos),i),z,ids[pos-1],ids[pos],cats[pos],flag[pos],rawb[pos])).astype('<i4'))
    rows=np.concatenate(chunks); rows.flags.writeable=False
    return rows,dict(blocks=len(plan),plan_sha256=p.sha(json.dumps(plan).encode()),stream_sha256=hashlib.sha256(rows).hexdigest(),rows=len(rows))


def measure(rows,lut):
    repo,z,x,y,c,f,b=rows.T; arg=f>=0; cells={}; counts=np.bincount(c,minlength=9); weights={}; moved=0.
    for r in range(9):
        a=c==r; frac=float((a&(f==1)).sum())/max(1,int(counts[r])); mass=0.
        for j in ([0,1] if r in (6,7) else [-1]):
            g=a&(f==j); n=int(g.sum()); w=float(lut[r])*(1+.5*(j-frac) if j>=0 else 1); mass+=w*n
            weights[r,j]=w
            cells[f'{r}:{j}']=dict(targets=n,bytes=int(b[g].sum()),repos=len(np.unique(repo[g])),base=n*float(lut[r]),treated=n*w)
            if j==1: moved+=n*(w-float(lut[r]))
        assert math.isclose(mass,counts[r]*lut[r],rel_tol=1e-10) and all(v>0 for v in weights.values())
    sup=dict(arg=int(arg.sum()),arg_repos=len(np.unique(repo[arg])),novel=int((f==1).sum()),repeat=int((f==0).sum()),
             novel_repos=len(np.unique(repo[f==1])),repeat_repos=len(np.unique(repo[f==0])))
    return dict(cells=cells,support=sup,mass_transferred=moved),weights


class Counts:
    def __init__(self):
        self.uni=[0.]*V; self.total=0.; self.bi=defaultdict(float); self.bs=defaultdict(float); self.tri=defaultdict(float); self.ts=defaultdict(float)
    def fit(self,rows,w):
        for _,z,x,y,r,f,_ in rows.tolist():
            v=w[r,f]; self.uni[y]+=v; self.total+=v; xy=x*V+y; self.bi[xy]+=v; self.bs[x]+=v
            if z>=0:
                zx=z*V+x; self.tri[zx*V+y]+=v; self.ts[zx]+=v
    def bits(self,z,x,y):
        a=(self.uni[y]+1/V)/(self.total+1)
        b=(self.bi.get(x*V+y,0.)+8*a)/(self.bs.get(x,0.)+8)
        if z>=0:
            zx=z*V+x; b=(self.tri.get(zx*V+y,0.)+8*b)/(self.ts.get(zx,0.)+8)
        return -math.log2(b)


def score(model,rows):
    cells=defaultdict(float); repos=defaultdict(float)
    for i,z,x,y,r,f,b in rows.tolist():
        bits=model.bits(z,x,y); cells[f'{r}:{f}']+=bits; repos[i]+=bits
    return dict(bits=sum(cells.values()),cell_bits=dict(cells),repo_bits=dict(repos))


def main(cache,out):
    res=dict(decision=None,seeds={}); save=lambda stage:checkpoint(out,res,stage)
    save('loading')
    tr=localcopy.control(); p.torch.set_num_threads(1); p.torch.set_num_interop_threads(1)
    lock=json.loads((here.parent/'data-localcopy-context/results.json').read_bytes()); lut=p.panel_control_lut().numpy().astype(float)
    assert lut.tolist()==lock['control_lut']; digest=p.sha(cache.read_bytes()); assert digest==lock['tokenizer_sha256']; res.update(tokenizer_sha256=digest,control_lut=lut.tolist())
    tok=tr.M.CopyTikTok.load(str(cache)); assert tok.vocab_size==V; tag=tr.ToolArgsTokenTagger(tok); assert tag.enabled
    src,off=tr.load_source_tokens(str(p.train_dir)); dec=tr.SourceDecoder('/data/tokenizer/tokenizer.json'); held,train,res['split']=partition(tr,tok,tag,len(off)); save('materializing')
    assert len(held)==32 and len(train)==128
    rows={}; weights={}; gates={}
    for name,indices,seeds in [('held',held,[None]),('train',train,SEEDS)]:
        docs=[]; caps=np.zeros(2,np.int64)
        for idx in indices:
            doc,c= document(idx,tok,tag,src,off,dec,tr); docs.append(doc); caps+=c
        res[name+'_session_capture_counts_repeat_novel']=caps.tolist()
        for seed in seeds:
            arr,info=stream(docs,tok.eos_id,seed); rows[seed]=arr; summary,weights[seed]=measure(arr,lut); info.update(summary); s=info['support']
            minimum=128 if seed else 64
            gates[str(seed)]=s['arg']>=(1024 if seed else 512) and min(s['repeat'],s['novel'])>=minimum and min(s['repeat_repos'],s['novel_repos'])>=4 and (info['mass_transferred']>0 if seed else s['arg_repos']>=8)
            if seed: res['seeds'][seed]=info
            else:
                res['held']=info; ibytes=np.bincount(arr[:,0],weights=arr[:,-1],minlength=32).astype(int); info['repo_bytes']=ibytes.tolist()
        del docs
    res['gates']=gates; save('gated');
    if not all(gates.values()): save('no support'); return
    for seed in SEEDS:
        pair=res['seeds'][seed]; arms=pair['arms']={}
        for arm in ('control','redistributed'):
            save(f'{seed} {arm}'); model=Counts(); w=weights[seed] if arm!='control' else {k:float(lut[k[0]]) for k in weights[seed]}
            assert hashlib.sha256(rows[seed]).hexdigest()==pair['stream_sha256']; model.fit(rows[seed],w); arms[arm]=score(model,rows[None]); del model
            assert hashlib.sha256(rows[None]).hexdigest()==res['held']['stream_sha256'] and hashlib.sha256(rows[seed]).hexdigest()==pair['stream_sha256']
            arms[arm]['bpb']=arms[arm]['bits']/float(ibytes.sum())
        a,b=arms.values(); pair['delta_bpb']=b['bpb']-a['bpb']; pair['equal_repo_mean_delta']=float(np.mean([(b['repo_bits'][i]-a['repo_bits'][i])/v for i,v in enumerate(ibytes) if v])); save(f'{seed} complete')
    ds=[pair['delta_bpb'] for pair in res['seeds'].values()]; res.update(mean_delta_bpb=sum(ds)/2,decision='favorable' if max(ds)<0 else 'unfavorable' if min(ds)>0 else 'mixed'); save('complete')


def checkpoint(out,res,stage):
    res.update(stage=stage,elapsed_seconds=round(time.monotonic()-started,3)); tmp=out.with_suffix('.tmp'); tmp.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n'); tmp.replace(out)

if __name__=='__main__': main(*map(Path,sys.argv[1:]))
