"""Replay from neutral cwd: timeout -k 2 600 python -IB /absolute/screen.py /absolute/tok.json"""
import sys, json, math, time
from pathlib import Path
from itertools import groupby
from unittest.mock import patch
here = Path(__file__).resolve().parent
parent = here.parent/'data-argweight-proxy'
import importlib.util
spec = importlib.util.spec_from_file_location('parent_screen', parent/'screen.py')
p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
np, torch, F = p.np, p.torch, p.F
ln2 = math.log(2)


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
    forbidden = set.union(*sets.values()); seen = set(); chosen = []
    for i0 in np.random.default_rng(51861).permutation(n):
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


def boost(w,y,c,v,short,audit):
    s=short[y]; out=w.clone(); arg=v&((c==6)|(c==7)); other=~arg
    for role in (6,7):
        m=v&(c==role); f=(m&s).sum(dtype=torch.float32)/m.sum(dtype=torch.float32).clamp_min(1)
        out[m]=w[m]*(1+.25*(s[m].float()-f))
        assert (out[m&s]>=w[m&s]).all() and (out[m&~s]<=w[m&~s]).all()
        audit['short_mass_gain'][str(role)]+=float((out[m&s]-w[m&s]).double().sum())
    for mask in (v,v&(c==6),v&(c==7)):
        base=float(w[mask].double().sum()); rel=abs(float(out[mask].double().sum())-base)/max(1.,base)
        audit['max_relative_mass_error']=max(rel,audit['max_relative_mass_error']); assert rel<=2e-6
    assert torch.equal(out[other].view(torch.int32),w[other].view(torch.int32)) and (out>=0).all()
    audit['checked_batches']+=1; audit['min_coefficient']=min(audit['min_coefficient'],float(out.min()))
    return out


def evaluate(net,eb,ep,short):
    # Evaluate each window exactly once using the identical unweighted parent scorer.
    rows={}; sums={}
    for i,g in groupby(range(len(ep)),lambda j:ep[j][0][0]):
        js=list(g); stats=p.evaluate(net,[eb[j] for j in js],[ep[j] for j in js],None,short)
        rows[i]=stats['arg'];
        for k,z in stats.items():
            if not isinstance(z,dict): continue
            r=sums.setdefault(k,dict(targets=0,arg_raw_bytes=0,nll_nats=0.))
            for field in r: r[field]+=z[field]
    for r in sums.values(): r['nats_per_target']=r['nll_nats']/r['targets'] if r['targets'] else None
    a=sums['arg']; sums['arg_bpb']=a['nll_nats']/(ln2*a['arg_raw_bytes']) if a['arg_raw_bytes'] else None
    return sums,rows


def breakdown(held,ctl,tx):
    rows=[]
    for i,idx in enumerate(held):
        a,b=ctl[i],tx[i]; n,B=a['targets'],a['arg_raw_bytes']; assert (n,B)==(b['targets'],b['arg_raw_bytes'])
        bits=(b['nll_nats']-a['nll_nats'])/ln2
        rows.append(dict(held_native_index=idx,targets=n,raw_bytes=B,control_nll_nats=a['nll_nats'],boost_nll_nats=b['nll_nats'],delta_bits=bits,delta_bpb=bits/B if B else None))
    support=[r for r in rows if r['raw_bytes']]; ds=[r['delta_bpb'] for r in support]
    summary=dict(bearing=len(ds),improved=sum(d<0 for d in ds),worsened=sum(d>0 for d in ds),tied=ds.count(0),
                 macro_mean=float(np.mean(ds)) if ds else None,macro_median=float(np.median(ds)) if ds else None)
    if ds:
        top=max(support,key=lambda r:abs(r['delta_bits'])); other=[r for r in support if r is not top]; denom=sum(abs(r['delta_bits']) for r in support)
        summary.update(top_abs_contributor_index=top['held_native_index'],top_abs_bit_share=abs(top['delta_bits'])/denom if denom else None,
                       micro_without_top=sum(r['delta_bits'] for r in other)/sum(r['raw_bytes'] for r in other) if other else None)
    return rows,summary


def main(cache):
    start=time.monotonic(); torch.set_num_threads(2); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    tr=p.archived(); lut=p.panel_control_lut(); sha=p.sha(cache.read_bytes()); assert sha=='2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937'
    tok=tr.M.CopyTikTok.load(str(cache)); tag=tr.ToolArgsTokenTagger(tok); assert tag.enabled and tok.vocab_size==32768
    src,off=tr.load_source_tokens(str(p.train_dir)); dec=tr.SourceDecoder('/data/tokenizer/tokenizer.json'); short=torch.from_numpy(tok.pb_lens<=2)
    held,train,split=partition(tr,tok,tag,len(off)); result=dict(split=split,tokenizer_sha256=sha,seeds={},torch_version=str(torch.__version__),numpy_version=np.__version__,python_version=sys.version)
    if len(train)!=128 or len(held)!=32:
        result.update(decision='fresh split shortfall',elapsed_seconds=time.monotonic()-start); return result
    def docs(rows,e): return [p.document(i,tok,tag,src,off,dec,tr,e) for i in rows]
    hd=docs(held,True); td=docs(train,False); ep=p.windows(hd,51864,False); eb=list(p.batches(hd,ep,128,tr,tok.eos_id))
    result.update(held_windows=len(ep),held_plan_sha256=p.sha(json.dumps(ep).encode()),control_lut=lut.tolist())
    for seed in (51862,51863):
        tb=list(p.batches(td,p.windows(td,seed,True),64,tr,tok.eos_id)); h=p.hashlib.sha256(); counts=np.zeros(9,np.int64)
        for x,y,c,v,_ in tb:
            for arr in (x,y,c,v): h.update(arr.numpy().tobytes())
            counts+=np.bincount(c[v].numpy(),minlength=9)
        audit=dict(checked_batches=0,max_relative_mass_error=0.,min_coefficient=1.,short_mass_gain={'6':0.,'7':0.})
        pair=dict(stream_sha256=h.hexdigest(),updates=len(tb),input_tokens=sum(b[0].numel() for b in tb),valid_targets=int(counts.sum()),train_category_counts=counts.tolist(),audit=audit,arms={}); result['seeds'][seed]=pair
        byrepo={}
        for arm in ('control','boost'):
            torch.manual_seed(seed); net=p.Tiny(tok.vocab_size); optim=torch.optim.Adam(net.parameters(),lr=.003)
            init=p.sha(b''.join(t.detach().numpy().tobytes() for t in net.parameters())); assert pair.setdefault('init_sha256',init)==init
            for x,y,c,v,_ in tb:
                w=lut[c.long()]*v
                if arm=='boost': w=boost(w,y,c,v,short,audit)
                ce=F.cross_entropy(net(x),y,reduction='none'); loss=(ce*w).sum()/w.sum(); assert torch.isfinite(loss)
                optim.zero_grad(set_to_none=True); loss.backward(); optim.step()
            pair['arms'][arm],byrepo[arm]=evaluate(net.eval(),eb,ep,short)
            print('finished',seed,arm,file=sys.stderr,flush=True)
        pair['per_repo'],sm=breakdown(held,byrepo['control'],byrepo['boost']); pair['repo_summary']=sm
        a,b=(pair['arms'][k] for k in ('control','boost')); pair['delta_arg_bpb']=b['arg_bpb']-a['arg_bpb'] if a['arg_bpb'] is not None else None
        pair['adequate_support']=a['arg']['targets']>=512 and sm['bearing']>=8 and int(counts[6:8].sum())>=1024
    ds=[r['delta_arg_bpb'] for r in result['seeds'].values()]; result['mean_delta_arg_bpb']=sum(ds)/2 if None not in ds else None
    result['decision']='low support' if not all(r['adequate_support'] for r in result['seeds'].values()) else 'favorable' if max(ds)<0 else 'unfavorable' if min(ds)>0 else 'inconclusive'
    result['elapsed_seconds']=round(time.monotonic()-start,2); return result

if __name__=='__main__': print(json.dumps(main(Path(sys.argv[1])),indent=2,allow_nan=False))
