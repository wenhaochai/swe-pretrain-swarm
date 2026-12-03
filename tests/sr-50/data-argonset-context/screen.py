"""From neutral cwd: timeout -k 2 900 python -IB /abs/screen.py /abs/tok.json /abs/results.json"""
import hashlib
import importlib.util
import json
import math
import os
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

started = time.monotonic()
os.environ.update(TOKENIZERS_PARALLELISM='false', VECLIB_MAXIMUM_THREADS='1', BLIS_NUM_THREADS='1')
here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('context', here.parent/'data-shortboost-context/screen.py')
ctx = importlib.util.module_from_spec(spec); spec.loader.exec_module(ctx)
q, p, torch, np = ctx.q, ctx.p, ctx.torch, ctx.np
parent = here.parent/'data-argweight-proxy'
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
    forbidden = set.union(*sets.values()); seen = set(); chosen = []
    for i0 in np.random.default_rng(62471).permutation(n):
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


def control():
    blob = p.control/'submission.tar.gz'
    assert p.sha(blob.read_bytes())=='df0856bf0032130def87f1b193d83304b8fd3e3df757b732b196382360d57149'
    with tarfile.open(blob) as t:
        for m in t:
            assert m.isfile() and Path(m.name).name==m.name and t.extractfile(m).read()==(p.control/m.name).read_bytes()
    assert p.sha((p.control/'model.py').read_bytes())==json.loads((p.root/'auto/381.json').read_bytes())['files_sha256']['model.py']
    sys.path.insert(0,str(p.control)); import train as tr
    assert Path(tr.__file__)==p.control/'train.py' and Path(tr.M.__file__)==p.control/'model.py'
    return tr


def document(i, tok, tag, src, off, dec, tr, audit):
    assert i>=0 and off[i][0]>=0
    text,bos,eos=dec.decode_body(src,*off[i]); assert bos and eos
    ids=np.r_[np.int64(tok.bos_id),tok.encode_to_numpy(text)].astype(np.int64)
    assert len(ids)>=128 and tag.sh_id in ids
    c=tag.tag_session_slice(ids,0,len(ids)); a=(c==6)|(c==7)
    onset=np.zeros(len(c),bool); onset[1:]=a[1:] & ~a[:-1] & (ids[1:]!=tok.eos_id) & (ids[:-1]!=tok.eos_id)
    raw=b''.join(tok.pb[t] for t in ids); assert raw==tok.pb[tok.bos_id]+text.encode()
    lens=tok.pb_lens[ids]; ends=np.cumsum(lens,dtype=np.int64); starts=ends-lens
    assert lens.min()>0
    # Independent literal-byte parser: restrict regex search to an assistant body,
    # skipping initial think just as the native tagger does. Never use categories to select spans.
    header=b'<|start_header_id|>assistant<|end_header_id|>'; pos=0; spans=[]
    while (k:=raw.find(header,pos))>=0:
        body=k+len(header); end=raw.find(b'<|eot_id|>',body); end=len(raw) if end<0 else end
        pos=body; begin=body+int(raw[body:body+1]==b'\n')
        if raw.startswith(b'<think>',begin):
            m=tr.THINK_B.match(raw,begin,end); begin=m.end() if m else end
        spans.extend(m.span(1) for m in tr.ARGS_B.finditer(raw,begin,end))
    full={m.span(1) for m in tr.ARGS_B.finditer(raw)}
    audit['outside_scope_raw_matches']+=len(full-set(spans)); audit['eligible_captures']+=len(spans)
    rawb=np.zeros(len(c),np.int32); expected=np.zeros(len(c),bool)
    for l,r in spans:
        lo,hi=np.searchsorted(ends,[l,r],side='right')
        if lo==hi:
            audit['captures_without_native_piece']+=1; continue
        front=int(l-starts[lo]); tail=int(r-ends[hi-1]); assert front>=0 and tail>=0
        audit['start_straddles']+=int(front>0); audit['leading_nonliteral_bytes']+=front
        audit['end_straddles']+=int(tail>0); audit['residual_literal_bytes']+=tail
        expected[lo]=True; w=np.minimum(ends[lo:hi],r)-np.maximum(starts[lo:hi],l); w[-1]+=tail
        assert w.sum()==r-l and np.all(w>0); rawb[lo:hi]=w
    audit['onset_mismatched_positions']+=int(np.count_nonzero(expected!=onset))
    audit['argument_mismatched_positions']+=int(np.count_nonzero((rawb>0)!=a))
    audit['literal_bytes']+=int(rawb.sum()); audit['role_switch_continuations']+=int(np.sum(a[1:] & a[:-1] & (c[1:]!=c[:-1])))
    return (ids,c,rawb),onset


def tilt(w,c,v,o,gains):
    out=w.clone(); a=v&((c==6)|(c==7)); assert not (o&~a).any()
    for role in (6,7):
        m=v&(c==role); f=o[m].float().sum()/m.sum().clamp_min(1)
        out[m]=w[m]*(1+.25*(o[m].float()-f)); gains[str(role)]+=float((out[m&o]-w[m&o]).double().sum())
    for m in (v,v&(c==6),v&(c==7)):
        mass=w[m].double().sum().item(); err=abs(out[m].double().sum().item()-mass)/max(1.,mass)
        gains['max_relative_error']=max(gains['max_relative_error'],err); assert err<=2e-6
    assert torch.equal(w[~a].view(torch.int32),out[~a].view(torch.int32)) and (out[v]>0).all()
    return out


def stream(docs, labels, plan, training, tr, tok, lut):
    size=64 if training else 128; digest=hashlib.sha256(); batches=[]; support=Counter(); distinct=set(); gains=Counter()
    for coords,(x,y,c,v,b) in zip(plan,p.batches(docs,plan,size,tr,tok.eos_id),strict=True):
        starts=[max(0,s-64) if training else s for _,s in coords]
        wide=torch.from_numpy(np.stack([docs[i][0][k:k+128] for (i,_),k in zip(coords,starts)]))
        rows=torch.cat([torch.arange(size)+s-k+j*128 for j,((i,s),k) in enumerate(zip(coords,starts))]); flat=wide.flatten()
        assert torch.equal(flat[rows],x.flatten()) and torch.equal(flat[rows[v]+1],y[v])
        o=torch.from_numpy(np.stack([np.roll(labels[i][s:s+size],-1) for i,s in coords]).reshape(-1)) & v
        for j,(i,s) in enumerate(coords):
            for pos in torch.where(o.view(-1,size)[j])[0].tolist(): distinct.add((i,s+pos+1))
        support['valid']+=int(v.sum()); support['arg']+=int((v&((c==6)|(c==7))).sum()); support['raw_bytes']+=int(b[v].sum())
        for r in (6,7): support['onset_'+str(r)]+=int((o&(c==r)).sum())
        if training: tilt(lut[c.long()]*v,c,v,o,gains)
        for t in (wide,rows,y,c,v,b,o): digest.update(t.numpy().tobytes())
        batches.append((wide,rows,y,c,v,b,o))
    support.update(distinct_onsets=len(distinct),onset_repos=len({i for i,_ in distinct}),input_tokens=sum(z[0].numel() for z in batches))
    return batches,dict(support=support,stream_sha256=digest.hexdigest(),mass_audit=gains)


@torch.no_grad()
def evaluate(net,batches,plan):
    pooled={k:Counter() for k in ['arg','onset','continuation']}; repos={}
    for (x,rows,y,c,v,b,o),[(repo,_)] in zip(batches,plan,strict=True):
        ce=p.F.cross_entropy(net(x,rows),y,reduction='none').double(); a=v&((c==6)|(c==7))
        for k,m in [('arg',a),('onset',o),('continuation',a&~o)]:
            z=dict(nll_nats=float(ce[m].sum()),targets=int(m.sum()),arg_raw_bytes=int(b[m].sum())); pooled[k].update(z)
            if k=='arg': repos.setdefault(repo,Counter()).update(z)
    for k,z in pooled.items(): z['bpb']=z['nll_nats']/(math.log(2)*z['arg_raw_bytes'])
    return pooled,repos


def main(cache,out):
    assert __debug__; torch.set_num_threads(2); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    result=dict(status='incomplete',seeds={},numpy=np.__version__,torch=str(torch.__version__))
    def save(stage):
        result.update(stage=stage,elapsed_seconds=time.monotonic()-started); tmp=out.with_suffix('.tmp'); tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n'); tmp.replace(out)
    save('partition'); tr=control(); M=tr.M; lut=p.panel_control_lut()
    prior=json.loads((here.parent/'data-shortboost-context/results.json').read_bytes()); assert lut.tolist()==prior['control_lut']
    assert p.sha(cache.read_bytes())==prior['tokenizer_sha256']; cfg=prior['model_config']; result.update(model_config=cfg,model_sha256=prior['model_sha256'],tokenizer_sha256=prior['tokenizer_sha256'],control_lut=lut.tolist())
    tok=M.CopyTikTok.load(str(cache)); tag=tr.ToolArgsTokenTagger(tok); assert tag.enabled
    src,off=tr.load_source_tokens(str(p.train_dir)); dec=tr.SourceDecoder('/data/tokenizer/tokenizer.json')
    held,train,result['split']=partition(tr,tok,tag,len(off)); fail=[]
    if len(held)!=32 or len(train)!=128: result['status']='fresh split shortfall'; save('stopped before fitting'); return
    pools={}; result['alignment']={}
    for which,indices in [('train',train),('held',held)]:
        audit=Counter(); result['alignment'][which]=audit
        pools[which]=list(zip(*(document(i,tok,tag,src,off,dec,tr,audit) for i in indices)))
        for k in ('captures_without_native_piece','onset_mismatched_positions','argument_mismatched_positions'):
            if audit[k]: fail.append(which+' '+k)
        save('aligned '+which)
    td,to=pools['train']; hd,ho=pools['held']; plans={}; batches={}; rng=np.random.default_rng(62474); ep=[]
    for i,(ids,_,_) in enumerate(hd):
        n=len(ids)//128; ep.extend([[(i,int(k)*128)] for k in rng.choice(n,min(32,n),replace=False)])
    eb,result['held']=stream(hd,ho,ep,False,tr,tok,lut); hs=result['held']['support']; result['held'].update(windows=len(ep),plan_sha256=p.sha(json.dumps(ep).encode()))
    if not(hs['arg']>=512 and hs['distinct_onsets']>=64 and hs['onset_repos']>=12 and min(hs['onset_6'],hs['onset_7'])>=8): fail.append('held support')
    for seed in (62472,62473):
        plans[seed]=p.windows(td,seed,True); batches[seed],pair=stream(td,to,plans[seed],True,tr,tok,lut); result['seeds'][seed]=pair
        s=pair['support']; g=pair['mass_audit']; assert len(batches[seed])==192
        if not(s['arg']>=1024 and s['onset_6']+s['onset_7']>=64 and min(s['onset_6'],s['onset_7'])>=8 and s['distinct_onsets']>=32 and min(g['6'],g['7'])>0): fail.append(f'{seed} train support')
    result['failed_gates']=fail
    if fail: result['status']='stopped before fitting'; save('feasibility failed'); return
    save('feasibility passed')
    for seed,tb in batches.items():
        pair=result['seeds'][seed]; pair['arms']={}; per={}
        for arm in ('control','onset'):
            torch.manual_seed(seed); net=ctx.Predictor(M,cfg,seed); optim=torch.optim.Adam(net.parameters(),lr=.003)
            init=p.sha(b''.join(t.detach().numpy().tobytes() for t in net.parameters())); assert init==pair.setdefault('init_sha256',init)
            rec=pair['arms'][arm]=dict(updates=0,init_probe=ctx.probe(net)); gains=Counter(); save(f'train {seed} {arm}')
            for x,rows,y,c,v,b,o in tb:
                w=lut[c.long()]*v
                if arm=='onset': w=tilt(w,c,v,o,gains)
                ce=p.F.cross_entropy(net(x,rows),y,reduction='none'); loss=(ce*w).sum()/w.sum(); assert torch.isfinite(loss)
                optim.zero_grad(set_to_none=True); loss.backward(); optim.step(); rec['updates']+=1
                if rec['updates']%16==0: save(f'train {seed} {arm}')
            if arm=='onset': assert gains==pair['mass_audit']
            rec['final_probe']=ctx.probe(net.eval()); rec['scores'],per[arm]=evaluate(net,eb,ep); save(f'complete {seed} {arm}')
        pair['per_repo'],pair['repo_summary']=q.breakdown(held,per['control'],per['onset'])
        for row in pair['per_repo']: row['onset_arm_nll_nats']=row.pop('boost_nll_nats')
        c,t=[pair['arms'][k]['scores'] for k in ('control','onset')]; pair['delta_arg_bpb']=t['arg']['bpb']-c['arg']['bpb']
        pair['contributions']={k:(t[k]['nll_nats']-c[k]['nll_nats'])/(math.log(2)*c['arg']['arg_raw_bytes']) for k in ('onset','continuation')}; assert abs(sum(pair['contributions'].values())-pair['delta_arg_bpb'])<1e-10
        save(f'paired {seed}')
    ds=[s['delta_arg_bpb'] for s in result['seeds'].values()]; result.update(status='complete',direction='favorable' if max(ds)<0 else 'unfavorable' if min(ds)>0 else 'mixed',mean_pooled=sum(ds)/2,mean_macro=sum(s['repo_summary']['macro_mean'] for s in result['seeds'].values())/2); save('finished')


if __name__=='__main__': main(*map(Path,sys.argv[1:]))
