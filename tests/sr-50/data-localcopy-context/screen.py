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
    old=json.loads((here.parent/'data-argonset-context/results.json').read_bytes())['split']
    assert p.sha(json.dumps(sorted(set.union(*sets.values()))).encode())==old['exclusion_keyset_sha256']
    for name in ('held_indices','train_indices'): sets['onset_'+name]=from_indices(old[name])
    sets['halfwarm_exposure']=from_indices(np.random.default_rng(38150).choice(n,96,replace=False))
    forbidden = set.union(*sets.values()); seen = set(); chosen = []
    for i0 in np.random.default_rng(64731).permutation(n):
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


CELLS=('arg','local_copy','distant_copy','synth')


def visible(row,eos):
    ids=row.tolist(); flags=np.zeros(len(ids),bool); latest={}; lo=0
    for t,z in enumerate(ids):
        if z==eos: latest.clear(); lo=t+1; continue
        if t-lo<3: continue
        latest[ids[t-3],ids[t-2]]=t-3
        flags[t]=latest.get((ids[t-1],z),-1000)>=t-64
    return flags


def oracle(row,eos):
    flags=[]; start=0; ids=row.tolist()
    for t,z in enumerate(ids):
        if z==eos: start=t+1
        flags.append(any(ids[j:j+2]==ids[t-1:t+1] for j in range(max(start,t-64),t-2)))
    return np.array(flags)


def fixtures():
    # Last admitted start versus one too far, overlap only, and EOS reset.
    for t,want in ((64,True),(65,False)):
        row=np.arange(90); row[t-1:t+1]=row[:2]; assert visible(row,-1)[t]==want
    for raw,want in (([1,1,1],False),([1,1,1,1],True),([1,2,-1,1,2],False)):
        assert visible(np.array(raw),-1)[-1]==want


def cells(c,v,local):
    cp=v&(c==7); sy=v&(c==6); assert not (local&~cp).any()
    return (cp|sy,local,cp&~local,sy)


def tilt(w,c,v,local):
    cp=v&(c==7); out=w.clone(); f=local.sum().float()/cp.sum().clamp_min(1)
    out[cp]=w[cp]*(1+.25*(local[cp].float()-f)); assert torch.equal(out[~cp].view(torch.int32),w[~cp].view(torch.int32)) and (out[cp]>0).all()
    err=max(abs(float((out[m].double()-w[m].double()).sum()))/max(1.,float(w[m].double().sum())) for m in (v,cp))
    assert err<=2e-6; return out,err,float((out[local].double()-w[local].double()).sum())


def stream(docs,plan,training,tr,tok,lut):
    size=64 if training else 128; h=hashlib.sha256(); positions={k:set() for k in CELLS}; support={k:Counter() for k in CELLS}; batches=[]; maxerr=gain=0.
    for coords,(x,y,c,v,b) in zip(plan,p.batches(docs,plan,size,tr,tok.eos_id),strict=True):
        starts=[max(0,s-64) if training else s for _,s in coords]; wide=np.stack([docs[i][0][k:k+128] for (i,_),k in zip(coords,starts)])
        rows=torch.cat([torch.arange(size)+s-k+j*128 for j,((i,s),k) in enumerate(zip(coords,starts))]); wide=torch.from_numpy(wide); flat=wide.flatten()
        assert torch.equal(flat[rows],x.flatten()) and torch.equal(flat[rows[v]+1],y[v]) and not v.view(-1,size)[:,-1].any()
        flags=np.stack([visible(row,tok.eos_id) for row in wide]); assert np.array_equal(flags,np.stack([oracle(row,tok.eos_id) for row in wide]))
        local=torch.zeros_like(v); local[v]=torch.from_numpy(flags.ravel())[rows[v]+1] & (c[v]==7)
        masks=cells(c,v,local); assert torch.equal(masks[0].int(),sum(m.int() for m in masks[1:]))
        if not training: assert torch.equal(b[v]>0,masks[0][v])
        for name,m in zip(CELLS,masks):
            support[name]['targets']+=int(m.sum()); support[name]['raw_bytes']+=int(b[m].sum())
            for j,(i,s) in enumerate(coords): positions[name].update((i,s+u+1) for u in torch.where(m.view(-1,size)[j])[0].tolist())
        if training:
            _,err,g=tilt(lut[c.long()]*v,c,v,local); maxerr=max(err,maxerr); gain+=g
        batch=(wide,rows,y,c,v,b,local); batches.append(batch)
        for a in batch: h.update(a.numpy().tobytes())
    for k in CELLS:
        support[k].update(distinct=len(positions[k]),repos=len({i for i,_ in positions[k]}))
        if training: del support[k]['raw_bytes'] # only held byte attribution requested/computed
        else: assert support[k]['distinct']==support[k]['targets']
    if not training: assert sum(support[k]['raw_bytes'] for k in CELLS[1:])==support['arg']['raw_bytes']
    return batches,dict(plan_sha256=p.sha(json.dumps(plan).encode()),stream_sha256=h.hexdigest(),batches=len(batches),support=support,max_mass_error=maxerr,local_weight_gain=gain)


@torch.no_grad()
def evaluate(net,batches,plan):
    pooled={k:Counter() for k in CELLS}; repos={}
    for (x,rows,y,c,v,b,local),[(i,_)] in zip(batches,plan,strict=True):
        ce=p.F.cross_entropy(net(x,rows),y,reduction='none').double()
        for k,m in zip(CELLS,cells(c,v,local)):
            z=dict(nll_nats=float(ce[m].sum()),targets=int(m.sum()),arg_raw_bytes=int(b[m].sum())); pooled[k].update(z)
            if k=='arg': repos.setdefault(i,Counter()).update(z)
    for z in pooled.values(): z['bpb']=z['nll_nats']/(math.log(2)*z['arg_raw_bytes'])
    for key in ('targets','arg_raw_bytes','nll_nats'): assert math.isclose(pooled['arg'][key],sum(pooled[k][key] for k in CELLS[1:]),rel_tol=1e-12)
    return pooled,repos


def main(cache,out):
    assert __debug__; torch.set_num_threads(2); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True); fixtures()
    r=dict(status='incomplete',seeds={},numpy=np.__version__,torch=str(torch.__version__))
    def save(stage):
        r.update(stage=stage,elapsed_seconds=round(time.monotonic()-started,3)); tmp=out.with_suffix('.tmp'); tmp.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n'); tmp.replace(out)
    save('partition'); tr=control(); prior=json.loads((here.parent/'data-shortboost-context/results.json').read_bytes()); lut=p.panel_control_lut(); cfg=prior['model_config']
    assert lut.tolist()==prior['control_lut'] and p.sha(cache.read_bytes())==prior['tokenizer_sha256']; r.update(model_config=cfg,tokenizer_sha256=prior['tokenizer_sha256'],model_sha256=prior['model_sha256'],control_lut=lut.tolist())
    tok=tr.M.CopyTikTok.load(str(cache)); tag=tr.ToolArgsTokenTagger(tok); assert tag.enabled
    src,off=tr.load_source_tokens(str(p.train_dir)); dec=tr.SourceDecoder('/data/tokenizer/tokenizer.json'); held,train,r['split']=partition(tr,tok,tag,len(off)); fail=[]
    if len(held)!=32 or len(train)!=128: r['status']='split shortfall'; save('stopped before fitting'); return
    def docs(ix,ev): return [p.document(i,tok,tag,src,off,dec,tr,ev) for i in ix]
    save('preparing held'); hd=docs(held,True); ep=p.windows(hd,64734,False); eb,r['held']=stream(hd,ep,False,tr,tok,lut); s=r['held']['support']
    if s['arg']['targets']<512 or s['arg']['repos']<8 or not s['synth']['raw_bytes'] or any(s[k]['targets']<64 or s[k]['repos']<4 for k in CELLS[1:3]): fail.append('held support')
    save('preparing train'); td=docs(train,False); streams={}
    for seed in (64732,64733):
        plan=p.windows(td,seed,True); streams[seed],pair=stream(td,plan,True,tr,tok,lut); r['seeds'][seed]=pair; s=pair['support']; assert pair['batches']==192
        if s['arg']['targets']<1024 or any(s[k]['targets']<128 or s[k]['distinct']<64 or s[k]['repos']<8 for k in CELLS[1:3]) or pair['local_weight_gain']<=0: fail.append(f'{seed} train support')
    r['failed_gates']=fail
    if fail: r['status']='support stop'; save('stopped before fitting'); return
    save('support passed')
    for seed,tb in streams.items():
        pair=r['seeds'][seed]; pair['arms']={}; per={}
        for arm in ('control','localcopy'):
            torch.manual_seed(seed); net=ctx.Predictor(tr.M,cfg,seed); opt=torch.optim.Adam(net.parameters(),lr=.003); init=p.sha(b''.join(a.detach().numpy().tobytes() for a in net.parameters())); assert init==pair.setdefault('init_sha256',init)
            rec=pair['arms'][arm]=dict(updates=0,init_probe=ctx.probe(net)); save(f'train {seed} {arm}'); h=hashlib.sha256()
            for batch in tb:
                x,rows,y,c,v,b,loc=batch
                for t in batch: h.update(t.numpy().tobytes())
                w=lut[c.long()]*v
                if arm=='localcopy': w,_,_=tilt(w,c,v,loc)
                ce=p.F.cross_entropy(net(x,rows),y,reduction='none'); loss=(ce*w).sum()/w.sum(); assert torch.isfinite(loss); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); rec['updates']+=1
                if rec['updates']%16==0: save(f'train {seed} {arm}')
            assert h.hexdigest()==pair['stream_sha256']; rec['final_probe']=ctx.probe(net.eval()); rec['scores'],per[arm]=evaluate(net,eb,ep); save(f'completed {seed} {arm}')
        pair['per_repo'],pair['repo_summary']=q.breakdown(held,per['control'],per['localcopy'])
        for row in pair['per_repo']: row['localcopy_nll_nats']=row.pop('boost_nll_nats')
        ctl,tx=[pair['arms'][arm]['scores'] for arm in ('control','localcopy')]; pair['delta_bpb']={k:tx[k]['bpb']-ctl[k]['bpb'] for k in CELLS}
        pair['contributions']={k:(tx[k]['nll_nats']-ctl[k]['nll_nats'])/(math.log(2)*ctl['arg']['arg_raw_bytes']) for k in CELLS[1:]}; assert math.isclose(sum(pair['contributions'].values()),pair['delta_bpb']['arg'],abs_tol=1e-10); save(f'paired {seed}')
    pairs=list(r['seeds'].values()); ds=[s['delta_bpb']['arg'] for s in pairs]; r.update(status='complete',decision='favorable' if max(ds)<0 else 'unfavorable' if min(ds)>0 else 'mixed',mean_delta_bpb={k:sum(s['delta_bpb'][k] for s in pairs)/2 for k in CELLS},mean_equal_repo_delta=sum(s['repo_summary']['macro_mean'] for s in pairs)/2); save('finished')


if __name__=='__main__': main(*map(Path,sys.argv[1:]))
