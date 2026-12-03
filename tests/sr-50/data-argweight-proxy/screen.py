"""Run from neutral cwd: timeout 600 python -IB /absolute/path/screen.py /absolute/tok.json"""
import os
for env in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'RAYON_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[env] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse, ast, hashlib, json, math, sys, tarfile, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

here = Path(__file__).resolve().parent
root = here.parents[2]
old = here.parent/'data-inkref15-argweight'
control = root/'sr-50/data-inkref15-control'
treatment = root/'sr-50/data-inkref15-argweight'
train_dir = Path('/data/train')
sha = lambda b: hashlib.sha256(b).hexdigest()


def archived():
    # Read archive members as bytes only. Import only the checked tracked sources.
    for arm, digest in [(control,'df0856bf0032130def87f1b193d83304b8fd3e3df757b732b196382360d57149'),
                        (treatment,'b64d8922ab3db96baf71d3d3de47640f72ed00f0485dd39894b58ab923fda5ae')]:
        archive = arm/'submission.tar.gz'
        assert sha(archive.read_bytes()) == digest
        with tarfile.open(archive) as tar:
            for m in tar:
                assert m.isfile() and Path(m.name).name == m.name
                assert tar.extractfile(m).read() == (arm/m.name).read_bytes()
    sys.path.insert(0,str(treatment))
    import train as tr
    return tr


def panel_control_lut():
    # The archived panel computes this np.array literal indexed by native category, times validity.
    tree = ast.parse((old/'panel.py').read_text())
    nodes = [n.value for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(v,ast.Name) and v.id=='before' for v in n.targets)]
    expr, = nodes
    assert ast.unparse(expr).endswith('[ci] * valid')
    return torch.tensor(ast.literal_eval(expr.left.value.args[0]),dtype=torch.float32)


def partition(tr, n):
    canon = tr.ES.canon_repo_key
    keys = []
    for line in tr.ES._open_gz_lines(str(train_dir/'sessions.jsonl.gz')):
        # Parse the metadata prefix, not the escaped session body. Schema is checked on every row.
        prefix, sep, _ = line.partition(b', "text":')
        row = json.loads(prefix+b'}' if sep else line)
        keys.append(canon(row.get('repo_key') or row.get('repo')))
    assert len(keys)==n
    candidates=np.random.default_rng(1337).choice(n,5600,replace=False)
    forbidden={keys[i] for i in candidates} | set(keys[:48])
    paths=tr.ES.auto_discover_subsets(str(train_dir))['paths']
    for p in paths.values():
        for ln in tr.ES._sample_gz_lines(p,24):
            rec=json.loads(ln); forbidden.add(canon(rec.get('repo_key') or rec.get('repo')))
    assert '' not in forbidden and len(paths)==4
    baseline=json.loads((old/'baseline.json').read_bytes())
    excluded=set(baseline['panels'][0]['indices']+baseline['panels'][1]['indices'])
    held=[]; train=[]; seen=set()
    for i0 in np.random.default_rng(50381).permutation(n):
        i=int(i0); k=keys[i]
        if i in excluded or not k or k in seen: continue
        if len(held)<32:
            if k in forbidden: continue
            held.append(i)
        else: train.append(i)
        seen.add(k)
        if len(train)==128: break
    hs={keys[i] for i in held}; ts={keys[i] for i in train}
    assert len(hs)==32 and len(ts)==128 and not hs & (ts|forbidden)
    return held, train, dict(native_rows=n,fit_candidate_indices=len(candidates),excluded_fit_discovery_repos=len(forbidden),
                             selected_extra_streams=sorted(paths),held_fit_repo_overlap=0,held_train_repo_overlap=0,
                             held_indices=held,train_indices=train,held_key_sha256=sha(json.dumps(sorted(hs)).encode()),
                             fit_exclusion_key_sha256=sha(json.dumps(sorted(forbidden)).encode()))


def document(i, tok, tag, src, off, dec, tr, eval_bytes):
    text,bos,eos=dec.decode_body(src,*off[i]); assert bos and eos
    ids=np.r_[np.int64(tok.bos_id),tok.encode_to_numpy(text)].astype(np.int64)
    cats=tag.tag_session_slice(ids,0,len(ids)); assert len(ids)>=128
    rawb=np.zeros(len(ids),np.int32)
    if eval_bytes:
        lens=tok.pb_lens[ids]; ends=np.cumsum(lens,dtype=np.int64)
        raw=b''.join(tok.pb[t] for t in ids)
        assert raw==tok.pb[tok.bos_id]+text.encode()
        for m in tr.ARGS_B.finditer(raw):
            a,b=m.span(1); lo,hi=np.searchsorted(ends,[a,b],side='right')
            if lo>=hi or not np.all((cats[lo:hi]==6)|(cats[lo:hi]==7)): continue
            w=np.minimum(ends[lo:hi],b)-np.maximum(ends[lo:hi]-lens[lo:hi],a)
            w[-1]+=b-ends[hi-1]; assert w.sum()==b-a and np.all(w>0)
            rawb[lo:hi]=w
        assert np.array_equal(rawb>0,(cats==6)|(cats==7))
    return ids,cats,rawb


def windows(docs, seed, training):
    rng=np.random.default_rng(seed); plan=[]
    if training:
        positions=[np.flatnonzero((c==6)|(c==7)) for _,c,_ in docs]
        eligible=[i for i,p in enumerate(positions) if len(p)]
        for _ in range(192):
            i=int(rng.integers(len(docs))); j=int(rng.choice(eligible))
            plan.append([(i,int(rng.integers(len(docs[i][0])-63))),
                         (j,int(np.clip(rng.choice(positions[j])-32,0,len(docs[j][0])-64)))])
    else:
        for i,(ids,_,_) in enumerate(docs):
            n=len(ids)//128
            for k in rng.choice(n,min(8,n),replace=False): plan.append([(i,int(k)*128)])
    return plan


def batches(docs, plan, width, tr, eos):
    for coords in plan:
        x,c,b=(np.stack([docs[i][field][s:s+width] for i,s in coords]) for field in range(3))
        y,c,v=tr.build_dense_targets(x,c,np.ones_like(x,bool),eos)
        yield tuple(map(torch.from_numpy,(x,y,c,v,np.roll(b,-1,axis=1).reshape(-1))))


class Tiny(nn.Module):
    def __init__(self,vocab):
        super().__init__(); self.emb=nn.Embedding(vocab,32); self.hidden=nn.Linear(96,32); self.out=nn.Linear(32,vocab)
    def forward(self,x):
        z=F.pad(self.emb(x),(0,0,2,0)); h=torch.cat((z[:,:-2],z[:,1:-1],z[:,2:]),-1)
        return self.out(self.hidden(h).tanh()).flatten(0,1)


@torch.no_grad()
def evaluate(net, held, evalplan, data, short):
    stats={k:[0,0,0.] for k in ['all','arg','copy','synth','short','wide']}; bearing=set()
    for coord,(x,y,c,v,b) in zip(evalplan,held,strict=True):
        nll=F.cross_entropy(net(x),y,reduction='none').double(); a=v&((c==6)|(c==7)); s=short[y]
        if a.any(): bearing.add(coord[0][0])
        for k,m in zip(stats,[v,a,v&(c==7),v&(c==6),a&s,a&~s],strict=True):
            r=stats[k]; r[0]+=int(m.sum()); r[1]+=int(b[m].sum()); r[2]+=float(nll[m].sum())
    out={k:dict(targets=n,arg_raw_bytes=b,nll_nats=z,nats_per_target=z/n if n else None) for k,(n,b,z) in stats.items()}
    _,b,z=stats['arg']; out['arg_bpb']=z/(math.log(2)*b) if b else None
    out['argument_bearing_repos']=len(bearing)
    return out


def main(cache):
    started=time.monotonic(); torch.set_num_threads(2); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    tr=archived(); lut=panel_control_lut(); digest=sha(cache.read_bytes())
    assert digest==json.loads((old/'baseline.json').read_bytes())['tokenizer_sha']
    tok=tr.M.CopyTikTok.load(str(cache)); assert tok.vocab_size==32768
    short=torch.from_numpy(tok.pb_lens<=2); tag=tr.ToolArgsTokenTagger(tok); assert tag.enabled
    src,off=tr.load_source_tokens(str(train_dir)); dec=tr.SourceDecoder('/data/tokenizer/tokenizer.json')
    held,train,split=partition(tr,len(off))
    def docs(rows,e): return [document(i,tok,tag,src,off,dec,tr,e) for i in rows]
    hd=docs(held,True); td=docs(train,False); ep=windows(hd,50384,False); eb=list(batches(hd,ep,128,tr,tok.eos_id))
    result=dict(tokenizer_sha256=digest,torch_version=str(torch.__version__),numpy_version=np.__version__,python_version=sys.version,
                split=split,held_windows=len(ep),held_plan_sha256=sha(json.dumps(ep).encode()),control_lut=lut.tolist(),seeds={})
    for seed in (50382,50383):
        plan=windows(td,seed,True); tb=list(batches(td,plan,64,tr,tok.eos_id)); h=hashlib.sha256()
        counts=np.zeros(9,np.int64)
        for x,y,c,v,_ in tb:
            for t in (x,y,c,v): h.update(t.numpy().tobytes())
            counts+=np.bincount(c[v].numpy(),minlength=9)
        pair=dict(stream_sha256=h.hexdigest(),updates=len(tb),input_tokens=sum(batch[0].numel() for batch in tb),
                  valid_targets=int(counts.sum()),train_category_counts=counts.tolist(),arms={}); result['seeds'][seed]=pair
        for arm in ['control','treatment']:
            torch.manual_seed(seed); net=Tiny(tok.vocab_size); optim=torch.optim.Adam(net.parameters(),lr=.003)
            init=sha(b''.join(t.detach().numpy().tobytes() for t in net.parameters())); assert pair.setdefault('init_sha256',init)==init
            for x,y,c,v,_ in tb:
                w=lut[c.long()]*v
                if arm=='treatment': w=tr.redistribute_arg_weight(w,y,c,v,short)
                ce=F.cross_entropy(net(x),y,reduction='none'); loss=(ce*w).sum()/w.sum(); assert torch.isfinite(loss)
                optim.zero_grad(set_to_none=True); loss.backward(); optim.step()
            pair['arms'][arm]=evaluate(net.eval(),eb,ep,hd,short)
        ctl,tx=(pair['arms'][a] for a in ('control','treatment')); assert ctl['arg']['targets']==tx['arg']['targets']
        pair['delta_arg_bpb']=tx['arg_bpb']-ctl['arg_bpb'] if ctl['arg_bpb'] is not None else None
        pair['adequate_support']=ctl['arg']['targets']>=512 and ctl['argument_bearing_repos']>=8 and counts[6:8].sum().item()>=1024
    ds=[p['delta_arg_bpb'] for p in result['seeds'].values()]; result['mean_delta_arg_bpb']=sum(ds)/2 if None not in ds else None
    enough=all(p['adequate_support'] for p in result['seeds'].values()); result['decision']=('low support' if not enough else 'favorable' if max(ds)<0 else 'unfavorable' if min(ds)>0 else 'inconclusive')
    result['elapsed_seconds']=round(time.monotonic()-started,2); print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('tokenizer',type=Path); main(p.parse_args().tokenizer)
