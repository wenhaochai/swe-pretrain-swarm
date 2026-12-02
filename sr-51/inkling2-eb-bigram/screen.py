"""TRAIN-only paired experiment; run in isolated mode with a fresh scratch path."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'RAYON_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
HERE = Path(__file__).resolve().parent
DONOR = HERE.parent / 'independent-bpe-d64-transfer'
sys.path.insert(0, str(DONOR))
import proxy, bpe, selection
import numpy as np
import torch
from nanotb import score, bpb


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def save(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')


def sparse(features, v, k=32):
    xy, cnt = np.unique(features, return_counts=True)
    x, y = np.divmod(xy, v)
    cm = np.bincount(y, weights=cnt, minlength=v)
    nx = np.bincount(x, weights=cnt, minlength=v)
    prob = (cm+8.)/(len(features)+8*v)
    bonus = .5*np.clip(np.log((cnt+64*prob[y])/((nx[x]+64)*prob[y])), 0., 6.)
    use = np.flatnonzero((cnt >= 3) & (bonus > 0))
    idx = use[np.lexsort((y[use], -cnt[use], x[use]))]
    # Sort once by predecessor/count/label; assign the rank within each group.
    rank = np.arange(len(idx))
    rank -= np.maximum.accumulate(np.where(np.r_[True, np.diff(x[idx]) != 0], rank, 0)) if len(idx) else rank
    keep = rank < k
    ids = np.zeros((v,k), np.int64); val = np.zeros((v,k), np.float32)
    i, r = idx[keep], rank[keep]
    ids[x[i],r] = y[i]; val[x[i],r] = bonus[i]
    return tuple(map(torch.from_numpy,(np.log(prob).astype(np.float32), ids, val)))


def mask_values(tok, ids, lens, sizes, exact=False):
    text = tok.decode(ids.tolist()); spans = score.tool_args_spans(text, score.tool_call_spans(text, score.assistant_spans(text)))
    of = bpe._recipe().args.piece_offsets(tok, ids.tolist(), text, lens, sizes)
    if exact:
        ref = bpe.appl.decode_offsets(SimpleNamespace(detokenize=tok.decode),ids.tolist(),text)
        assert np.array_equal(ref, of)
    mask = score.model_output_mask(text,of,spans)
    assert not mask[0]
    return mask, score.span_bytes(text,spans)


def make(out):
    start=time.monotonic(); off=np.load('/data/train/offsets.npy',allow_pickle=False); src=np.memmap('/data/train/tokens.bin',mode='r',dtype=np.uint32)
    ids=selection.fit_ids()[:128]; manifest=json.loads((DONOR/'panel.json').read_bytes()); held=manifest['ids']; assert set(held).isdisjoint(ids)
    dec=bpe.source_decoder(); tok=bpe.fit_tokenizer(src,off[ids],dec,target_vocab=8192); assert tok.vocab_size==8192
    train, fit_off=bpe.encode_train(tok,src,off[ids],dec)
    lens=np.asarray([len(s) if s and not s.endswith('�') else -1 for s in tok.ps]); sizes=np.asarray([len(b) for b in tok.pb])
    chunks=[]
    for d,(a,b) in enumerate(fit_off):
        doc=train[a:b-1].astype(np.int64); mask,_=mask_values(tok,doc,lens,sizes,exact=d<2)
        j=np.flatnonzero(mask); chunks.append(doc[j-1]*tok.vocab_size + doc[j])
    feats=np.concatenate(chunks); bias, labels, vals=sparse(feats,tok.vocab_size)
    arrays=dict(bias=bias.numpy(),labels=labels.numpy(),vals=vals.numpy(), eos=np.int64(tok.eos_id));rng=np.random.default_rng(527);layout=[]
    for s in (0,1): arrays[f'rows{s}']=proxy.train_rows(train,fit_off,s)
    for i,d in enumerate(held):
        text=bpe.held_text(src,off[d],dec); doc=np.asarray(tok.encode(text),np.int64);assert tok.decode(doc.tolist())==text
        mask,nb=mask_values(tok,doc,lens,sizes,exact=i==0); pos=np.flatnonzero(mask); choose=np.sort(rng.choice(pos,min(len(pos),32),replace=False)); n=0; ws=0
        for lo,hi,st,_ in bpb.plan(len(doc),128,None,int(doc[0])):
            j=choose[(choose>=max(lo+1,st)) & (choose<hi)]
            if len(j):
                for t,arr in enumerate((doc[lo:j[-1]],j-lo-1,doc[j])):arrays[f'w{i}_{ws}_{t}']=arr
                n+=len(j);ws+=1
        assert n==len(choose) and (n>0)==(nb>0);layout.append([nb,len(pos),n,ws])
    np.savez(out/'data.npz',**arrays); save(out/'inputs.json',dict(seconds=time.monotonic()-start,layout=layout,docs=held,fit_docs=len(ids),fit_tokens=len(train),fit_args=len(feats),entries=int((vals>0).sum()),hashes={k:digest(a) for k,a in arrays.items()}))


def adjust(z, left, table):
    if table is not None:
        ids,val=table; z.scatter_add_(1,ids[left],val[left])
    return z


def arm(out,s,treat):
    meta=json.loads((out/'inputs.json').read_bytes()); raw=np.load(out/'data.npz',allow_pickle=False); assert all(digest(raw[k])==v for k,v in meta['hashes'].items()); eos=int(raw['eos']); bias=torch.from_numpy(raw['bias']); rows=raw[f'rows{s}'];table=tuple(torch.from_numpy(raw[k]) for k in ('labels','vals')) if treat else None
    net=proxy.fresh(s,dict(proxy.CFG,vocab=len(bias))); init=proxy.state_hash(net);opt=proxy.IT.MuonH(net); w=net.lm_head.weight; gw=torch.zeros_like(w); mask=torch.ones(128);mask[-1]=0.; net.train(); tr=[];t0=time.monotonic()
    for step,row in enumerate(rows):
        x=torch.from_numpy(row);h=net.hidden(x,proxy.boundaries(x,eos),len(x)); pred=x.roll(-1); seen=0
        def ce(h,W,tgt,wt,inv,outgrad):
            nonlocal seen
            left=x[seen:seen+len(h)];seen+=len(h)
            unit=torch.sigmoid(((h@W.t()).float()+5.)/7.5); z=adjust(23.*unit+bias,left,table)
            lse=z.logsumexp(-1);p=(z-lse[:,None]).exp();i=torch.arange(len(tgt));p[i,tgt]-=1.
            outgrad.copy_(p*((23./7.5)*unit*(1-unit))*(wt*inv)[:,None]);return ((lse-z[i,tgt])*wt).sum()
        proxy.IT._ce_chunk_c=ce;loss=proxy.IT.ChunkedCE.apply(h,w,pred,mask,32,gw);assert seen==len(x) and loss.isfinite()
        loss.backward();w.grad=gw; f=proxy.IT.lr_factor(step,len(rows));opt.step(.01*f,.004*f);net.zero_grad(set_to_none=True);tr.append(loss.item())
    fit=time.monotonic()-t0;net.eval();bits=[]
    with torch.inference_mode():
        W=w.bfloat16().t().contiguous()
        for i,(nb,nt,sel,ws) in enumerate(meta['layout']):
            b=0.;n=0
            for j in range(ws):
                x,ix,y=(torch.from_numpy(raw[f'w{i}_{j}_{k}']) for k in range(3));h=net.hidden(x,proxy.boundaries(x,eos),len(x));z=adjust(proxy.logits(h[ix]@W,bias),x[ix],table); b+=bpb._bits_of(z,y).sum();n+=len(ix)
            assert sel==n;bits.append(b*nt/n if n else 0.)
    save(out/f's{s}t{treat}.json',dict(seed=s,treat=treat,init=init,rows=digest(rows),fit_seconds=fit,eval_seconds=time.monotonic()-t0-fit,loss_first16=np.mean(tr[:16]),loss_last16=np.mean(tr[-16:]),bits=bits))


def report(out):
    m=json.loads((out/'inputs.json').read_bytes());nb=np.array(m['layout'])[:,0];pairs=[];wins=[];tot=[]
    for s in (0,1):
        a,b=[json.loads((out/f's{s}t{t}.json').read_bytes()) for t in (0,1)];assert a['init']==b['init'] and a['rows']==b['rows']==m['hashes'][f'rows{s}'];v=np.asarray([a['bits'],b['bits']]);assert np.isfinite(v).all() and not v[:,nb==0].any();diff=v[1]-v[0];pairs.append(diff);wins.append(int((diff<0).sum()));tot.append((v.sum(1)/nb.sum()).tolist())
    per=np.mean(pairs,axis=0);ii=np.random.default_rng(52).integers(len(nb),size=(10000,len(nb)));den=nb[ii].sum(1);boot=per[ii].sum(1)[den>0]/den[den>0];d=np.diff(tot,axis=1).flatten(); save(out/'result.json',dict(control_treat=tot,deltas=d.tolist(),mean_delta=d.mean(),repo_bootstrap_ci95=np.quantile(boot,[.025,.975]).tolist(),wins=wins,pass_both=bool((d<0).all()),bytes=int(nb.sum()),fit_args=m['fit_args'],entries=m['entries']))

if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);unit=sys.argv[1];out=Path(sys.argv[2]);
    if unit=='make': out.mkdir(exist_ok=False);make(out)
    elif unit=='arm': arm(out,*map(int,sys.argv[3:5]))
    elif unit=='report':report(out)
    else:raise ValueError(unit)
