"""Bounded CPU-only paired residual calibration; run with python -I -B."""
import hashlib
import json
import math
import runpy
import sys
import time
from pathlib import Path

START = time.monotonic()
OUT = Path(__file__).resolve().parent
BASE = Path('/workspace/argprior-diag46')
sha = lambda b: hashlib.sha256(b).hexdigest()
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
assert sha((BASE/'diagnose.py').read_bytes()) == '98ae822b27213c443ce93a2596d408b60c954e456b6bfa6587c7dd6b27d18316'
assert sha((BASE/'results.json').read_bytes()) == '67a8a5ab48822615aeba12c2e458447f54815644ca48d0e446287b73562ae1ea'
old = json.loads((BASE/'results.json').read_text())
d = runpy.run_path(str(BASE/'diagnose.py'))  # pinned definitions, train-only open guard, CPU caps
c, np, torch, F = (d[k] for k in ('c','np','torch','F'))
T, BOS, V = c['T'], 256, 513
MODELS = ('4601-main_only','4602-main_only')
CAP = {'fit': 2, 'check': 16}  # per document per stratum; keep all if fewer
NAMES = ('raw','prior','residual')


def panel(rows, vocab, split):
    """Select before inference, using only document hash, start and arg presence."""
    selected = []; allc = np.zeros(V,np.int64); argc = allc.copy(); argbytes = 0
    for repo,h,text in rows:
        ids,ends = c['encode'](text,vocab); bm = np.zeros(len(text.encode()),bool)
        spans = c['tool_args_spans'](text,c['calls'](text)); prev = byte = 0
        for a,b in spans:
            assert prev <= a < b <= len(text)
            byte += len(text[prev:a].encode()); n = len(text[a:b].encode()); bm[byte:byte+n] = True
            byte += n; prev = b
        assert bm.sum() == c['span_bytes'](text,spans) and ends[-1] == len(bm)
        argbytes += int(bm.sum()); mask = bm[ends-1]; assert BOS not in ids
        allc += np.bincount(ids,minlength=V); argc += np.bincount(ids[mask],minlength=V)
        pools = [[],[]]; last = 0
        for lo,hi,s,prepend in c['plan'](len(ids),T-1,BOS,int(ids[0])):
            assert prepend and lo<=s==last<hi<=lo+T-1; last = hi
            rank = sha(f'rescal46/{split}/{h}/{s}'.encode()); pools[int(mask[s:hi].any())].append((rank,lo,hi,s))
        assert last == len(ids)
        for pool in pools:
            for rank,lo,hi,s in sorted(pool)[:CAP[split]]:
                x = np.full(T,BOS,np.int64); x[1:hi-lo] = ids[lo:hi-1]
                y = np.full(T,-100,np.int64); y[s-lo:hi-lo] = ids[s:hi]
                a = np.zeros(T,bool); a[s-lo:hi-lo] = mask[s:hi]
                # Literal bytes of argument spans intersecting the scored interval,
                # not sum(piece lengths) for last-byte-labelled argument tokens.
                nb = int(bm[ends[s-1] if s else 0:ends[hi-1]].sum())
                assert np.array_equal(x[1:hi-lo],ids[lo:hi-1]) and x[0]==BOS
                selected.append((rank,x,y,a,nb,repo))
    assert len({r[0] for r in selected}) == len(selected)
    x,y,a = [torch.from_numpy(np.stack([r[i] for r in selected])) for i in (1,2,3)]
    nb = np.array([r[4] for r in selected]); valid = y!=-100
    assert not (a & ~valid).any() and not (y==BOS).any() and (argc<=allc).all()
    def den(keep):
        return dict(windows=int(keep.sum()),arg_tokens=int(a[keep].sum()),arg_bytes=int(nb[keep.numpy()].sum()),
                    nonarg_tokens=int((valid[keep]&~a[keep]).sum()))
    pos=a.any(1); counts={k:den(m) for k,m in [('arg_present',pos),('arg_absent',~pos),('total',torch.ones_like(pos))]}
    assert all(counts['total'][k]==counts['arg_present'][k]+counts['arg_absent'][k] for k in counts['total'])
    info=dict(counts=counts,docs=len(rows),repos=len({r[-1] for r in selected}),selection_sha256=sha(''.join(r[0] for r in selected).encode()))
    return (x,y,a), info, (allc,argc,argbytes)


def fit_residual(model, data):
    x,y,a = data; obs=torch.bincount(y[a],minlength=V); exp=torch.zeros(V,dtype=torch.float64)
    for xx,aa in zip(x.split(8),a.split(8)):
        p=model(xx)[aa].double().softmax(-1); exp+=p.sum(0)
    n=int(a.sum()); assert int(obs.sum())==n and abs(float(exp.sum())-n)<1e-8 and exp.min()>=0
    return (.5*((obs.double()+1)/(exp+1)).log()).float(), dict(observed_total=n,expected_total=float(exp.sum()))


def deltas(r):
    return {f'{a}_minus_{b}':{k:r[a][k]-r[b][k] for k in ('arg_bits_per_literal_byte','nonarg_bits_per_token','arg_bits','nonarg_bits')} for a,b in [('prior','raw'),('residual','raw'),('residual','prior')]}


def score(model, data, info, biases):
    x,y,arg=data; q=x[:1]; alt=q.clone(); alt[:,64:]=(alt[:,64:]+11)%V
    prefix_err=max(float(((model(q)+b)[:,:64]-(model(alt)+b)[:,:64]).abs().max()) for b in biases)
    assert prefix_err<1e-6
    totals={k:{arm:np.zeros(3) for arm in NAMES} for k in info['counts']}
    for xx,yy,aa in zip(x.split(8),y.split(8),arg.split(8)):
        raw=model(xx); pos=aa.any(1); valid=yy!=-100
        for arm,b in zip(NAMES,biases):
            z=raw+b  # identical bias on every position, no label or stratum input
            loss=F.cross_entropy(z.transpose(1,2),yy,reduction='none').double()/math.log(2)
            for key,sel in [('total',valid),('arg_present',valid&pos[:,None]),('arg_absent',valid&~pos[:,None])]:
                totals[key][arm]+=np.array([float(loss[sel&aa].sum()),float(loss[sel&~aa].sum()),float(loss[sel].sum())])
    err=0.; result={}
    for k,arms in totals.items():
        den=info['counts'][k]; result[k]={}
        for arm,(a,n,t) in arms.items():
            err=max(err,abs(a+n-t),max(abs(totals['total'][arm]-totals['arg_present'][arm]-totals['arg_absent'][arm])))
            result[k][arm]=dict(arg_bits=a,nonarg_bits=n,all_bits=t,nonarg_bits_per_token=n/den['nonarg_tokens'],
                arg_bits_per_literal_byte=a/den['arg_bytes'] if den['arg_bytes'] else None)
    assert err<1e-7
    return dict(scores=result,deltas=deltas(result['total']),max_reconstruction_error_bits=err,max_prefix_error=prefix_err)


@torch.inference_mode()
def main():
    fit,ev=d['reconstruct'](); check=[ev[i] for i in old['split_row_index']['test']]
    assert len(check)==6 and not ({k for k,h,t in fit}&{k for k,h,t in check}) and not ({h for k,h,t in fit}&{h for k,h,t in check})
    vocab=c['vocabulary'](fit); assert V==257+len(vocab) and sha(b''.join(bytes([len(p)])+p for p in vocab))==old['verified']['vocab_sha256']
    fd,fi,(allc,argc,ab)=panel(fit,vocab,'fit'); del fit
    logp=lambda n:np.log((n+1)/(n.sum()+V)); prior=(torch.tensor(logp(argc)-logp(allc),dtype=torch.float32))
    assert dict(tokens=int(allc.sum()),arg_tokens=int(argc.sum()),arg_bytes=ab,bias_sha256=sha(prior.numpy().astype('<f4').tobytes()))==old['fit']
    models={}; biases={}; counts={}
    for name in MODELS:
        models[name]=d['load'](name,V); biases[name],counts[name]=fit_residual(models[name],fd)
    cd,ci,_=panel(check,vocab,'check'); results={}
    for name in MODELS:
        results[name]=dict(**score(models[name],cd,ci,(0.,.5*prior,biases[name])),fit_counts=counts[name],checkpoint_sha256=d['CHECKPOINTS'][name])
    report=dict(fit=fi,check=ci,prior_fit=old['fit'],check_indices=old['split_row_index']['test'],models=results,window_cap_per_stratum_per_doc=CAP,
        reference_hashes=old['verified'],torch=torch.__version__,numpy=np.__version__,seconds=time.monotonic()-START,script_sha256=sha(Path(__file__).read_bytes()))
    with (OUT/'results.json').open('x') as f: json.dump(report,f,indent=2,allow_nan=False); f.write('\n')

if __name__=='__main__': main()
