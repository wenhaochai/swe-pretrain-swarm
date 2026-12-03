"""Fixed transfer comparison. Run once in an empty output directory (see README)."""
import ast
from collections import Counter
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import runpy
import sys
import time

start = time.monotonic()
root = Path('/workspace')
out = Path(__file__).resolve().parent
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
allowed = os.sched_getaffinity(0)
cpu = min(allowed - {0} or allowed)
os.sched_setaffinity(0, {cpu})
sha = lambda b: hashlib.sha256(b).hexdigest()
pins = {'residual-calibration46/experiment.py':'d1947abcb2f8e0d9afd021199b1c78c9906d841d8cfc75d7f651bbe6b5dcbf8c',
        'residual-calibration46/results.json':'d60a38189c388091e82daf20f734db7d04d75e1476660b305c506413748d6538',
        'weighted-prior46/test_prior.py':'643edace375af433b8c29c1393d9ee4ead0f8dd56725377a01298bd70b9837de',
        'weighted-prior46/aggregate.json':'2a2d7bf5ae8c04d67ac4e24f2f700e60dc27f60a6f60ef357538619613983cba'}
for p,h in pins.items(): assert sha((root/p).read_bytes()) == h
r = runpy.run_path(str(root/'residual-calibration46/experiment.py'))
ref = json.loads((root/'residual-calibration46/results.json').read_bytes())
wref = json.loads((root/'weighted-prior46/aggregate.json').read_bytes())
c,torch,np,F,V = (r[k] for k in ('c','torch','np','F','V'))
assert os.sched_getaffinity(0) == {cpu} and torch.get_num_threads()==torch.get_num_interop_threads()==1


def select():
    # Invoke just the pinned selection function, with the same reader instrumented
    # to retain metadata (not text) for a second, independent acceptance pass.
    meta=[]
    def reader(*args):
        for k,h,t in c['read'](*args):
            meta.append((k,h)); yield k,h,t
    p=root/'weighted-prior46/test_prior.py'
    fn,=[n for n in ast.parse(p.read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=='panel']
    ns={'c':dict(c,read=reader),'sha':sha}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(p),'exec'),ns)
    fit,check,n=ns['panel'](); assert n==len(meta)==wref['rows_read']
    keys,hashes=map(set,zip(*meta[:2048])); picks=[]
    for i,(k,h) in enumerate(meta[2048:],2048):
        if not k or k in keys or h in hashes: continue
        if int.from_bytes(hashlib.sha256(('fixedtoken46:'+k).encode()).digest()[:4],'big')%5: continue
        picks.append(i); keys.add(k); hashes.add(h)
    assert [meta[i] for i in picks]==[(k,h) for k,h,_ in check] and len(picks)==12
    assert not set(k for k,_,_ in check)&set(k for k,_,_ in fit)
    assert not set(h for _,h,_ in check)&set(h for _,h,_ in fit)
    for _,h,t in fit+check: assert sha(t.encode())==h
    return fit,check,picks


def audit_doc(row,vocab,split):
    # Independent rank and byte-interval calculation: no dense byte mask,
    # judge window planner, or panel counts used here.
    k,h,t=row; ids,ends=c['encode'](t,vocab); starts=np.r_[0,ends[:-1]]
    spans=c['tool_args_spans'](t,c['calls'](t)); byte_spans=[]; last=z=0
    a=np.zeros(len(ids),bool)
    for left,right in spans:
        lo=z+len(t[last:left].encode()); z=lo+len(t[left:right].encode()); last=right
        byte_spans.append((lo,z)); a[np.searchsorted(ends,lo,side='right'):np.searchsorted(ends,z,side='right')]=True
    ranges=[(s,min(s+(63 if s else 127),len(ids))) for s in itertools.chain([0],range(127,len(ids),63))]
    pools=[[],[]]
    for s,e in ranges:
        pos=int(a[s:e].any()); pools[pos].append((sha(f'rescal46/{split}/{h}/{s}'.encode()),s,e))
    chosen=[v for pool in pools for v in sorted(pool)[:r['CAP'][split]]]
    rank=[]; den=Counter(); observed=np.zeros(V,'int64'); allc=observed.copy()
    for key,s,e in chosen:
        rank.append(key); arg=int(a[s:e].sum()); b0,b1=int(starts[s]),int(ends[e-1])
        nb=sum(max(0,min(hi,b1)-max(lo,b0)) for lo,hi in byte_spans)
        den.update(dict(windows=1,arg_bytes=nb,arg_tokens=arg,nonarg_tokens=e-s-arg))
        observed+=np.bincount(ids[s:e][a[s:e]],minlength=V); allc+=np.bincount(ids[s:e],minlength=V)
    full=dict(tokens=len(ids),arg_bytes=sum(z-lo for lo,z in byte_spans),arg_tokens=int(a.sum()),arg_spans=len(spans),windows_with_args=len(pools[1]))
    return rank,den,observed,allc,full


def digest(a,dtype): return sha(np.asarray(a,dtype=dtype).tobytes())


def scoring(model,data,biases,den):
    x,y,a=data; sums={arm:np.zeros(3) for arm in biases}; valid=y!=-100
    assert int(a.sum())==den['arg_tokens'] and int((valid&~a).sum())==den['nonarg_tokens']
    for xx,yy,aa in zip(x.split(8),y.split(8),a.split(8)):
        z=model(xx); v=yy!=-100
        for arm,bias in biases.items():
            loss=F.cross_entropy((z+bias).transpose(1,2),yy,reduction='none').double()/math.log(2)
            sums[arm]+=[loss[aa].sum().item(),loss[v&~aa].sum().item(),loss[v].sum().item()]
    result={}
    for arm,(ab,nb,total) in sums.items():
        assert math.isclose(ab+nb,total,abs_tol=1e-8,rel_tol=0)
        result[arm]=dict(arg_bits=ab,nonarg_bits=nb,all_bits=total)
    return result


@torch.inference_mode()
def main():
    fit,check,picks=select(); vocab=c['vocabulary'](fit)
    vh=sha(b''.join(bytes([len(p)])+p for p in vocab)); assert vh==ref['reference_hashes']['vocab_sha256']
    data,fi,_=r['panel'](fit,vocab,'fit'); assert fi==ref['fit']
    ranks=[]; fitden=Counter(); O=np.zeros(V,'int64'); A=O.copy()
    for row in fit:
        rr,dd,oo,aa,_=audit_doc(row,vocab,'fit'); ranks+=rr; fitden.update(dd); O+=oo; A+=aa
    assert sha(''.join(ranks).encode())==fi['selection_sha256'] and fitden==fi['counts']['total']
    x,y,a=data; assert np.array_equal(A,np.bincount(y[y!=-100],minlength=V)) and np.array_equal(O,np.bincount(y[a],minlength=V))
    lp=lambda n:np.log((n+1)/(n.sum()+V)); prior=torch.from_numpy((.5*(lp(O)-lp(A))).astype('float32'))
    fit_doc_hash=sha(''.join(h for _,h,_ in fit).encode()); assert fit_doc_hash==ref['reference_hashes']['main_fit']['ordered_hash']
    fit_hashes=dict(ordered_texts=fit_doc_hash,vocabulary=vh,observed_arg_i64=digest(O,'<i8'),all_scored_i64=digest(A,'<i8'),applied_prior_f32=digest(prior,'<f4'))
    models={}; biases={}; checkpoints={}
    for name in r['MODELS']:
        m=r['d']['load'](name,V); models[name]=m; b,counts=r['fit_residual'](m,data)
        # Reconstruct expected counts via position-wise log-normalization and
        # a different reduction order; compare the actual applied float32 bias.
        E=np.zeros(V,np.float64)
        for xx,aa in zip(x.split(8),a.split(8)):
            z=m(xx)[aa].double(); E+=torch.exp(z-z.logsumexp(-1,keepdim=True)).numpy().sum(axis=0)
        assert abs(E.sum()-O.sum())<1e-8 and np.array_equal((.5*np.log((O+1)/(E+1))).astype('float32'),b.numpy())
        biases[name]={'raw':0.,'prior':prior,'residual':b}
        checkpoints[name]=dict(sha256=r['d']['CHECKPOINTS'][name],fit_counts=counts,applied_residual_f32=digest(b,'<f4'))
    repos=[]; full_den=Counter(); total_den=Counter(); check_ranks=[]
    for j,row in enumerate(check,1):
        data,info,_=r['panel']([row],vocab,'check'); ranks,den,_,_,full=audit_doc(row,vocab,'check'); full_den.update(full)
        assert info['selection_sha256']==sha(''.join(ranks).encode()) and den==info['counts']['total']
        total_den.update(den); check_ranks.extend(ranks)
        scores={n:scoring(m,data,biases[n],den) for n,m in models.items()}
        repos.append(dict(repo=j,row_index=picks[j-1],den=den,scores=scores)); print('repo',j,json.dumps(repos[-1]),flush=True)
    assert full_den==wref['test_denominator']; print('shared denominators',dict(total_den),flush=True)
    pooled={}; wins={}
    for name in models:
        pooled[name]={arm:{k:sum(p['scores'][name][arm][k] for p in repos) for k in ('arg_bits','nonarg_bits','all_bits')} for arm in biases[name]}
        wins[name]={}
        for left,right in [('prior','raw'),('residual','raw'),('residual','prior')]:
            wins[name][left+'_vs_'+right]={}
            for k in ('arg_bits','nonarg_bits','all_bits'):
                ds=[p['scores'][name][left][k]-p['scores'][name][right][k] for p in repos]
                wins[name][left+'_vs_'+right][k]=dict(win=int(sum(d<0 for d in ds)),tie=ds.count(0),loss=int(sum(d>0 for d in ds)))
    result=dict(fit=fi,fit_hashes=fit_hashes,checkpoints=checkpoints,excluded_prefix=2048,rows_read=picks[-1]+1,full_check_den=full_den,
                check_selection_sha256=sha(''.join(check_ranks).encode()),den=total_den,repos=repos,pooled=pooled,wins=wins,
                source_pins=pins,script_sha256=sha(Path(__file__).read_bytes()),cpu=cpu,torch=torch.__version__,numpy=np.__version__,seconds=time.monotonic()-start)
    with (out/'results.json').open('x') as f: json.dump(result,f,indent=2,allow_nan=False); f.write('\n')
    print('pooled',json.dumps(pooled),'wins/ties/losses',json.dumps(wins),flush=True)

if __name__=='__main__': main()
