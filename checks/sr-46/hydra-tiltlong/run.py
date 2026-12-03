"""Replay the fingerprinted histlong panel; persist anonymous aggregate sums only."""
from pathlib import Path
import os, sys, hashlib, runpy, json, itertools
root=Path(__file__).resolve().parent
hist=Path('/workspace/hydra-histlong46'); sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
assert len(os.sched_getaffinity(0))==1 and not os.sched_getaffinity(0)&{25,29}
assert sha(hist/'run.py')=='0e798044a47fc93f31cdffeccf3f0f1d86a2573839e4a6592de65ef358962358'
assert sha(hist/'model.py')=='0f73ab17016e6d8c068b247645c226f46b87cd28c3dc558ad1ae22f1bffdc965'
assert sha(hist/'aggregate.json')=='3bdebe041be3fb1c72cb0e6cefe7026904465963a796e147b733c9afd0d6bc86'
ctx={'__file__':str(hist/'run.py')}; exec((hist/'run.py').read_text().split('\nwitness =')[0],ctx)
np,tok,score,eos,plan,docs,env,ref=(ctx[k] for k in ('np','tok','score','eos','plan','docs','env','ref'))
old=runpy.run_path(str(hist/'model.py'))['scores']; new=runpy.run_path(str(root/'model.py'))['scores']
archive=json.loads((hist/'aggregate.json').read_bytes()); names=('raw','additive','tilt'); buckets=('arg','other')
assert len(docs)==24 and tok.vocab_size==archive['vocab']
windows=0; total=np.zeros((2,5)); den=np.zeros(2,int); targets=den.copy(); maxerr=0.
wtl={k:{f'{b} vs {a}':[0,0,0] for a,b in itertools.combinations(names,2)} for k in buckets}
for (text,a,c,g,ab),historical in zip(docs,ref['docs'],strict=True):
    ids=np.asarray(tok.encode(text)); assert tok.decode(ids.tolist())==text
    off=env['decode'](env['types'].SimpleNamespace(detokenize=tok.decode),ids.tolist(),text); assert off is not None
    arg=np.logical_and.reduce([score.model_output_mask(text,off,s) for s in (a,c,g)])
    assert not arg[0] and not arg[ids==eos].any() and ab==historical['arg_bytes']
    local=np.zeros_like(total); control=np.zeros((2,2)); touched=np.zeros(len(ids),bool); counts=np.zeros(2,int)
    for lo,hi,st,prep in plan.plan(len(ids),32768,None,ids[0]):
        assert not prep; windows+=1; st=max(st,lo+1); cut=st-lo-1
        row=ids[lo:hi-1]; tgt=ids[lo+1:hi]
        values=np.asarray(list(new(row,tgt,eos,tok.vocab_size)))[cut:].T
        replay=np.asarray(list(old(row,tgt,eos,tok.vocab_size)))[cut:,[0,2]].T
        assert np.allclose(values[:2],replay,rtol=1e-14,atol=0)
        assert np.all((values[:3]>0)&(values[:3]<=1+1e-15)) and np.all(values[3:]>=1)
        measure=np.log2(values); measure[:3]*=-1; replay=-np.log2(replay)
        assert not touched[st:hi].any(); touched[st:hi]=True
        for j,sel in enumerate((arg[st:hi],~arg[st:hi]&(tgt[cut:]!=eos))):
            counts[j]+=sel.sum(); local[j]+=measure[:,sel].sum(axis=1); control[j]+=replay[:,sel].sum(axis=1)
    assert touched[1:].all() and counts.tolist()==[int(arg.sum()),historical['other_targets']]
    assert np.max(abs(local[:,2]-local[:,0]-local[:,3]+local[:,4]))<1e-6
    maxerr=max(maxerr,float(np.max(abs(local[:,:2]-control))))
    for j,k in enumerate(buckets):
        for i,h in itertools.combinations(range(3),2):
            d=local[j,h]-local[j,i]; wtl[k][f'{names[h]} vs {names[i]}'][0 if d< -1e-9 else 2 if d>1e-9 else 1]+=1
    total+=local; targets+=counts; den += [ab,counts[1]]
out=dict(sessions=len(docs),windows=windows,vocab=tok.vocab_size,source_sha={f:sha(root/f) for f in ('run.py','model.py')},max_abs_session_replay_bits=maxerr,wins_ties_losses=wtl)
assert windows==archive['windows'] and maxerr<1e-6
for j,k in enumerate(buckets):
    sums=total[j]; prev=archive[k]; assert (den[j],targets[j])==(prev['denominator'],prev['targets'])
    assert max(abs(sums[:2]-[prev['bits']['unigram'],prev['bits']['capped']]))<1e-6
    keys=(*names,'normalization_cost','true_target_bonus')
    out[k]=dict(denominator=int(den[j]),targets=int(targets[j]),bits=dict(zip(keys,sums)),rate=dict(zip(keys,sums/den[j])))
(root/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
print('Completed 24-session panel and raw/additive replay.')
