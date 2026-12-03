"""Matched train panel; all session-local measurements stay in memory."""
import hashlib, itertools, json, os, runpy, sys
from pathlib import Path

root = Path(__file__).resolve().parent
tilt = Path('/workspace/hydra-tiltlong46')
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
assert os.sched_getaffinity(0) == {28}
assert sha(tilt/'run.py') == 'dcdb5f7d5fd974889045fd0fc8991c5e8aa99c1c9f4ddc543cd1a4f81b057082'
assert sha(tilt/'model.py') == 'fca1af851a6de78cdd79e0a60a9acb9036271c756b90ab3bc98846834bff021e'
assert sha(tilt/'aggregate.json') == 'd77ac2e3e5f411f053dc4fb567e8d79cdad8b53433de8d76c8c6810e429914bb'
# Run only the frozen setup, never the old output writer.
ctx = {'__file__':str(tilt/'run.py')}
exec((tilt/'run.py').read_text().split('\nold=runpy.')[0],ctx)
np,tok,score,eos,plan,docs,env,ref = (ctx[k] for k in ('np','tok','score','eos','plan','docs','env','ref'))
old = runpy.run_path(str(tilt/'model.py'))['scores']
new = runpy.run_path(str(root/'model.py'))['scores']
archive = json.loads((tilt/'aggregate.json').read_bytes())
names = ('raw','additive','tilt','gate'); buckets = ('arg','other'); mass = ('additive','gate')
assert len(docs)==24 and tok.vocab_size==archive['vocab']
windows=0; total=np.zeros((2,6)); den=np.zeros(2,int); targets=den.copy(); maxerr=0.
wtl={k:{f'{b} vs {a}':[0,0,0] for a,b in itertools.combinations(names,2)} for k in buckets}
for (text,a,c,g,ab),historical in zip(docs,ref['docs'],strict=True):
    ids=np.asarray(tok.encode(text)); assert tok.decode(ids.tolist())==text
    off=env['decode'](env['types'].SimpleNamespace(detokenize=tok.decode),ids.tolist(),text); assert off is not None
    arg=np.logical_and.reduce([score.model_output_mask(text,off,s) for s in (a,c,g)])
    assert not arg[0] and not arg[ids==eos].any() and ab==historical['arg_bytes']
    local=np.zeros_like(total); control=np.zeros((2,3)); touched=np.zeros(len(ids),bool); counts=np.zeros(2,int)
    for lo,hi,st,prep in plan.plan(len(ids),32768,None,ids[0]):
        assert not prep; windows+=1; st=max(st,lo+1); cut=st-lo-1
        row=ids[lo:hi-1]; tgt=ids[lo+1:hi]
        values=np.asarray(list(new(row,tgt,eos,tok.vocab_size))).T
        replay=np.asarray(list(old(row,tgt,eos,tok.vocab_size)))[:,:3].T
        assert np.allclose(values[:3], replay, rtol=1e-14, atol=0)
        assert np.all((values[:4]>0)&(values[:4]<=1+1e-15))
        assert np.all((values[5]>=0)&(values[5]<=values[4])&(values[4]<=.8))
        measure=values[:6,cut:].copy(); measure[:4]=-np.log2(measure[:4]); replay=-np.log2(replay[:,cut:])
        assert not touched[st:hi].any(); touched[st:hi]=True
        for j,sel in enumerate((arg[st:hi],~arg[st:hi]&(tgt[cut:]!=eos))):
            counts[j]+=sel.sum(); local[j]+=measure[:,sel].sum(axis=1); control[j]+=replay[:,sel].sum(axis=1)
    assert touched[1:].all() and counts.tolist()==[int(arg.sum()),historical['other_targets']]
    maxerr=max(maxerr,float(np.max(abs(local[:,:3]-control))))
    for j,k in enumerate(buckets):
        for i,h in itertools.combinations(range(4),2):
            d=local[j,h]-local[j,i]; wtl[k][f'{names[h]} vs {names[i]}'][0 if d< -1e-9 else 2 if d>1e-9 else 1]+=1
    total+=local; targets+=counts; den += [ab,counts[1]]
out=dict(sessions=len(docs),windows=windows,vocab=tok.vocab_size,source_sha={f:sha(root/f) for f in ('run.py','model.py')},max_abs_session_replay_bits=maxerr,wins_ties_losses=wtl)
assert windows==archive['windows'] and maxerr<1e-6
for j,k in enumerate(buckets):
    sums=total[j]; prev=archive[k]; assert (den[j],targets[j])==(prev['denominator'],prev['targets'])
    assert max(abs(sums[:3]-[prev['bits'][m] for m in names[:3]]))<1e-6
    assert all(wtl[k][m]==v for m,v in archive['wins_ties_losses'][k].items())
    out[k]=dict(denominator=int(den[j]),targets=int(targets[j]),bits=dict(zip(names,sums[:4])),rate=dict(zip(names,sums[:4]/den[j])),history_mass_sum=dict(zip(mass,sums[4:])),mean_history_mass_per_target=dict(zip(mass,sums[4:]/targets[j])))
(root/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
print('Completed matched panel and raw/additive/tilt replay.')
