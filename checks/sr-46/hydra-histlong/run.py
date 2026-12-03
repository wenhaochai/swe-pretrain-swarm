"""Train-only whole-panel replay. Only cross-session aggregates leave memory."""
from pathlib import Path
import hashlib, itertools, json, os, runpy, sys

root = Path(__file__).resolve().parent
old = Path('/workspace/hydra-twolong46')
prior = Path('/workspace/hydra-conflictlong46/run.py')
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
cpu = os.sched_getaffinity(0)
assert len(cpu)==1 and not cpu & {25,29}, 'pin to one eligible core before starting'
assert sha(prior)=='f4b10e00fd8674ebb086b2d502f56631300cd031483b28f6545ec9f26a6f8964'
assert sha(old/'countbase.json')=='0d6d00b381cf46ead2e3f0b5dc51ea278c8fca8d1f5ac303b09b43d8a41da529'
ref=json.loads((old/'countbase.json').read_bytes()); assert ref['source_sha']==sha(old/'countbase.py') and ref['base_sha']==sha(old/'base.py')
assert sha(old/'run.py')=='ae20424a578270390fa440f604ef6bec015f331c5a9f4b259260c4af80d1cfc1'
# Execute only the fingerprinted historical selection and in-memory tokenizer refit.
env={'__file__':__file__}; exec(prior.read_text().split('\nout=[]\n')[0],env)
np,tok,score,eos,plan,docs=(env[k] for k in ('np','tok','score','eos','bpb','docs'))
witness = runpy.run_path(str(old/'run.py'))['witnesses']; scores=runpy.run_path(str(root/'model.py'))['scores']
assert tok.vocab_size==ref['vocab'] and len(docs)==len(ref['docs'])==24
names=('unigram','uncapped','capped','latest'); buckets=('arg','other'); windows=0
bits=np.zeros((2,4)); stats=np.zeros((2,9)); wins={}; replay_max=0.
for (text,a,c,g,ab), historical in zip(docs,ref['docs'],strict=True):
    ids=np.asarray(tok.encode(text)); assert tok.decode(ids.tolist())==text
    off=env['decode'](env['types'].SimpleNamespace(detokenize=tok.decode),ids.tolist(),text); assert off is not None
    arg=np.logical_and.reduce([score.model_output_mask(text,off,s) for s in (a,c,g)])
    assert not arg[0] and not arg[ids==eos].any() and ab==historical['arg_bytes']
    local=np.zeros_like(bits); touched=np.zeros(len(ids),bool); other_n=0
    for lo,hi,st,prep in plan.plan(len(ids),32768,None,ids[0]):
        assert not prep; windows+=1; st=max(st,lo+1); cut=st-lo-1
        row=ids[lo:hi-1]; tgt=ids[lo+1:hi]
        p,q,cap,A,B,active=np.asarray(list(scores(row,tgt,eos,tok.vocab_size)))[cut:].T
        active=active.astype(bool); newest, older, _=np.asarray(list(witness(row,eos)))[cut:].T
        mass=np.where(newest<0,0.,np.where((older>=0)&(older!=newest),.2,.8))
        tgt=tgt[cut:]; probs=np.array([p,q,cap,(1-mass)*p+mass*(tgt==newest)])
        assert np.all((probs>0)&(probs<=1+1e-15)); loss=-np.log2(probs); delta=loss[2]-loss[1]
        assert not touched[st:hi].any(); touched[st:hi]=True
        for j,sel in enumerate((arg[st:hi],~arg[st:hi]&(tgt!=eos))):
            local[j]+=loss[:,sel].sum(axis=1); zero=sel&active&(B==0); pos=sel&active&(B>0)
            stats[j]+=[0,sel.sum(),(sel&active).sum(),zero.sum(),pos.sum(),delta[zero].sum(),delta[pos].sum(),(-np.log2(A[zero])).sum(),(-np.log2(.2))*zero.sum()]
            if j==1: other_n+=int(sel.sum())
    assert touched[1:].all() and other_n==historical['other_targets']; stats[:,0]+=[ab,other_n]
    for j,bucket in enumerate(buckets):
        archive=historical['bits'][j]; err=np.abs(local[j,[0,1,3]]-[archive[0][0],archive[1][0],archive[0][1]])
        replay_max=max(replay_max,float(err.max())); assert err.max()<1e-6
        for m,n in itertools.combinations(range(4),2):
            # Wins/ties/losses from second model's perspective; tie tolerance in total bits.
            d=local[j,n]-local[j,m]; rec=wins.setdefault(bucket,{}).setdefault(f'{names[n]} vs {names[m]}',[0,0,0]); rec[0 if d < -1e-9 else 2 if d > 1e-9 else 1]+=1
    bits+=local
out=dict(sessions=len(docs),windows=windows,vocab=tok.vocab_size,source_sha={f:sha(root/f) for f in ('model.py','run.py')},max_abs_replay_error_bits=replay_max,wins_ties_losses=wins)
for j,bucket in enumerate(buckets):
    den,n,active,zero,pos,dz,dp,fu,fc=stats[j]; assert zero+pos==active and abs((bits[j,2]-bits[j,1])-(dz+dp))<1e-6
    out[bucket]=dict(denominator=int(den),targets=int(n),active=int(active),zero_B=int(zero),positive_B=int(pos),bits=dict(zip(names,bits[j])),rate=dict(zip(names,bits[j]/den)),active_zero_delta_bits=dz,active_positive_delta_bits=dp,active_zero_floor_bits=dict(uncapped=fu,capped=fc))
(root/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
print('Completed historical replay and cap decomposition.')
