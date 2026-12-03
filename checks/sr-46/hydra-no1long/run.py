"""Pinned historical panel/refit; independently score the prespecified paired arms."""
import hashlib, json, os, runpy, sys
from pathlib import Path

root = Path(__file__).resolve().parent
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
cpu = os.sched_getaffinity(0); assert len(cpu)==1 and not cpu & {25,29}
prior = Path('/workspace/hydra-conflictlong46/run.py')
assert sha(prior)=='f4b10e00fd8674ebb086b2d502f56631300cd031483b28f6545ec9f26a6f8964'
base = Path('/workspace/hydra-histlong46/aggregate.json')
assert sha(base)=='3bdebe041be3fb1c72cb0e6cefe7026904465963a796e147b733c9afd0d6bc86'
ref=json.loads(base.read_bytes())
archive=Path('/workspace/hydra-twolong46/countbase.json'); assert sha(archive)=='0d6d00b381cf46ead2e3f0b5dc51ea278c8fca8d1f5ac303b09b43d8a41da529'
env={'__file__':__file__}; exec(prior.read_text().split('\nout=[]\n')[0], env)
np,tok,score,eos,plan,docs=(env[k] for k in ('np','tok','score','eos','bpb','docs'))
scores=runpy.run_path(str(root/'model.py'))['scores']
assert len(docs)==ref['sessions']==24 and tok.vocab_size==ref['vocab']==14592
names=('full','no1'); buckets=('arg','other'); splits=('context2plus','target_support2plus')
out=dict(sessions=24,vocab=tok.vocab_size,tokenizer=env['env']['report']['tokenizer'],core=min(cpu),source_sha={f:sha(root/f) for f in ('run.py','model.py')},reference_sha=sha(base),windows=0)
for key in buckets:
    out[key]=dict(denominator=0,targets=0,bits=dict.fromkeys(names,0.),wtl=[0,0,0],floor={arm:dict(targets=0,bits=0.) for arm in names},split={s:{t:dict(targets=0,delta_bits=0.) for t in ('absent','present')} for s in splits})
for (text,a,c,g,ab), old in zip(docs,json.loads(archive.read_bytes())['docs'],strict=True):
    ids=np.asarray(tok.encode(text)); assert tok.decode(ids.tolist())==text
    offsets=env['decode'](env['types'].SimpleNamespace(detokenize=tok.decode),ids.tolist(),text); assert offsets is not None
    arg=np.logical_and.reduce([score.model_output_mask(text,offsets,s) for s in (a,c,g)])
    assert not arg[0] and not arg[ids==eos].any() and ab==old['arg_bytes']
    touched=np.zeros(len(ids),bool); paired=np.zeros((2,2)); counts=[0,0]
    for lo,hi,st,prep in plan.plan(len(ids),32768,None,ids[0]):
        assert not prep; out['windows']+=1; st=max(st,lo+1)
        assert not touched[st:hi].any(); touched[st:hi]=True
        q,a1,z,q2,a2,z2,ctx=np.asarray(list(scores(ids[lo:hi-1],ids[lo+1:hi],eos,tok.vocab_size)))[st-lo-1:].T
        probs=np.array([q,q2]); assert np.all((probs>0)&(probs<=1+1e-15)); loss=-np.log2(probs); delta=loss[1]-loss[0]
        for j,(key,sel) in enumerate(zip(buckets,(arg[st:hi],~arg[st:hi]&(ids[st:hi]!=eos)))):
            r=out[key]; counts[j]+=int(sel.sum()); paired[j]+=loss[:,sel].sum(axis=1)
            for arm,weight,zero in zip(names,(a1,a2),(z,z2)):
                m=sel&zero.astype(bool); f=r['floor'][arm]; f['targets']+=int(m.sum()); f['bits']+=float(-np.log2(weight[m]).sum())
            for s,present in zip(splits,(ctx.astype(bool),~z2.astype(bool))):
                for t,mask in [('absent',~present),('present',present)]:
                    m=sel&mask; cell=r['split'][s][t]; cell['targets']+=int(m.sum()); cell['delta_bits']+=float(delta[m].sum())
    assert touched[1:].all() and not touched[0] and counts==[int(arg.sum()),old['other_targets']]
    for j,key in enumerate(buckets):
        r=out[key]; r['denominator']+=(ab,counts[1])[j]; r['targets']+=counts[j]
        for arm,b in zip(names,paired[j]): r['bits'][arm]+=b
        d=paired[j,1]-paired[j,0]; r['wtl'][0 if d < -1e-9 else 2 if d > 1e-9 else 1]+=1
assert out['windows']==ref['windows']==50
for key in buckets:
    r=out[key]; den=r['denominator']; assert (den,r['targets'])==(ref[key]['denominator'],ref[key]['targets'])
    r['full_minus_archive_bits']=r['bits']['full']-ref[key]['bits']['capped']; assert abs(r['full_minus_archive_bits'])<1e-6
    r['rates']={k:v/den for k,v in r['bits'].items()}; d=r['bits']['no1']-r['bits']['full']; r['delta_rate']=d/den
    for f in r['floor'].values(): f.update(bits_per_zero_target=f['bits']/f['targets'],full_rate=f['bits']/den)
    for split in r['split'].values():
        assert sum(c['targets'] for c in split.values())==r['targets'] and abs(sum(c['delta_bits'] for c in split.values())-d)<1e-6
        for cell in split.values(): cell['delta_rate']=cell['delta_bits']/den
(root/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
print('Paired scoring and historical reconciliation passed.')
