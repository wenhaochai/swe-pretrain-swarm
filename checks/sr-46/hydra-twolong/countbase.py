"""Full 32K probabilities on the earlier 24-session panel, two fixed count bases, no LM fit."""
from pathlib import Path
import hashlib,json,math,runpy,sys
import numpy as np
root=Path(__file__).resolve().parent; prior=Path('/workspace/hydra-conflictlong46');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sys.flags.isolated and sha(prior/'run.py')=='f4b10e00fd8674ebb086b2d502f56631300cd031483b28f6545ec9f26a6f8964'
ref=json.loads((root/'counts.json').read_bytes()); assert ref['source_sha']==sha(root/'run.py')
base=runpy.run_path(str(root/'base.py')); witness=runpy.run_path(str(root/'run.py'))['witnesses']
env={'__file__':__file__};exec((prior/'run.py').read_text().split('\nout=[]\n')[0],env)
docs,tok,score,eos,bpb=[env[k] for k in ('docs','tok','score','eos','bpb')]; vocab=tok.vocab_size; outputs=[]
for (text,a,c,g,ab), rec in zip(docs,ref['docs'],strict=True):
    ids=np.asarray(tok.encode(text));off=env['decode'](env['types'].SimpleNamespace(detokenize=tok.decode),ids.tolist(),text);assert off is not None
    arg=np.logical_and.reduce([score.model_output_mask(text,off,s) for s in (a,c,g)]); sums=np.zeros((2,2,6)); count=np.zeros((2,3),int); touched=np.zeros(len(ids),bool)
    for lo,hi,st,prepend in bpb.plan(len(ids),32768,None,ids[0]):
        assert not prepend; st=max(st,lo+1); row=ids[lo:hi-1]; tgt=ids[lo+1:hi]; cut=st-lo-1
        prob=np.asarray(list(base['scores'](row,tgt,eos,vocab)))[cut:]; assert np.isfinite(prob).all() and prob.min()>0 and prob.max()<=1
        newest,older,k=np.asarray(list(witness(row,eos)))[cut:].T; tgt=tgt[cut:]; conflict=(older>=0)&(older!=newest); assert not touched[st:hi].any(); touched[st:hi]=True
        for j,sel in enumerate((arg[st:hi],~arg[st:hi] & (tgt!=eos))):
            for typ,m in enumerate((newest==tgt, older==tgt, (newest!=tgt)&(older!=tgt))):count[j,typ]+=(sel&conflict&m).sum()
            active=newest>=0; mass=np.where(active,np.where(conflict,.2,.8),0.); latest=newest==tgt; old=older==tgt
            for idx,p in enumerate(prob.T):
                original=(1-mass)*p + mass*latest
                split=(1-mass)*p + np.where(conflict,.1*latest+.1*old,mass*latest)
                assert (original>0).all() and (split>0).all(); delta=np.log2(original)-np.log2(split)
                for t,value in enumerate((-np.log2(p),-np.log2(original),-np.log2(split),np.where(conflict&latest,delta,0),np.where(conflict&old,delta,0),np.where(conflict&~old&~latest,delta,0))):sums[j,idx,t]+=value[sel].sum()
    assert touched[1:].all() and ab==rec['arg_bytes'] and (count==np.array([rec['arg'],rec['other']])).all() and (~arg[1:] & (ids[1:]!=eos)).sum()==rec['other_targets']
    outputs.append(dict(arg_bytes=ab,other_targets=rec['other_targets'],bits=sums.tolist()))
(root/'countbase.json').write_text(json.dumps(dict(source_sha=sha(Path(__file__)),base_sha=sha(root/'base.py'),vocab=vocab,docs=outputs),allow_nan=False,indent=2)+'\n');print('Two causal count bases evaluated on all 24 sessions, both buckets.')
