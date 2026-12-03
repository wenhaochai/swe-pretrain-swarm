"""Exact oracle-base floor: a hypothetical base that assigns 1 to each realized target."""
import hashlib,json,math,os,runpy,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();prior=Path('/workspace/hydra-conflictlong46/run.py');mod=Path('/workspace/hydra-no1long46/model.py');ref=json.loads(Path('/workspace/hydra-no1long46/aggregate.json').read_bytes());assert sha(prior)=='f4b10e00fd8674ebb086b2d502f56631300cd031483b28f6545ec9f26a6f8964' and sha(mod)==ref['source_sha']['model.py'];env={'__file__':__file__};exec(prior.read_text().split('\nout=[]\n')[0],env);tok,score,eos,plan,docs=[env[k] for k in ('tok','score','eos','bpb','docs')]; assert sys.flags.isolated and not sys.flags.optimize
scores=runpy.run_path(str(mod))['scores']; cells=[]
for text,a,c,g,ab in docs:
    ids=np.asarray(tok.encode(text));assert tok.decode(ids.tolist())==text;off=env['decode'](env['types'].SimpleNamespace(detokenize=tok.decode),ids.tolist(),text);assert off is not None
    arg=np.logical_and.reduce([score.model_output_mask(text,off,s) for s in (a,c,g)]); totals=np.zeros((2,2,3)); den=[ab,0]; touched=np.zeros(len(ids),bool)
    for lo,hi,st,prep in plan.plan(len(ids),32768,None,ids[0]):
        assert not prep;st=max(st,lo+1);seq=ids[lo:hi-1];tgt=ids[lo+1:hi];cut=st-lo-1
        # Replay the raw unigram probability to subtract its weighted contribution from q.
        count={}; n=0; ps=[]
        for x,y in zip(seq,tgt):
            if x==eos:count.clear();n=0
            else:count[x]=count.get(x,0)+1;n+=1
            ps.append((count.get(y,0)+1/tok.vocab_size)/(n+1))
        p=np.asarray(ps)[cut:]; full,A,zero,no1,A2,zero2,_=np.asarray(list(scores(seq,tgt,eos,tok.vocab_size)))[cut:].T
        assert not touched[st:hi].any();touched[st:hi]=True
        sel2=~arg[st:hi]&(tgt[cut:]!=eos);den[1]+=int(sel2.sum())
        for k,(q,w,absent) in enumerate(((full,A,zero),(no1,A2,zero2))):
            # q(p) = w*p + H, where H is independent of the neural predictor.
            H=q-w*p;assert (H>=-1e-14).all() and np.max(np.abs(H[absent.astype(bool)]),initial=0)<1e-14
            best=q+w*(1-p);assert (best>=.2-1e-14).all() and (best<=1+1e-14).all();bits=-np.log2(np.minimum(best,1)); hits=~absent.astype(bool)
            for j,m in enumerate((arg[st:hi],sel2)):
                totals[j,k]+=[bits[m&~hits].sum(),bits[m&hits].sum(),(-np.log2(q[m])).sum()]
    assert touched[1:].all() and not touched[0];cells.append(dict(den=den,bits=totals.tolist()))
(root/'floor.json').write_text(json.dumps(dict(source_sha=sha(Path(__file__)),model_sha=sha(mod),docs=cells),allow_nan=False,indent=2)+'\n');print('Measured both oracle-base floors on all complete sessions.')
