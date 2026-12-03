"""A causal two-observation confidence tag; run with python3 -IB."""
from pathlib import Path
import hashlib, json, sys, math
ROOT = Path(__file__).resolve().parent
PARENT = Path('/workspace/hydra-copyspan46')
GROUPS = ('inactive','first','agree','conflict')

def choices(row, eos):
    """Yield (candidate, order, confidence) for the unseen token after each input."""
    seen = {}; tail = ()
    for x in map(int,row):
        if x == eos:
            seen.clear(); tail = (); yield -1,0,0; continue
        for k in (2,4,8):
            if len(tail) >= k:
                key = tail[-k:]; last = seen.get(key)
                seen[key] = (x, last[0] if last else None)
        tail = (tail + (x,))[-8:]
        for k in (8,4,2):
            if len(tail) >= k and (pair := seen.get(tail[-k:])) is not None:
                last, older = pair
                yield last,k,1 if older is None else 2 if last == older else 3
                break
        else: yield -1,0,0

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
    assert digest(PARENT/'run.py') == '7be39de184b930378ab65f9ee37b28b54424dd28a8932ab67fd916a2721294b2'
    assert digest(PARENT/'results.json') == '1fa40fea6a0596e73330bea06937bd69770a653ee8e4f399ff270d365022be54'
    # Verbatim pinned setup through tokenizer and source parity; inherited writes disabled there.
    env = {'__file__':__file__}; exec((PARENT/'run.py').read_text().split('summary=dict(')[0],env)
    tok, ev, score, np, decode, types, planmod, eos, pad = (env[k] for k in ('tok','ev','score','np','decode_offsets','types','bpb','eos','pad'))
    prior = json.loads((PARENT/'results.json').read_bytes()); assert len(ev)==len(prior['docs'])==12
    pooled = {b:{g:[0,0] for g in GROUPS} for b in ('arg','other')}; nbytes=0
    for (_,text),ref,ref0 in zip(ev,prior['docs'],env['prev']['docs'],strict=True):
        a=score.assistant_spans(text); c=score.tool_call_spans(text,a); g=score.tool_args_spans(text,c)
        ids=tok.encode(text); assert tok.decode(ids)==text
        off=decode(types.SimpleNamespace(detokenize=tok.decode),ids,text); assert off is not None
        mask=np.logical_and.reduce([score.model_output_mask(text,off,s) for s in (a,c,g)])
        ids=np.asarray(ids); n=len(ids); ab=score.span_bytes(text,g); nbytes+=ab
        assert ab==ref['arg_bytes'] and mask.sum()==ref['targets'] and not mask[0] and not mask[ids==eos].any()
        cand=np.full(n,-1); order=np.zeros(n,int); conf=np.zeros(n,int); touched=np.zeros(n,bool); work=0
        for i,(lo,hi,st,prep) in enumerate(planmod.plan(n,32768,None,ids[0])):
            assert not prep and lo==16384*i and hi==min(n,lo+32768) and st==(0 if i==0 else lo+16384)
            st=max(st,lo+1); row=ids[lo:hi-1]; work+=hi-lo
            vals=np.asarray(list(choices(row,eos))); old,k=env['lookup'](row,eos)
            assert np.array_equal(old,vals[:,0]) and np.array_equal(k,vals[:,1])
            cand[st:hi],order[st:hi],conf[st:hi]=vals[st-lo-1:].T
            assert not touched[st:hi].any(); touched[st:hi]=True
        assert touched[1:].all() and not touched[0] and np.array_equal(conf>0,cand>=0)
        assert work==ref['work']['32768']==ref0['after']['forward_positions'] and n==ref0['after']['tokens']
        for b,subset in [('arg',mask),('other',~mask & touched & (ids!=eos))]:
            hit=cand==ids
            for k in (0,2,4,8):
                m=subset & (order==k); rot=(cand>=0)&((cand+1)%pad==ids)
                assert [m.sum(),(m&hit).sum(),(m&rot).sum()]==ref['by_order']['32768-'+b][str(k)]
            for i,gname in enumerate(GROUPS):
                m=subset & (conf==i); cell=pooled[b][gname]; cell[0]+=int(m.sum()); cell[1]+=int((m&hit).sum())
    result=dict(sessions=len(ev),tokenizer=env['report']['tokenizer'],source_sha256=digest(Path(__file__)),arg_bytes=nbytes,buckets={})
    for b,groups in pooled.items():
        n=sum(x for x,h in groups.values()); den=nbytes if b=='arg' else n; cells={}
        for g,(x,h) in groups.items():
            active=x if g!='inactive' else 0; w=.8 if g=='agree' else .2
            cells[g]=dict(targets=x,active=active,hits=h,coverage=active/n,
                constant_wrong_floor=(active-h)*-math.log2(1-.8)/den,gate_wrong_floor=(active-h)*-math.log2(1-w)/den,
                correct_downweighted=h if g in ('first','conflict') else 0)
        result['buckets'][b]=dict(denominator=den,targets=n,groups=cells)
    env['write']('results.json',result)

if __name__=='__main__': main()
