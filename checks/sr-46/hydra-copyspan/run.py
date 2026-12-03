"""Measure window-local copy opportunity at 1K and 32K on the same whole train trajectories."""
from pathlib import Path
import hashlib,json,sys
root=Path(__file__).resolve().parent; src=Path('/workspace/sysmacro-window46'); copy=Path('/workspace/hydra-causalcopy46'); sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha((src/'run.py').read_bytes())=='c41f378c50205ebed09992f7053c0b9638d02ef86cb00b77d7f25e50221a5a7b'
assert sha((src/'plan.json').read_bytes())=='5144218b2f641f08e2c93c06b438091712f0bf1205fe2e0985f461f0b5d0d653'
assert sha((copy/'lookup.py').read_bytes())=='bd061f536f1665c2c7818b350e315304129aae9eacfd69dc97c3d98c03285eb1'
# Refit job-5 tokenizer from scratch, same disjoint whole-repository train split. No inherited output writes.
setup=(src/'run.py').read_text().split('plain=CopyTikTok(')[0].replace("(out/'plan.json')", "(src/'plan.json')").replace("write('progress.json',report);",'');exec(compile(setup,str(src/'run.py'),'exec'))
exec(compile((copy/'lookup.py').read_bytes(),str(copy/'lookup.py'),'exec'))
prev=json.loads((src/'results.json').read_bytes());assert prev['tokenizer']==report['tokenizer'] and prev['sources']==report['sources']
summary=dict(sha256=sha(Path(__file__).read_bytes()),parent_sha=prev['script_sha256'],tokenizer=report['tokenizer'],docs=[])
for (_,text),ref in zip(ev,prev['docs'],strict=True):
    a=score.assistant_spans(text);c=score.tool_call_spans(text,a);g=score.tool_args_spans(text,c); ids=tok.encode(text); assert tok.decode(ids)==text
    off=decode_offsets(types.SimpleNamespace(detokenize=tok.decode),ids,text);assert off is not None
    mask=np.logical_and.reduce([score.model_output_mask(text,off,s) for s in (a,c,g)]);ids=np.asarray(ids); n=len(ids);assert not mask[0]
    rec=dict(arg_bytes=score.span_bytes(text,g),targets=int(mask.sum()),work={},by_order={},paired={}); assert rec['arg_bytes']==ref['arg_bytes'] and rec['targets']==ref['arg_targets']
    hits={}
    for L in (1024,32768):
        cand=np.full(n,-1);order=np.zeros(n,'i8');touched=np.zeros(n,'?');nf=0
        for lo,hi,st,prep in bpb.plan(n,L,None,ids[0]):
            assert not prep;st=max(st,lo+1);nf+=hi-lo; raw,k=lookup(ids[lo:hi-1],eos);cut=st-lo-1; cand[st:hi]=raw[cut:];order[st:hi]=k[cut:];assert not touched[st:hi].any();touched[st:hi]=True
        assert touched[1:].all() and not touched[0] and np.array_equal(order>0,cand>=0)
        rec['work'][str(L)]=nf
        if L==32768:assert nf==ref['after']['forward_positions'] and n==ref['after']['tokens']
        hits[L]=(cand==ids)&(cand>=0)
        for name,subset in [('arg',mask),('other',~mask & touched & (ids!=eos))]:
            groups={}
            for k in (0,2,4,8):
                m=subset & (order==k);groups[k]=[int(m.sum()),int((m & hits[L]).sum()),int((m & (cand>=0) & ((cand+1)%pad==ids)).sum())]
            rec['by_order'][f'{L}-{name}']=groups
    for name,sel in [('arg',mask),('other',~mask & touched & (ids!=eos))]:
        rec['paired'][name]=[int((sel & x).sum()) for x in (~hits[1024]&hits[32768],hits[1024]&~hits[32768])]
    summary['docs'].append(rec)
assert len(summary['docs'])==12; summary['seconds']=time.monotonic()-start;write('results.json',summary);print('12 complete; tokenizer and 32K window work replayed',flush=True)
