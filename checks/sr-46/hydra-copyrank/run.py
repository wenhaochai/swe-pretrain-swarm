"""Rebuild the pinned train-only tokenizer and benchmark paired exact lookups on judge-shaped rows."""
import ast,hashlib,json,sys,time
from pathlib import Path
root=Path(__file__).resolve().parent; h=lambda b:hashlib.sha256(b).hexdigest()
p=Path('/workspace/hydra-copyspan46/run.py');assert h(p.read_bytes())=='7be39de184b930378ab65f9ee37b28b54424dd28a8932ab67fd916a2721294b2'
exec(compile(p.read_text().split('summary=dict(')[0],str(p),'exec')); exec((root/'rank.py').read_text()); mpath=Path('/workspace/inkling2-sysmacro-copy46/model.py'); assert h(mpath.read_bytes())=='79fb0e4cda39bed91ffe3d1aec626fb5f33a7ce189dba1641199bcad83e84a13'
mast=ast.parse(mpath.read_text());mast.body=[x for x in mast.body if getattr(x,'name',None)=='_copy_candidates'];exec(compile(mast,str(mpath),'exec'))
refs=json.loads(Path('/workspace/hydra-copyspan46/results.json').read_bytes());assert refs['tokenizer']==report['tokenizer'];rows=[];refs_count=[0,0];order_rng=np.random.default_rng(469);timing=[]
for ix,(_,text) in enumerate(ev):
    ids=np.asarray(tok.encode(text)); assert tok.decode(ids.tolist())==text
    off=decode_offsets(types.SimpleNamespace(detokenize=tok.decode),ids.tolist(),text);a=score.assistant_spans(text);c=score.tool_call_spans(text,a);g=score.tool_args_spans(text,c); am=np.logical_and.reduce([score.model_output_mask(text,off,s) for s in (a,c,g)])
    hist=[0,0]; ref=refs['docs'][ix]; assert len(ids)==prev['docs'][ix]['after']['tokens'];assert ref['targets']==int(am.sum())
    for lo,hi,st,prep in bpb.plan(len(ids),32768,None,ids[0]):
        assert not prep; seq=ids[lo:hi]; old=_copy_candidates(seq,eos);new=ranked(seq,eos); assert np.array_equal(old,new) and np.array_equal(new,lookup(seq,eos)[0]); jj=np.arange(max(st,lo+1),hi);sel=am[jj];choices=new[jj-lo-1][sel];hist[0]+=int((choices>=0).sum());hist[1]+=int((choices==ids[jj][sel]).sum());rows.append(seq)
    expect=ref['by_order']['32768-arg'];assert hist==[sum(expect[k][0] for k in ('2','4','8')),sum(v[1] for v in expect.values())];refs_count=[a+b for a,b in zip(refs_count,hist)]
for rep in range(9):
    times={'sort':[0.,0.],'rank':[0.,0.]}
    for ix in order_rng.permutation(len(rows)):
        row=rows[ix]; flip=order_rng.integers(2);out_a=None
        for name,fn in ([('sort',_copy_candidates),('rank',ranked)] if not flip else [('rank',ranked),('sort',_copy_candidates)]):
            cpu=time.thread_time_ns();wall=time.perf_counter_ns();res=fn(row,eos);times[name][1]+=(time.perf_counter_ns()-wall)*1e-6;times[name][0]+=(time.thread_time_ns()-cpu)*1e-6
            if out_a is not None:assert np.array_equal(out_a,res)
            out_a=res
    timing.append(times)
r=dict(run_sha=h(Path(__file__).read_bytes()),rank_sha=h((root/'rank.py').read_bytes()),panels=len(ev),rows=len(rows),positions=sum(map(len,rows)),refs_count=refs_count,paired_ms=timing)
write('results.json',r);print('windows',len(rows),'positions',r['positions'],'active and correct arg picks',refs_count,'median total [cpu,wall] ms per 24 windows',{k:np.median([t[k] for t in timing],axis=0).tolist() for k in ('sort','rank')})
