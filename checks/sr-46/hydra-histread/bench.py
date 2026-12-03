"""Compare generation of sparse log-odds only; no accelerator or neural logits timed."""
import hashlib,json,pathlib,runpy,time
import numpy as np
root=pathlib.Path(__file__).resolve().parent; sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest(); p=pathlib.Path('/workspace/hydra-copyspan46/run.py')
assert sha(p)=='7be39de184b930378ab65f9ee37b28b54424dd28a8932ab67fd916a2721294b2'
env={'__file__':__file__};exec(compile(p.read_text().split('summary=dict(')[0],str(p),'exec'),env); tok,eos=env['tok'],env['eos']; rows=[]
for _,txt in env['ev']:
    ids=np.array(tok.encode(txt));assert tok.decode(ids.tolist())==txt
    for lo,hi,st,prep in env['bpb'].plan(len(ids),32768,None,ids[0]):
        assert not prep;rows.append(ids[lo:hi])
assert len(rows)==24 and sum(map(len,rows))==627789
P=runpy.run_path(str(root/'rank_parity.py')); ref=P['ref'];fast=P['fast'];flat=P['flat'];count=[];stats=[]
for j,row in enumerate(rows):
    a,b=flat((i[k],t,z) for i,k,t,z in ref['blocks'](row,eos));c,d=flat(fast['tiles'](row,eos));assert np.array_equal(a,c) and np.allclose(b,d,atol=3e-6,rtol=0);cnt=np.unique(a>>16,return_counts=True)[1]; count.append([len(row),len(a),len(cnt),int(cnt.max())]); del a,b,c,d
print('Matched both implementations on all logits support and all bonus odds,',sum(v[1] for v in count),'updates',flush=True)
rng=np.random.default_rng(9341)
for rep in range(3):
    times={k:np.zeros(2) for k in ('online','ranked')}; calls={k:0 for k in times}
    for j in rng.permutation(len(rows)):
        row=rows[j]
        for name in rng.permutation(list(times)):
            clock=time.perf_counter_ns();cpu=time.thread_time_ns();n=0
            for payload in (ref['blocks'](row,eos) if name=='online' else fast['tiles'](row,eos)):
                n+=len(payload[-1]);calls[name]+=1
            times[name]+=[(time.thread_time_ns()-cpu)*1e-6,(time.perf_counter_ns()-clock)*1e-6];assert n==count[j][1]
    stats.append({k:dict(cpu_ms=v[0],wall_ms=v[1],batches=calls[k]) for k,v in times.items()}); print(rep,stats[-1],flush=True)
(root/'bench.json').write_text(json.dumps(dict(sha={k:sha(root/k) for k in ('bench.py','readout.py','ranked.py','rank_parity.py')},rows=count,paired=stats),allow_nan=False,indent=2)+'\n')
