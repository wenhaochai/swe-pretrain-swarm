"""python -I -B check.py /opt/start/arch/inkling_2_mini/model.py"""
import hashlib,importlib.util,json,statistics,sys,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));from depth_prefix import depth_hidden
p=Path(sys.argv[1]);assert hashlib.sha256(p.read_bytes()).hexdigest()=='e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf'
s=importlib.util.spec_from_file_location('owner',p);M=importlib.util.module_from_spec(s);s.loader.exec_module(M)
torch.manual_seed(55);torch.set_num_threads(1)
with torch.inference_mode():
    c=dict(M.CONFIG,hidden=64,inter=96,vocab=32768,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=32,sliding_window_size=64)
    net=M.Inkling2Mini(c);net.init_weights(55);net.eval();net.message_queries.normal_();M.EOS_ID=32767
    x=torch.randint(0,32767,(1,129));x[:,47]=32767;z=x.clone();z[:,80:]=(z[:,80:]+17)%32767
    def run(arm,ids):
        cu,mx=M.doc_boundaries(ids);seq=ids.flatten()
        ds=(5,) if arm=='p5' else (3,5)
        hs=depth_hidden(M,net,seq,cu,ds) if arm=='shared' else {d:net.hidden(seq,cu,mx,d) for d in ds}
        # Include each head projection, with one common BF16 weight conversion per arm.
        w=net.lm_head.weight.bfloat16();return {d:(h@w.T).float() for d,h in hs.items()}
    g=run('separate',x);prefix=run('shared',z);replayed=run('shared',x)
    for d in g:
        assert torch.isfinite(g[d]).all() and torch.equal(replayed[d],g[d]) and torch.equal(g[d][:80],prefix[d][:80]) and not torch.equal(g[d][80:],prefix[d][80:])
    assert not torch.equal(g[3],g[5]);times={k:[] for k in ['p5','separate','shared']}
    for arm in list(times)+list(times)[::-1]+list(times)+list(times)[::-1]:
        t=time.perf_counter();v=run(arm,x);times[arm].append(time.perf_counter()-t)
        assert all(torch.equal(a,g[d]) for d,a in v.items());del v
    print(json.dumps(dict(shape=list(g[3].shape),median_ms={k:1000*statistics.median(v) for k,v in times.items()},times=times)))
