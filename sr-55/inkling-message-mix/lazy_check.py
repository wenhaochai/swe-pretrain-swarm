"""python -I -B lazy_check.py /opt/start/arch/inkling_2_mini/model.py"""
import hashlib,importlib.util,json,resource,statistics,subprocess,sys,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from score_mix import message_attn_res_all as tiled
from lazy_score_mix import message_attn_res_all as lazy
s=importlib.util.spec_from_file_location('owner',sys.argv[1]);M=importlib.util.module_from_spec(s);s.loader.exec_module(M)
ref=M.message_attn_res_all;ops={'reference':ref,'tiled':tiled,'lazy':lazy};torch.set_num_threads(1);torch.manual_seed(55)

@torch.inference_mode()
def bench(name,n=4097):
    d=512
    a,b=(torch.randn(n,d).bfloat16() for _ in range(2));q=torch.randn(6,4,d);op=ops[name]
    op([a[:32]],b[:32],q,1e-6)[0];base=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    times=[]
    for _ in range(3):
        t=time.perf_counter();z=op([a],b,q,1e-6)
        for li in range(6):
            y=z[li].unbind(0)
        del y,z
        times.append(time.perf_counter()-t)
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    z=op([a],b,q,1e-6);digest=hashlib.sha256()
    for i in range(6):digest.update(z[i].contiguous().view(torch.uint16).numpy())
    return dict(name=name,ms=1000*statistics.median(times),rss_delta_mib=(peak-base)/1024,sha256=digest.hexdigest())

@torch.inference_mode()
def scorer():
    c=dict(M.CONFIG,hidden=64,vocab=512,inter=96,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=32,sliding_window_size=64)
    net=M.Inkling2Mini(c);net.init_weights(55);net.eval();net.message_queries.normal_()
    obj=M._M(net,None,torch.device('cpu'),c['seq_len']);ids=torch.randint(0,511,(1,513));M.EOS_ID=511;ids[:,247]=511
    gold=obj.logits(ids);times={k:[] for k in ops}
    for arm in list(ops)+list(ops)[::-1]+list(ops)+list(ops)[::-1]:
        M.message_attn_res_all=ops[arm];t=time.perf_counter();y=obj.logits(ids);times[arm].append(time.perf_counter()-t);assert torch.isfinite(y).all() and torch.equal(y,gold)
    print(json.dumps(dict(logits=gold.numel(),scorer_ms={k:1000*statistics.median(v) for k,v in times.items()})),flush=True)

if len(sys.argv)>2 and sys.argv[2] in ops:
    print(json.dumps(bench(sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else 4097)))
else:
    full=sys.argv[2:]==['--full-context']
    assert full or len(sys.argv)==2
    names=['tiled','lazy'] if full else list(ops)
    hashes=[]
    for k in names+names[::-1]:
        row=json.loads(subprocess.check_output([sys.executable,'-I','-B',__file__,sys.argv[1],k,str(32768 if full else 4097)],text=True));hashes.append(row['sha256']);print(json.dumps(row),flush=True)
    assert len(set(hashes))==1
    if not full:scorer()
