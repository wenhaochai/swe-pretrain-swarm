"""python -I -B score_check.py /opt/start/arch/inkling_2_mini/model.py"""
import hashlib,importlib.util,json,resource,statistics,subprocess,sys,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from score_mix import message_attn_res_all as tiled
from ordered_mix import message_attn_res_all as ordered
s=importlib.util.spec_from_file_location('ref',sys.argv[1]); M=importlib.util.module_from_spec(s); s.loader.exec_module(M)
torch.set_num_threads(1)
ops={'reference':M.message_attn_res_all,'ordered':ordered,'tiled':tiled}

@torch.inference_mode()
def case(fn,n,k,d):
    torch.manual_seed(55)
    states=[torch.randn(n,d).bfloat16() for _ in range(k)]
    query=torch.randn(6,4,d)
    return fn(states[:-1],states[-1],query,1e-6)

if len(sys.argv)>2:
    name=sys.argv[2]; n=int(sys.argv[3]);fn=ops[name]
    case(fn,128,2,512)
    with torch.inference_mode():
        torch.manual_seed(55); a,b=(torch.randn(n,512).bfloat16() for _ in range(2)); q=torch.randn(6,4,512)
        baseline=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss; times=[]
        for _ in range(3):
            t=time.perf_counter();y=fn([a],b,q,1e-6);times.append(time.perf_counter()-t)
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if len(times)<3:del y
        # Hash contiguous physical rows without allocating a transposed result copy.
        digest=hashlib.sha256(y.reshape(24,n,512).transpose(0,1).view(torch.uint16).numpy()).hexdigest()
        print(json.dumps(dict(name=name,n=n,ms=1000*statistics.median(times),rss_delta_mib=(peak-baseline)/1024,sha256=digest)))
else:
    for n in (1,255,256,257,513):
        for k in (1,2,3,5):
            ref=case(ops['reference'],n,k,64);out=case(tiled,n,k,64)
            assert ref.stride()==out.stride() and torch.equal(ref,out),(n,k)
    for order in [list(ops),list(reversed(ops))]:
        hashes=[]
        for name in order:
            cmd=[sys.executable,'-I','-B',__file__,sys.argv[1],name,'4097']
            row=json.loads(subprocess.check_output(cmd,text=True));print(json.dumps(row),flush=True);hashes.append(row['sha256'])
        assert len(set(hashes))==1
