"""python -I -B blend_check.py /opt/start/arch/inkling_2_mini/model.py"""
import hashlib,importlib.util,json,math,resource,statistics,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));sys.path.append('/task')
from depth_prefix import depth_hidden
from blend_head import blend_head
from nanotb import bpb
p=Path(sys.argv[1]);s=importlib.util.spec_from_file_location('owner',p);M=importlib.util.module_from_spec(s);s.loader.exec_module(M)
torch.set_num_threads(1);torch.manual_seed(55);alpha=.375

def full(h3,h5,w):
    w=w.bfloat16();a=(h3@w.T).float().log_softmax(-1)+math.log1p(-alpha);b=(h5@w.T).float().log_softmax(-1)+math.log(alpha)
    return torch.logaddexp(a,b)

@torch.inference_mode()
def head(arm):
    n,d,v=513,64,32768;a,b=(torch.randn(n,d).bfloat16() for _ in range(2));w=torch.randn(v,d)/math.sqrt(d)
    fn=full if arm=='full' else lambda x,y,z:blend_head(x,y,z,alpha,64)
    fn(a[:8],b[:8],w);base=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;wall=[]
    for _ in range(3):
        t=time.perf_counter();out=fn(a,b,w);wall.append(time.perf_counter()-t)
        if len(wall)<3:del out
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(arm=arm,median_ms=1000*statistics.median(wall),peak_delta_mib=(peak-base)/1024,sha256=hashlib.sha256(out.numpy()).hexdigest())

@torch.inference_mode()
def judge():
    c=dict(M.CONFIG,hidden=64,inter=96,vocab=32768,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=32,sliding_window_size=64)
    net=M.Inkling2Mini(c);net.init_weights(55);net.eval();net.message_queries.normal_();M.EOS_ID=32767
    class Scorer:
        bos_id=None;context=129
        def __init__(self,shared):self.shared=shared
        def logits(self,x):
            cu,mx=M.doc_boundaries(x);ids=x.flatten()
            if self.shared:
                h=depth_hidden(M,net,ids,cu);out=blend_head(h[3],h[5],net.lm_head.weight,alpha,64)
            else:out=full(net.hidden(ids,cu,mx,3),net.hidden(ids,cu,mx,5),net.lm_head.weight)
            return out.view(*x.shape,-1)
    ids=torch.randint(0,32767,(220,)).tolist();ids[47]=32767;bits=[];wall=[]
    for arm in [False,True,True,False]:
        t=time.perf_counter();bits.append(bpb.token_bits(Scorer(arm),ids,'cpu',129));wall.append(time.perf_counter()-t)
    assert all(np.isnan(b[0]) and np.isfinite(b[1:]).all() for b in bits)
    delta=max(np.max(np.abs(b[1:]-bits[0][1:])) for b in bits)
    print(json.dumps(dict(predictions=219,max_bits_delta=delta,seconds=wall)));assert delta==0

if len(sys.argv)>2:print(json.dumps(head(sys.argv[2])))
else:
    hashes=[]
    for arm in ('full','tiled','tiled','full'):
        r=json.loads(subprocess.check_output([sys.executable,'-I','-B',__file__,str(p),arm],text=True));print(json.dumps(r),flush=True);hashes.append(r['sha256'])
    judge();assert len(set(hashes))==1
