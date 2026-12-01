"""Native initialized Inkling trunk and head; short overlapping TRAIN windows, CPU only."""
import hashlib,importlib.util,json,math,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));sys.path.append('/task')
from depth_prefix import depth_hidden
from blend_head import blend_head
from nanotb import bpb
p=Path(sys.argv[1]);assert hashlib.sha256(p.read_bytes()).hexdigest()=='e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf'
s=importlib.util.spec_from_file_location('owner',p);M=importlib.util.module_from_spec(s);s.loader.exec_module(M)
tile=int(sys.argv[2]) if len(sys.argv)>2 else 128
assert tile>0
torch.manual_seed(55);torch.set_num_threads(1)
with torch.inference_mode():
    net=M.Inkling2Mini(M.CONFIG);net.init_weights(55);net.eval();net.message_queries.normal_()
    stream=np.memmap('/data/train/tokens.bin',dtype=np.uint32,mode='r');ids=stream[1024:1244].astype('int64').tolist();alpha=.375
    class Scorer:
        bos_id=None;context=129
        def __init__(self,shared):self.shared=shared;self.lengths=[]
        def logits(self,x):
            cu,mx=M.doc_boundaries(x);seq=x.flatten();self.lengths.append(seq.numel());w=net.lm_head.weight
            if self.shared:
                h=depth_hidden(M,net,seq,cu);o=blend_head(h[3],h[5],w,alpha,tile=tile)
            else:
                w=w.bfloat16();a=(net.hidden(seq,cu,mx,3)@w.T).float().log_softmax(-1)+math.log1p(-alpha);b=(net.hidden(seq,cu,mx,5)@w.T).float().log_softmax(-1)+math.log(alpha);o=torch.logaddexp(a,b)
            return o.view(*x.shape,-1)
    bits=[];times=[]
    for shared in (False,True,True,False):
        m=Scorer(shared);t=time.perf_counter();bits.append(bpb.token_bits(m,ids,'cpu',129));times.append(time.perf_counter()-t)
    assert all(np.isnan(b[0]) and np.isfinite(b[1:]).all() for b in bits)
    diff=max(np.max(np.abs(b[1:]-bits[0][1:])) for b in bits);print(json.dumps(dict(seconds=times,max_bit_delta=diff,window_lengths=m.lengths,predictions=len(ids)-1)),flush=True);assert diff==0
