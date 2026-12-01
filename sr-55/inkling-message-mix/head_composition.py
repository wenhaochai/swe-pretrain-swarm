"""python -I -B head_composition.py OWNER_MODEL_PY SR53_SCORE_HEAD_PY"""
import hashlib,importlib.util,json,resource,statistics,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));sys.path.append('/task')
from nanotb import bpb
from score_mix import message_attn_res_all as tiled

def module(name,path,digest):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

@torch.inference_mode()
def measure(arm):
    M=module('owner',sys.argv[1],'e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf')
    peer=module('peer',sys.argv[2],'0b69ce275dd281f2ecb0aa221413425dd0cb91a77b59732811c0c4a233f30c39')
    class Compact(M._M):
        def logits(self,ids):
            b,t=ids.shape;assert t<=self.context
            cu,mx=M.doc_boundaries(ids);h=self.model.hidden(ids.flatten(),cu,mx,num_passes=self.num_passes)
            return peer.score_head(h,self.model.lm_head.weight).view(b,t,-1)
    torch.set_num_threads(1);torch.manual_seed(55)
    cfg=dict(M.CONFIG,hidden=64,inter=96,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=32,sliding_window_size=64)
    net=M.Inkling2Mini(cfg);net.init_weights(55);net.eval();net.message_queries.normal_()
    if arm.startswith('tiled'):M.message_attn_res_all=tiled
    scorer=(Compact if arm.endswith('compact') else M._M)(net,None,torch.device('cpu'),cfg['seq_len'])
    tokens=np.memmap('/data/train/tokens.bin',dtype='uint32',mode='r');rng=np.random.default_rng(55);n=385
    first=int(rng.integers(len(tokens)-n+1));ids=tokens[first:first+n].astype('int64')
    scorer.logits(torch.tensor(ids[:16])[None]);times=[];hashes=[]
    for _ in range(3):
        t=time.perf_counter();bits=bpb.token_bits(scorer,ids,'cpu',max_window=257);times.append(time.perf_counter()-t)
        assert np.isnan(bits[0]) and np.isfinite(bits[1:]).all();hashes.append(hashlib.sha256(bits.tobytes()).hexdigest())
    assert len(set(hashes))==1
    return dict(arm=arm,ms=1000*statistics.median(times),peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,bits_sha256=hashes[0])

if len(sys.argv)==4:
    print(json.dumps(measure(sys.argv[3])))
else:
    hashes=[];arms=['reference-original','tiled-original','reference-compact','tiled-compact']
    for arm in arms+arms[::-1]:
        row=json.loads(subprocess.check_output([sys.executable,'-I','-B',__file__,*sys.argv[1:],arm],text=True));hashes.append(row['bits_sha256']);print(json.dumps(row),flush=True)
    assert len(set(hashes))==1
