"""python -I shape_ledger.py OWNER_INKLING_DIR. Saved storages, not allocator peaks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bench
from bench import torch


class AttentionShape(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,r,w,s,start,end,*flags):
        assert q.is_meta
        q,k,v = q.contiguous(),k.contiguous(),v.contiguous()
        out = torch.empty_like(q)
        # Match _InklingTritonAttn.forward's save_for_backward and returned alias.
        lse = torch.empty(q.shape[:2],dtype=torch.float32,device=q.device)
        ctx.save_for_backward(q,k,v,r,w,s.float().contiguous(),out,lse,start,end)
        return out


def ledger(lib,c,n,layer,device):
    with torch.device(device):
        m = lib.Inkling2Mini(dict(c,keep_final_layer=layer))
        ids = torch.zeros(n,dtype=torch.long)
        cu = torch.tensor([0,n],dtype=torch.int32)
    if device=='cpu': m.init_weights(5454)
    # Hold StorageImpls alive: meta tensors all have data_ptr == 0.
    def storage(t): return t.untyped_storage()
    excluded = {storage(x) for x in (*m.parameters(),*m.buffers(),ids,cu)}
    saved = set()
    def pack(x):
        saved.add(storage(x))
        return x.detach()
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda x:x):
        h=m.hidden(ids,cu)
    return sum(x.nbytes() for x in saved-excluded)


def main():
    torch.set_num_threads(1)
    lib=bench.load_alt()
    c=dict(lib.CONFIG, vocab=128,hidden=64,inter=128,heads=4,kv_heads=2,head_dim=16,
           layers=7,loop_start=2,loop_end=6,loop_num_passes=3,n_layers_per_attn_res_block=2,
           d_rel=8,rel_extent=32,sliding_window_size=32,loop_gate_rank=8)
    for n in (64,128):
        sizes=[[ledger(lib,c,n,i,device) for i in (-1,4)] for device in ('cpu','meta')]
        print('CPU vs meta eager hidden saved bytes',n,sizes,flush=True)
        assert sizes[0]==sizes[1]
    def switch(src):
        old='if _HAS_TRITON and q.is_cuda:'
        assert src.count(old)==1
        return src.replace(old,'if q.is_meta:')
    modeled=bench.load_alt(switch)
    modeled._InklingTritonAttn=AttentionShape
    for n in (32768,65536):
        c=modeled.CONFIG
        baseline=ledger(modeled,c,n,-1,'meta')
        for layer in range(c['loop_start'],c['loop_end']):
            if (layer+1)%6==0: continue
            alt=ledger(modeled,c,n,layer,'meta')
            print('N',n,'layer',layer,'reference/alternative saved bytes',baseline,alt,'additional GiB',(alt-baseline)/2**30,flush=True)


if __name__=='__main__': main()
