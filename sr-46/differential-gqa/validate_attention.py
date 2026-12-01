"""Check packed paired GQA against independent positive/negative softmaxes."""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
import model as m

def main():
    torch.set_num_threads(1); torch.manual_seed(46)
    cfg=dict(m.CONFIG, hidden=64, heads=4, kv_heads=2, head_dim=16, inter=128, layers=2, sliding_window_size=19, full_attn_every=2)
    cos,sin=m.rope_tables(128,16,500000,'cpu'); cu=torch.tensor([0,63,128],dtype=torch.int32)
    for j in range(2):
        b=m.Block(cfg,j); x=torch.randn(128,64,dtype=torch.bfloat16,requires_grad=True); grad=torch.randn_like(x)
        y=b(x,cos,sin,cu,65); packed_grad=torch.autograd.grad(y,(x,b.qkv_proj.weight),grad)
        h,q,k,v,gu,gate=m._QWEN_PRE(x,b.n1,b.n2,b.qkv_proj.weight,b.gate_up.weight,b.q_norm,b.k_norm,cos,sin,b.H,b.KV,b.hd,b.eps)
        pos,neg=q.reshape(128,b.H,2,b.hd).unbind(2); y1=m._fa3_varlen_attn(pos,k,v,cu,65,b.window); y2=m._fa3_varlen_attn(neg,k,v,cu,65,b.window)
        read=(y1.float()-gate.float().sigmoid().unsqueeze(-1)*y2.float()).flatten(1); read=read*(2*(h.float()*b.head_gate.float()).sum(-1,keepdim=True).sigmoid()); g,u=gu.chunk(2,-1)
        ref=(x.float()+b.o_proj(read.bfloat16()).float()+b.down_proj(torch.nn.functional.silu(g)*u).float()).bfloat16(); ref_grad=torch.autograd.grad(ref,(x,b.qkv_proj.weight),grad)
        assert torch.equal(ref,y)
        err=[]
        for a,c in zip(packed_grad,ref_grad):
            rel=(a.float()-c.float()).norm()/a.float().norm();assert rel<.008, rel;err.append(float(rel))
        print('window',b.window,'outputs equal; relative gradient errors',err)

if __name__=='__main__': main()
