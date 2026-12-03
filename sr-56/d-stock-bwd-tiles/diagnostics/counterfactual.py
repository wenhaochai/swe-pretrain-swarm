import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from trace import *

def main():
    ref,ls=run('stock'); idx=1
    def intervention(mode):
        def setup(stack,net,current,data):
            orig=ar.block_attn_res_rms_norm
            def probe(bs,h,q,w,eps,od):
                y=orig(bs,h,q,w,eps,od)
                if q is not net.layers[idx].mlp_res_query: return y
                assert current()==idx
                assert torch.equal(h,ref[idx,'residual']) and len(bs)==1 and torch.equal(bs[0],ref[idx,'history0'])
                mix=M._fused_block_attn_res(bs,h,q,eps); assert torch.equal(mix,ref[idx,'stockmix'])
                sm=M.rms_norm_f32(mix,w,eps); t=orig(bs,h,q,w,eps,torch.float32); tm=ar.block_attn_res(bs,h,q,eps)
                assert torch.equal(sm.to(od),ref[idx,'mlpin']) and torch.equal(t.to(od),y)
                pos=(y!=ref[idx,'mlpin']).nonzero(); assert pos.shape==(1,2); r,col=pos[0].tolist()
                if mode=='measure':
                    print('local',r,col,'stock/tiled BF16',sm.to(od)[r,col].item(),y[r,col].item(),'fp32',sm[r,col].item(),t[r,col].item(),'maxnorm',delta(sm,t),'mix',delta(mix,tm),'row mix',delta(mix[r],tm[r]),'norm scale',w[col].item(),'query max',q.detach().abs().max().item())
                    print('rms(stockmix) vs rms(tiledmix)',delta(sm,M.rms_norm_f32(tm,w,eps)), 'stock rms vs standalone interpreter rms(stockmix)',delta(sm,ar.rms_norm_bf16(mix,w,eps,torch.float32)))
                    import numpy as np
                    import triton.runtime.interpreter as it
                    calls=[]; original=it.InterpreterBuilder.create_rsqrt
                    def logrsqrt(builder,arg):
                        ret=original(builder,arg); calls.append((arg.data.copy().item(),ret.data.copy().item())); return ret
                    with patch.object(it.InterpreterBuilder,'create_rsqrt',logrsqrt):
                        tstand=ar.rms_norm_bf16(mix,w,eps,torch.float32)
                    assert torch.equal(tstand,t)
                    a,ir=calls[r]; sq=mix[r].square(); ta=(mix.square().mean(dim=-1)+eps)[r]; tr=torch.rsqrt(ta); ai=torch.tensor(a); v=mix[r,col]; print('actual interpreter rsqrt arg/result',a,ir,'torch mean+eps and rsqrt',ta.item(),tr.item(),'torch rsqrt(interp arg)',torch.rsqrt(ai).item(),'interp vs torch staged result',(v*ir*w[col]).item(),(v*tr*w[col]).item(),'torch F.rms_norm',sm[r,col].item())
                    # Local alternate reduction only: feed torch row mean+eps to interpreted rsqrt.
                    def reduce_cf(builder,arg):
                        nonlocal row
                        row+=1
                        if row==r: arg=it.TensorHandle(np.full_like(arg.data,ta.item()),arg.dtype)
                        return original(builder,arg)
                    row=-1
                    with patch.object(it.InterpreterBuilder,'create_rsqrt',reduce_cf):
                        cfy=ar.rms_norm_bf16(mix,w,eps,od)
                    print('standalone same-mix norm, change only row rsqrt argument: all BF16 differences vs stock',delta(cfy,sm.to(od)))
                    return y
                clone=y.clone(); clone[r,col]=ref[idx,'mlpin'][r,col]; return clone
            stack.enter_context(patch.object(ar,'block_attn_res_rms_norm',probe))
        return setup
    for mode in ('measure','replace-one'):
        d,l=run('tiled',intervention(mode)); print(mode,'stock NLL',ls,'tiled NLL',l,'post count/max',[(i,delta(ref[i,'post'],d[i,'post'])) for i in range(12)],'final',delta(ref[11,'final'],d[11,'final']))
        if mode=='replace-one':
            for i in range(2,12):
                keys=['h','q_in','q','k','v','rel','sinks','attn','nbr','residual','mlpin','mlpout','post']; changed=[k for k in keys if (i,k) in ref and not torch.equal(ref[i,k],d[i,k])];
                if changed: print('next',i,changed); break
if __name__=='__main__': main()
