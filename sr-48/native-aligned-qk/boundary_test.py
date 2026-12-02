"""Check packed-document independence and the two-term rotary score identity."""
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
import model as M


def main():
    torch.set_num_threads(1); torch.manual_seed(711)
    cfg=dict(M.CONFIG,vocab=512,hidden=32,heads=4,kv_heads=4,head_dim=8,layers=2,inter=96)
    net=M.Qwen3(cfg); net.init_weights(0); ids=torch.randint(512,(21,)); cuts=torch.tensor([0,1,8,17,21],dtype=torch.int32)
    co,si=M.rope_tables(len(ids),8,cfg['rope_theta'],'cpu')
    prev=torch.arange(len(ids))-1; starts=cuts[:-1].long(); prev[starts]=starts
    blk=net.layers[0]; x=net.embed(ids).bfloat16()
    q,k,v=M._PRE(x,blk.input_layernorm,blk.q_proj.weight,blk.k_proj.weight,blk.v_proj.weight,blk.q_norm,blk.k_norm,co,si,4,4,8,blk.eps,prev)
    # Direct scalar-channel reference: choose the predecessor using document
    # starts only, normalize after alignment, rotate each complex pair at t.
    h=M.rms_norm(x,blk.input_layernorm,blk.eps); half=cfg['head_dim']//2
    for out,proj,norm in [(q,blk.q_proj,blk.q_norm),(k,blk.k_proj,blk.k_norm)]:
        z=(h@proj.weight.bfloat16().T).reshape(len(ids),4,8)
        direct=z.clone()
        for t in range(len(ids)):
            for d in range(8):
                source=t-1 if d%half>=half//2 and t not in starts.tolist() else t
                direct[t,:,d]=z[source,:,d]
        torch.testing.assert_close(M.apply_rope(M.rms_norm(direct,norm,blk.eps),co,si),out,rtol=0,atol=0)
    ref=net.hidden(ids,co,si,cuts,len(ids)); edited=ids.clone();edited[:8]=(edited[:8]+13)%512
    changed=net.hidden(edited,co,si,cuts,len(ids)); assert torch.equal(ref[8:],changed[8:])
    cos=co[8:17];sin=si[8:17];single=net.hidden(ids[8:17],cos,sin,torch.tensor([0,9],dtype=torch.int32),9)
    torch.testing.assert_close(single,ref[8:17],rtol=0,atol=0)
    print('exact reference Q/K, exact cross-document reset and standalone equality')

if __name__=='__main__': main()
