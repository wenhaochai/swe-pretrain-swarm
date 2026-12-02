"""CPU gradient/causality sanity check, not an NCCL or FA3 benchmark."""
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
import model as M
from train import MuonH
from count_init import sample_pairs,factors,install

class SDPA:
    def flash_attn_varlen_func(self,q,k,v,cu,cv,m,n,causal):
        assert len(cu)==2 and causal
        return F.scaled_dot_product_attention(q.transpose(0,1),k.transpose(0,1),v.transpose(0,1),is_causal=True).transpose(0,1)


def main():
    torch.set_num_threads(2); M._FA3=SDPA(); T=128
    c=dict(M.CONFIG,vocab=1024,hidden=64,head_dim=16,heads=4,kv_heads=4,inter=160,layers=2,seq_len=T)
    net=M.Qwen3(c); net.init_weights(0)
    src=np.memmap('/data/train/tokens.bin',dtype=np.uint32,mode='r'); off=np.load('/data/train/offsets.npy',allow_pickle=False)
    lo=int(off[0,0]); raw=np.array(src[lo:lo+T+1],dtype=np.int64)%c['vocab']; x=torch.tensor(raw[:-1]); y=torch.tensor(raw[1:])
    z=sample_pairs(raw,np.array([[0,len(raw)]]),set(),c['vocab'],51); install(net.embed.weight,net.lm_head.weight,factors(z,c['vocab'],16,51)); opt=MuonH(net)
    rope=M.rope_tables(T,16,c['rope_theta'],'cpu'); cu=torch.tensor([0,T],dtype=torch.int32)
    def logits(inp): return net.hidden(inp,*rope,cu,T).float()@net.lm_head.weight.T
    losses=[]
    for i in range(32):
        loss=F.cross_entropy(logits(x),y); loss.backward();opt.step(.01,.004);net.zero_grad(set_to_none=True);losses.append(loss.item())
    with torch.no_grad():
        alt=x.clone();alt[64:]=(alt[64:]+1)%1024; baseline=logits(x); other=logits(alt); replay=logits(x)
        assert torch.equal(baseline[:64],other[:64]) and torch.equal(baseline,replay) and torch.isfinite(baseline).all()
    assert losses[-1]<losses[0];print(dict(initial_loss=losses[0],final_loss=losses[-1],steps=len(losses),cpu_sdpa=True,prefix_and_replay=True))

if __name__=='__main__': main()
