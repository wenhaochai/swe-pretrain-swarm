"""Static Qwen3-style dense Transformer; no state carried between windows."""
import json, os
from pathlib import Path
from functools import lru_cache
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
from codec import CopyTikTok

POST_FFN_RMS = False

@lru_cache(None)
def fa3():
    os.environ['HF_HUB_OFFLINE'] = '1'
    if torch.cuda.get_device_capability()[0] == 9:
        try:
            from kernels import get_kernel
            return get_kernel('kernels-community/flash-attn3', version=1).flash_attn_varlen_func
        except (ImportError, OSError, AttributeError, RuntimeError, ValueError) as exc:
            print(f'FA3 unavailable; requiring PyTorch flash SDPA: {exc}', flush=True)
    return None


def attention(q,k,v):
    B,T,H,D = q.shape
    K = k.size(2)
    if q.is_cuda and fa3() is not None:
        cu = torch.arange(B+1, device=q.device, dtype=torch.int32)*T
        out = fa3()(*(x.flatten(0,1).contiguous() for x in (q,k,v)), cu,cu,T,T,causal=True)
        return (out[0] if isinstance(out, tuple) else out).reshape(B,T,H*D)
    from torch.nn.attention import sdpa_kernel, SDPBackend
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION if q.is_cuda else SDPBackend.MATH):
        if H != K and q.is_cuda:
            k,v = (x.repeat_interleave(H//K,dim=2) for x in (k,v))
        a = F.scaled_dot_product_attention(*(x.transpose(1,2) for x in (q,k,v)), is_causal=True, enable_gqa=k.size(2)!=H)
    return a.transpose(1,2).reshape(B,T,H*D)


def norm(x, weight=None):
    return F.rms_norm(x.float(), (x.shape[-1],), weight=weight, eps=1e-6).to(x.dtype)


class Block(nn.Module):
    def __init__(self,d,h,i):
        super().__init__()
        self.h = h
        self.n1, self.n2 = (nn.Parameter(torch.ones(d)) for _ in range(2))
        self.nq, self.nk = (nn.Parameter(torch.ones(d//h)) for _ in range(2))
        self.qkv = nn.Linear(d,3*d,bias=False)
        self.o = nn.Linear(d,d,bias=False)
        self.gate_up = nn.Linear(d,2*i,bias=False)
        self.down = nn.Linear(i,d,bias=False)
        # Isolate the new branch initialization from the control RNG stream.
        with torch.random.fork_rng(devices=[]):
            seed = int.from_bytes(hashlib.blake2b(torch.get_rng_state().numpy().tobytes(),digest_size=8).digest(),'little')
            torch.default_generator.manual_seed(seed)
            self.q2 = nn.Linear(d,d,bias=False)
            self.mix = nn.Linear(d,h,bias=False)
        nn.init.zeros_(self.mix.weight)

    def forward(self,x,c,s):
        B,T,D = x.shape
        xn = norm(x,self.n1)
        q,k,v = self.qkv(xn).reshape(B,T,3,self.h,-1).unbind(2)
        def rope(x):
            a,b = x.float().chunk(2,dim=-1)
            return (x*c + torch.cat((-b,a),dim=-1)*s).to(x.dtype)
        q2 = self.q2(xn).reshape_as(q)
        both = torch.stack((q,q2),dim=3).reshape(B,T,2*self.h,-1)
        y = attention(rope(norm(both,self.nq)),rope(norm(k,self.nk)),v).reshape(B,T,self.h,2,-1)
        g = torch.sigmoid(self.mix(xn)).unsqueeze(-1)
        read = y[:,:,:,0] - g*y[:,:,:,1]
        x = x + self.o(read.reshape(B,T,D))
        g,u = self.gate_up(norm(x,self.n2)).chunk(2,dim=-1)
        branch = self.down(F.silu(g)*u)
        return x + (norm(branch) if POST_FFN_RMS else branch)


class Net(nn.Module):
    def __init__(self,c):
        super().__init__()
        d,h = c['dim'],c['heads']; hd=d//h
        self.embed = nn.Embedding(c['vocab'],d)
        self.blocks = nn.ModuleList(Block(d,h,c['inter']) for _ in range(c['layers']))
        self.n = nn.Parameter(torch.ones(d))
        self.head = nn.Linear(d,c['vocab'],bias=False)
        self.mtp = nn.ModuleList(nn.Linear(d,d,bias=False) for _ in range(2))
        phase = torch.outer(torch.arange(c['context']), 500000**(-torch.arange(0,hd,2)/hd)).repeat(1,2)[:,None,:]
        self.register_buffer('cos',phase.cos(),persistent=False)
        self.register_buffer('sin',phase.sin(),persistent=False)
        nn.init.normal_(self.embed.weight,std=.02)

    def hidden(self,x):
        z=self.embed(x)
        if z.is_cuda: z=z.bfloat16()
        for layer in self.blocks: z=layer(z,self.cos[:x.shape[1]],self.sin[:x.shape[1]])
        return norm(z,self.n)

    def forward(self,rows,picks):
        T=rows.size(1)-3
        batch=torch.arange(rows.size(0),device=rows.device)[:,None]
        h=self.hidden(rows[:,:T])[batch,picks]
        loss=0.
        for k,w in enumerate((1.,.1,.1),1):
            pred=self.head(h if k==1 else self.mtp[k-2](h))
            loss=loss+w*F.cross_entropy(pred.flatten(0,1).float(),rows[batch,picks+k].flatten())
        return loss


class Scorer:
    def __init__(self,net,tok,device,context):
        self.net,self.device,self.context=net,device,context
        self.bos_id,self.tokenize,self.detokenize=tok.bos_id,tok.encode,tok.decode

    @torch.no_grad()
    def logits(self,ids):
        assert ids.size(1)<=self.context
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type=='cuda'):
            return self.net.head(self.net.hidden(ids.to(self.device)))


def load(out_dir,device):
    root,device=Path(out_dir),torch.device(device)
    cfg=json.loads((root/'config.json').read_text())
    net=Net(cfg).to(device)
    net.load_state_dict(torch.load(root/'model.pt',weights_only=True,map_location='cpu'))
    return Scorer(net.eval(),CopyTikTok.load(str(root/'tokenizer.json')),device,cfg['context'])
