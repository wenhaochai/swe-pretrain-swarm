"""CPU verification of fit, scorer, native chunk gradients and saved bias."""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer,models

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'recipe'))
import model as M
from train import ChunkedCE
from marginal import fit_bias


class SDPA:
    def flash_attn_varlen_func(self,q,k,v,cu,cv,m,n,causal):
        assert len(cu)==2 and causal
        return F.scaled_dot_product_attention(q.transpose(0,1),k.transpose(0,1),v.transpose(0,1),is_causal=True).transpose(0,1)


def check():
    torch.set_num_threads(2);M._FA3=SDPA();V=37
    toks=np.array([8,2,2,3, 7,1,1,3, 8],np.uint32);off=np.array([[0,4],[4,8],[8,9]])
    bias=fit_bias(toks,off,V,2);b=torch.from_numpy(np.log1p(np.bincount([2,2,3,1,1,3],minlength=V))).float();assert torch.equal(bias,b-b.mean())
    c=dict(M.CONFIG,vocab=V,hidden=32,head_dim=8,heads=4,kv_heads=4,layers=2,inter=64,seq_len=16);net=M.Qwen3(c);net.init_weights(51);net.marginal_bias.copy_(bias);assert 'marginal_bias' not in dict(net.named_parameters())
    x=torch.tensor([1,2,2,4,6,3,7,1]);n=len(x);w=torch.ones(n);w[-1]=0;y=x.roll(-1);cu=torch.tensor([0,n],dtype=torch.int32);rope=M.rope_tables(n,8,c['rope_theta'],'cpu')
    h=net.hidden(x,*rope,cu,n).detach().requires_grad_();W=net.lm_head.weight;gw=torch.zeros_like(W);l=ChunkedCE.apply(h,W,y,w,3,gw,bias);l.backward();refh=h.detach().clone().requires_grad_();refW=W.detach().bfloat16().requires_grad_();raw=(refh@refW.T).float()+bias;ref=(F.cross_entropy(raw,y,reduction='none')*w).sum()/w.sum();ref.backward();torch.testing.assert_close(ref,l);torch.testing.assert_close(gw,refW.grad.float(),rtol=.015,atol=.001);torch.testing.assert_close(h.grad,refh.grad,rtol=.015,atol=.001)
    with tempfile.TemporaryDirectory() as d:
        path=Path(d);torch.save(net.state_dict(),path/'model.pt');(path/'config.json').write_text(json.dumps({'model':c}));Tokenizer(models.WordLevel({'[UNK]':0},unk_token='[UNK]')).save(str(path/'tokenizer.json'))
        obj=M.load(d,'cpu');assert torch.equal(obj.model.marginal_bias,bias);first=obj.logits(x[None]);assert torch.equal(first[0],raw.detach());changed=x.clone();changed[4:]=(changed[4:]+2)%V;assert torch.equal(first[:,:4],obj.logits(changed[None])[:,:4]);assert torch.equal(first,obj.logits(x[None]))
    return dict(cpu=True,fit_exact=True,checkpoint_and_logits_exact=True,prefix_and_replay=True,loss_error=float((ref-l).detach().abs()),max_head_gradient_error=float((gw-refW.grad.float()).abs().max()),max_hidden_gradient_error=float((h.grad-refh.grad).abs().max()))


if __name__=='__main__':
    result=check()
    with Path(sys.argv[1]).open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(result)
