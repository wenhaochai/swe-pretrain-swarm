"""Local CPU preflight: native corpus tokenizer, real CE/backward + MuonH, scorer load; not packaged."""
import json
import shutil
import sys
import tempfile
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

sys.path[:0] = [str(Path(__file__).resolve().parent/'recipe'), '/task']
import train as T
import model as M
from nanotb.appl import decode_offsets


def main():
    torch.set_num_threads(1); torch.manual_seed(0)
    cfg=dict(M.CONFIG,hidden=16,inter=32,layers=3,heads=2,kv_heads=2,head_dim=8)
    net=M.Qwen3(cfg); net.init_weights(0); opt=T.MuonH(net)
    stream=T.load_tokens('/data/train'); x=torch.from_numpy(np.array(stream[:32],dtype=np.int64))[None]
    cu,mx=M.doc_boundaries(x); co,si=M.rope_tables(x.numel(),8,cfg['rope_theta'],'cpu')
    with torch.no_grad():
        init=net.hidden(x.flatten(),co,si,cu,mx); gates=[b.late_gate for b in net.layers[1:]]
        for b in net.layers[1:]: del b.late_gate
        assert torch.equal(init,net.hidden(x.flatten(),co,si,cu,mx))
        for b,g in zip(net.layers[1:],gates): b.late_gate=g
    h=net.hidden(x.flatten(),co,si,cu,mx); target=x.flatten().roll(-1); mask=torch.ones(len(target)); mask[-1]=0
    head=net.lm_head.weight; refh=h.detach().requires_grad_(); refw=head.detach().clone().requires_grad_()
    ref=(F.cross_entropy((refh@refw.bfloat16().T).float(),target,reduction='none')*mask).sum()/mask.sum(); ref.backward()
    gw=torch.empty_like(head); h.retain_grad(); loss=T.ChunkedCE.apply(h,head,target,mask,7,gw); loss.backward(); head.grad=gw
    torch.testing.assert_close(loss,ref,atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(h.grad,refh.grad,atol=3e-4,rtol=.02); torch.testing.assert_close(gw,refw.grad,atol=3e-4,rtol=.02)
    gate_grad=[b.late_gate.grad.norm().item() for b in net.layers[1:]]; assert all(0<g<float("inf") for g in gate_grad)
    assert all(torch.count_nonzero(b.late_gate)==0 for b in net.layers[1:])
    head_err=float((gw-refw.grad).abs().max()); original=net.layers[0].q_proj.weight.detach().clone(); opt.step(.01,.004)
    assert not torch.equal(original,net.layers[0].q_proj.weight) and all(p.isfinite().all() for p in net.parameters())
    with tempfile.TemporaryDirectory() as d:
        r=Path(d); torch.save(net.state_dict(),r/'model.pt'); (r/'config.json').write_text(json.dumps({'model':cfg})); shutil.copy('/data/tokenizer/tokenizer.json',r/'tokenizer.json')
        scorer=M.load(r,'cpu'); text='A\n🧪\\\" <tool_call> ü'; tok=scorer.tokenize(text); assert scorer.detokenize(tok)==text
        offs=decode_offsets(scorer,tok,text); assert offs[-1,1]==len(text)
        a=scorer.logits(x); y=x.clone(); y[:,16:]=42; b=scorer.logits(y); assert torch.equal(a[:,:16],b[:,:16]); assert torch.equal(a,scorer.logits(x)) and a.isfinite().all() and scorer.context==32768
    print(json.dumps({'cpu_update':True,'loss':float(loss.detach()),'head_grad_max_error':head_err,'causal':True,'reset':True,'offsets':True,'roundtrip':True,'reference_tokens':32,'production_context':32768}))


if __name__=='__main__': main()
