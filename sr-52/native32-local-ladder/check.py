"""Window boundary oracle, native training path, checkpoint and stateless scorer."""
from pathlib import Path
import json
import shutil
import sys
import tempfile
import torch

here=Path(__file__).resolve().parent; sys.path[:0]=[str(here/'recipe'),'/task']
import model as M
import train as T
from nanotb.appl import decode_offsets

torch.manual_seed(52); torch.set_num_threads(1)
# Uniform attention on a ramp has the midpoint of the valid interval as its answer.
x=torch.zeros(2081,1,8); cu=torch.tensor([0,17,2081],dtype=torch.int32); v=torch.arange(len(x)).float()[:,None,None].expand_as(x).contiguous()
for w in (2048,1536,768,512,256,0):
    o=M._cpu_varlen_causal_attn(x,x,v,cu,w)[:,0,0]; idx=torch.arange(len(x)); start=torch.where(idx<17,0,17); lo=torch.maximum(start,idx-w+1) if w else start
    torch.testing.assert_close(o,(idx+lo).float()/2,atol=.005,rtol=1e-5)
c=dict(M.CONFIG,hidden=32,inter=64,heads=4,kv_heads=4,head_dim=8); net=M.Qwen3(c); net.init_weights(0); opt=T.MuonH(net)
assert [blk.window for blk in net.layers]==[2048,1536,768,512,256,0]
y=torch.from_numpy(T.load_tokens('/data/train')[:33].astype('int64')); ids=y[:-1]; cu,mx=M.doc_boundaries(ids[None]); co,si=M.rope_tables(len(ids),8,c['rope_theta'],'cpu'); head=net.lm_head.weight
for _ in range(2):
    net.zero_grad(set_to_none=True); h=net.hidden(ids,co,si,cu,mx); gw=torch.empty_like(head); loss=T.ChunkedCE.apply(h,head,y[1:],torch.ones(len(ids)),16,gw);loss.backward();head.grad=gw; assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters());opt.step(.01,.004)
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp); torch.save(net.state_dict(),p/'model.pt'); (p/'config.json').write_text(json.dumps({'model':c}));shutil.copy('/data/tokenizer/tokenizer.json',p/'tokenizer.json');m=M.load(p,'cpu');a=m.logits(ids[None]); alt=ids.clone();alt[16:]=81
    assert torch.equal(a[:,:16],m.logits(alt[None])[:,:16]);m.logits(alt[None,:11]);assert torch.equal(a,m.logits(ids[None])) and m.context==32768
    text='\nA🧪/ß'; t=m.tokenize(text);assert m.detokenize(t)==text and decode_offsets(m,t,text)[-1,1]==len(text)
print(json.dumps(dict(window_oracle=True,optimizer_updates=2,causal=True,reset=True,offsets=True,roundtrip=True,cuda_tested=False)))
