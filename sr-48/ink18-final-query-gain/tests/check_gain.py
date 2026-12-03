"""Check production trainer configuration, residual reads, replay, and saved scorer."""
import json
import sys
import tempfile
from pathlib import Path

import torch
from tokenizers import Tokenizer, models

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import train
import model as M

torch.set_num_threads(1)
sys.argv = ['train', '--data', 'unused', '--out', 'unused']
a = train.parse()
cfg = train._build_inkling_cfg(a, 128, 127, 126, 64)
assert (cfg['layers'], cfg['loop_num_passes'], cfg['n_layers_per_attn_res_block']) == (18,1,9)
assert cfg["depth_boundaries"] == [0,6]
cfg.update(hidden=32, inter=96, heads=2, kv_heads=1, head_dim=16, d_rel=4,
           rel_extent=8, sliding_window_size=8, log_scaling_n_floor=16)
ids = torch.arange(39)
cu = torch.tensor([0,17,39], dtype=torch.int32)
assert cfg['final_query_gain']==2.
m=M.Inkling2Mini(cfg);m.init_weights(48); stock=M.Inkling2Mini(dict(cfg,final_query_gain=1.));stock.init_weights(48)
# At nonzero query: fold the gain into the control weight; every other gradient is unchanged.
with torch.no_grad():
    m.final_input_query.copy_(torch.linspace(-1.,1.,32));stock.final_input_query.copy_(2*m.final_input_query)
h=m.hidden(ids,cu,22);z=stock.hidden(ids,cu,22);torch.testing.assert_close(h,z,atol=0,rtol=0)
for mm,v in ((m,h),(stock,z)): mm.lm_head(v).square().mean().backward()
for k,v in m.named_parameters(): torch.testing.assert_close(v.grad,stock.get_parameter(k).grad*(2 if k=='final_input_query' else 1),atol=0,rtol=0)
assert m.final_input_query.grad.norm()>0
m.zero_grad(set_to_none=True);h=m.hidden(ids,cu,22)
m.lm_head(h).square().mean().backward(); ref=[p.grad.clone() for p in m.parameters()]
m.zero_grad(set_to_none=True); m.c['ckpt_min_tokens']=1
h2=m.hidden(ids,cu,22); m.lm_head(h2).square().mean().backward()
torch.testing.assert_close(h2,h,rtol=0,atol=0)
for p,g in zip(m.parameters(),ref,strict=True): torch.testing.assert_close(p.grad,g,rtol=0,atol=0)
with tempfile.TemporaryDirectory() as d:
    d=Path(d); (d/'config.json').write_text(json.dumps({'model':cfg})); torch.save(m.state_dict(),d/'model.pt')
    Tokenizer(models.WordLevel({'x':0},unk_token='x')).save(str(d/'tokenizer.json'))
    loaded=M.load(str(d),'cpu'); scorer=M._M(m.eval(),None,'cpu',64)
    x=ids[None].clone(); x[:,16]=126
    y=loaded.logits(x); torch.testing.assert_close(y,scorer.logits(x),atol=0,rtol=0)
    z=x.clone(); z[:,29:]+=43
    torch.testing.assert_close(loaded.logits(z)[:,:29],y[:,:29],atol=0,rtol=0)
    torch.testing.assert_close(loaded.logits(x[:,17:]),y[:,17:],atol=3e-5,rtol=3e-5)
    torch.testing.assert_close(loaded.logits(x),y,atol=0,rtol=0)
print('PASS: folded-query outputs and all adjoints, replay gradients and scorer reset')
