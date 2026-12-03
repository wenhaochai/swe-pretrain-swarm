"""Exercise the scoring-only kernel inside a reduced reference logits call (interpreter, not GPU)."""
from contextlib import ExitStack
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

os.environ['TRITON_INTERPRET']='1'; here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('score_aux_probe',here/'probe.py');probe=importlib.util.module_from_spec(spec);spec.loader.exec_module(probe)
sys.path.insert(0,'/opt/start/data_ref');import model as M
import torch


def run(mods):
    torch.manual_seed(5664);torch.set_num_threads(1)
    cfg=dict(M.CONFIG,vocab=128,bos_id=126,eos_id=127,hidden=32,inter=48,heads=2,kv_heads=1,head_dim=16,d_rel=4,rel_extent=16,sliding_window_size=16,seq_len=64)
    net=M.Inkling2Mini(cfg);net.init_weights(5664);net.eval()
    with torch.no_grad():
        for name,param in net.named_parameters():
            if 'query' in name:param.normal_(std=.03)
    ids=torch.tensor([[1,2,3,127,5,6,7,8,9]]);other=ids.clone();other[:,6:]+=16
    def score(fn,x):
        seen=[]
        def wrap(bs,p,q,eps):
            assert not torch.is_grad_enabled();seen.append(len(bs)); y=fn(q,p,eps,*bs);return y[0] if q.ndim==1 else y.unbind(0)
        with patch.object(M,'_BLOCK_AR',wrap): out=M._M(net,None,'cpu',64).logits(x)
        assert len(seen)==36 and torch.isfinite(out).all();return out
    stock,alt=mods; a=score(stock._BlockAttnRes.apply,ids)
    with torch.inference_mode():
        b=score(alt._dispatch,ids); c=score(alt._dispatch,other);again=score(alt._dispatch,ids)
    assert torch.equal(a,b) and torch.equal(b,again) and torch.equal(c[:,:6],b[:,:6]) and not torch.equal(c[:,6:],b[:,6:]);print(json.dumps(dict(tokens=ids.numel(),calls_per_pass=36,logit_elements=a.numel(),logit_max_abs=0,repeat_max_abs=0,prefix_max_abs=0)),flush=True)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as t,ExitStack() as stack:
        probe.load('shim',Path(sys.argv[1])).enable_interpreter_rne(stack);run(probe.modules(Path(t)))
