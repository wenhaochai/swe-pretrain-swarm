"""Research-only final token-embedding skip; invoke with the native control recipe and output path."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import argument_transfer as fit
M=fit.M


def hidden(gain):
    def run(self,ids,co,si,cu,mx):
        e=self.embed(ids).bfloat16(); x=e
        for block in self.layers: x=block(x,co,si,cu,mx)
        skip=M.rms_norm(e,None,self.c['eps'])
        return M.rms_norm(x+gain*skip,self.norm,self.c['eps'])
    return run


def main(out):
    torch.set_num_threads(1)
    c=dict(M.CONFIG,vocab=79,hidden=32,inter=64,layers=2,heads=4,kv_heads=4,head_dim=8)
    model=M.Qwen3(c); model.init_weights(0); ids=torch.arange(24).reshape(2,12)
    co,si=M.rope_tables(12,8,c['rope_theta'],'cpu'); args=(ids.flatten(),co.repeat(2,1),si.repeat(2,1),*M.doc_boundaries(ids))
    project=lambda h:h@model.lm_head.weight.bfloat16().T
    with torch.no_grad():
        ref=project(model.hidden(*args)); assert torch.equal(ref,project(hidden(0)(model,*args)))
    treated=project(hidden(.25)(model,*args)); assert not torch.equal(ref,treated)
    treated.float().square().mean().backward(); grad=model.embed.weight.grad[:24]; assert grad.isfinite().all() and grad.norm()>0
    M.Qwen3.hidden=hidden(.25)
    fit.main(out)
    result=json.loads(out.read_text()); control=json.loads((Path(__file__).parent/'transfer_control.json').read_text()); assert all(result[k]==control[k] for k in ('panel_digest','windows_digest','updates','input_tokens','targets_per_repo'))
    d=np.subtract(result['final_bits_per_target'],control['final_bits_per_target']); assert np.isfinite(d).all()
    print('mean paired delta, repo wins:',d.mean(),int((d<0).sum()),flush=True)


if __name__=='__main__': main(Path(sys.argv[2]))
