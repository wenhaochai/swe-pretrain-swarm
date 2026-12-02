"""Exercise job 1's production-size initialization on CPU; emit statistics only."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'native32k-directed/recipe'))
import model as M
from count_init import sample_pairs,factors,install


def digest(x):
    h=hashlib.sha256()
    for part in x.split(1024): h.update(part.contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def main():
    dest=Path(sys.argv[1]); assert not dest.exists();torch.set_num_threads(3);seed=0
    net=M.Qwen3();net.init_weights(seed);weights=[net.embed.weight,net.lm_head.weight];v,d=weights[0].shape;r=d//4
    src=np.memmap('/data/train/tokens.bin',mode='r',dtype=np.uint32);off=np.load('/data/train/offsets.npy',allow_pickle=False)
    special=[t['id'] for t in json.loads(Path('/data/tokenizer/tokenizer.json').read_text())['added_tokens'] if t.get('special')]
    t=time.monotonic();pairs=sample_pairs(src,off,set(),v,seed+8301);cut=time.monotonic();f=factors(pairs,v,r,seed+8301);end=time.monotonic();assert f is not None
    snapshots=[]
    for w,factor,active in zip(weights,f[:2],f[2:]):
        active=active & (factor.norm(dim=1)>1e-8);active[special]=False
        snapshots.append((active,w[:,:r].norm(dim=1),digest(w[:,r:]),digest(w[~active,:r])))
    start=time.monotonic();install(*weights,f,special);installed=time.monotonic();rows=[]
    for w,factor,(active,norms,tail,unsupported) in zip(weights,f[:2],snapshots):
        assert active.any() and digest(w[:,r:])==tail and digest(w[~active,:r])==unsupported
        assert torch.isfinite(w).all();norm=w[:,:r].norm(dim=1); rel=float(((norm-norms).abs()/norms.clamp_min(1e-10)).max());assert rel<2e-6
        assert torch.allclose(torch.nn.functional.normalize(w[active,:r]),torch.nn.functional.normalize(factor[active]),atol=1e-6,rtol=1e-5)
        rows.append(dict(active=int(active.sum()),max_relative_norm_error=rel))
    result=dict(seed=seed,device='cpu',threads=3,vocab=v,width=d,rank=r,pairs=len(pairs),sample_s=cut-t,factor_s=end-cut,install_s=installed-start,rows_input_head=rows)
    with dest.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(result,flush=True)

if __name__=='__main__':main()
