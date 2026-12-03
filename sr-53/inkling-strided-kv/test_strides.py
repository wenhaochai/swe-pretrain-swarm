"""Compare stride-aware and submitted packing at job 0 widths; not GPU performance."""
import json
from pathlib import Path
import sys

import torch
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here),str(here.parent/'d-inkling-1pass-qkv-mlp-h100')]
from measure_pack_storage import M, pack, run
from test_aot_stages import compare
import strided_pack


def main():
    torch.manual_seed(53);torch.set_num_threads(1)
    slide, mlp, conv=M._SLIDE_PRE,M._MLP_POST,M.static_sconv
    pack.patch(M); baseline=M._SLIDE_PRE
    M._SLIDE_PRE,M._MLP_POST=slide,mlp
    strided_pack.patch(M,stride_safe_sconv=conv); candidate=M._SLIDE_PRE
    c=M.CONFIG;d,h,kv,hd,dr=(c[k] for k in ('hidden','heads','kv_heads','head_dim','d_rel'))
    for n in (47,256):
        masks=M.build_doc_meta(torch.tensor([0,1,n//2,n],dtype=torch.int32),n,8192,.1)[-3:]
        t=lambda *shape: (torch.randn(shape)*.1).requires_grad_()
        x=t(n,d).detach().bfloat16().requires_grad_(); w=[t(h*hd,d),t(h,hd),t(kv*hd,d),t(4,1,kv*hd),
            t(kv*hd,d),t(4,1,kv*hd),t(h,d),t(h*dr,d),t(h,dr)]
        tails=(*masks,h,kv,hd,dr,16.,8.,1e-6); args=(x,x,x,*w,*tails)
        old,new=run(baseline,args),run(candidate,args)
        assert new['forward_clone_bytes']==0 and old['forward_clone_bytes']==4*n*kv*hd
        assert new['forward_mm']==old['forward_mm'] and new['backward_mm']==old['backward_mm']
        print(json.dumps(dict(N=n,submitted=old,strided=new)),flush=True)
        assert compare(f'cpu_aot_n{n}',baseline,candidate,[x,*w],tails,[0,0,0,*range(1,10)])
        # Changing a patch after installing the candidate must not leak strided
        # views into a convolution that assumes dense rows.
        hits=[]
        def contiguous_only(x,*rest):
            assert x.is_contiguous(); hits.append(True);return conv(x,*rest)
        M.static_sconv=contiguous_only
        try:
            assert run(candidate,args)==old and len(hits)==2
        finally:
            M.static_sconv=conv
    print('fallback passed for both lengths',flush=True)


if __name__=='__main__': main()
