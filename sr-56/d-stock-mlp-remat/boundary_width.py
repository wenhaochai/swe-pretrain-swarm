"""Does the N128/256/512 storage margin survive a change in trunk width?
Hold head counts, token count and checkpoint placement fixed; scale head_dim
and MLP width with D. CPU hook-visible live storage, not CUDA peak memory.
"""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_post import CORE, M, measure, torch


def main():
    torch.set_num_threads(1); n=128
    keep=tuple(i for i in CORE if i%M.CONFIG['n_layers_per_attn_res_block']==0)
    assert keep==(3,6)
    if sys.argv[1:] not in ([],['factorial']): raise SystemExit('usage: boundary_width.py [factorial]')
    factorial=bool(sys.argv[1:]); arms=(((1.,1.),CORE),((.75,.875),keep))
    for d in ((256,) if factorial else (64,128,256)):
        pair=[]
        for b,post in (arms+(((.75,.875),CORE),((1.,1.),keep)) if factorial else arms):
            torch._dynamo.reset(); row=measure(n,b,post,d); pair.append(row); print(json.dumps(row),flush=True)
        assert len({r['out_grad_hash'] for r in pair})==1 and all(r['active_grads']==263 for r in pair)
        assert all(r['post_entries']==12+len(r['post_layers']) for r in pair)


if __name__=='__main__': main()
