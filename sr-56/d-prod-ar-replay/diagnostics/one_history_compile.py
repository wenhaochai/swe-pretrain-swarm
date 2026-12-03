"""Offline SM90 compile of original and ordered-history backward, no CUDA execution."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_padded_compile import _pick_block_d,_pick_warps,_rows_per_cta,ASTSource,compile,GPUTarget
from one_history_kernel import _ar1_history_bwd
from inkling_attnres_v2 import _ar1_bwd_kernel


if __name__=='__main__':
    for depth in (0,1,2,4):
        d=1024; bd=_pick_block_d(d); rows=_rows_per_cta(32768,bd,depth,1)
        variants=[(_ar1_bwd_kernel,{}),(_ar1_history_bwd,dict(STATE_TILES=False))]
        if '--state-tiles' in sys.argv: variants.append((_ar1_history_bwd,dict(STATE_TILES=True)))
        if '--partial' in sys.argv:
            variants.extend((_ar1_history_bwd,dict(STATE_TILES=True,PARTIAL_MODE=m)) for m in (1,2))
        for fn,extra in variants:
            if fn is _ar1_history_bwd: extra.setdefault('PARTIAL_MODE',0)
            const=dict(D=d,NB=depth,FUSE_LN=False,BLOCK_D=bd,ROWS_PER_CTA=rows,**extra)
            sig={n:('constexpr' if n in const else '*fp32' if n.endswith('_ptr') else 'fp32' if n=='scale' else 'i32') for n in fn.arg_names}
            for n in ['P_ptr','DP_ptr',*[f'{p}{i}_ptr' for i in range(12) for p in ('B','DB')]]: sig[n]='*bf16'
            binary=compile(ASTSource(fn,sig,const),target=GPUTarget('cuda',90,32),options={'num_warps':_pick_warps(bd)})
            print(json.dumps(dict(kernel=fn.__name__,depth=depth,width=d,rows=rows,cubin_bytes=len(binary.asm['cubin']),**extra)),flush=True)
