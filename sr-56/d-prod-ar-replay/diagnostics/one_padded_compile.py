"""Compile both unfused-normalization single-query forward variants for SM90, no CUDA execution."""
import json
from pathlib import Path
import sys

root=Path(__file__).resolve().parent
sys.path[:0]=[str(root),str(root.parent/'job')]
from one_padded_kernel import _ar1_padded_fwd
from inkling_attnres_v2 import _ar1_fwd_kernel,_pick_block_d,_rows_per_cta,_pick_warps
from triton.compiler import ASTSource,compile
from triton.backends.compiler import GPUTarget


if __name__=='__main__':
    for k in (0,1,2,4):
        d=1024; bd=_pick_block_d(d); rows=_rows_per_cta(32768,bd,k,1)
        variants=[(_ar1_fwd_kernel,{}),(_ar1_padded_fwd,dict(CHUNK_RSTD=False))]
        if '--row-chunks' in sys.argv: variants.append((_ar1_padded_fwd,dict(CHUNK_RSTD=True)))
        if '--ordered-dot' in sys.argv: variants.append((_ar1_padded_fwd,dict(CHUNK_RSTD=True,ORDERED_DOT=True)))
        for fn,extra in variants:
            if fn is _ar1_padded_fwd: extra.setdefault('ORDERED_DOT',False)
            const=dict(D=d,NB=k,FUSE_LN=False,BLOCK_D=bd,ROWS_PER_CTA=rows,**extra)
            sig={n:('constexpr' if n in const else '*fp32' if n.endswith('_ptr') else 'fp32' if n in ('scale','eps') else 'i32') for n in fn.arg_names}
            for n in ['P_ptr',*[f'B{j}_ptr' for j in range(12)]]: sig[n]='*bf16'
            binary=compile(ASTSource(fn,sig,const),target=GPUTarget('cuda',90,32),options={'num_warps':_pick_warps(bd)})
            print(json.dumps(dict(kernel=fn.__name__,depth=k,width=d,rows=rows,cubin_bytes=len(binary.asm['cubin']),**extra)),flush=True)
