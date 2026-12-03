"""Assemble the exact tested forward for SM90, no GPU execution."""
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from three_ordered_grid import build
from one_padded_compile import _rows_per_cta,_pick_warps,_pick_block_d,compile,ASTSource,GPUTarget
from inkling_attnres_v2 import _ar_nq_fwd_kernel


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        os.environ['TRITON_CACHE_DIR']=tmp+'/cache'
        ordered=build(Path(tmp)); d=1024; bd=_pick_block_d(d)
        for k in (2,4):
            rows=_rows_per_cta(32768,bd,k,3)
            for fn,extras in [(_ar_nq_fwd_kernel,{}),(ordered,dict(CHUNK_RSTD=True,ORDERED_DOT=True))]:
                const=dict(D=d,NB=k,FUSE_LN=False,BLOCK_D=bd,ROWS_PER_CTA=rows,**extras)
                sig={n:('constexpr' if n in const else '*fp32' if n.endswith('_ptr') else 'fp32' if n in ('scale','eps') else 'i32') for n in fn.arg_names}
                for n in ['P_ptr',*[f'B{i}_ptr' for i in range(12)]]: sig[n]='*bf16'
                binary=compile(ASTSource(fn,sig,const),target=GPUTarget('cuda',90,32),options=dict(num_warps=_pick_warps(bd)))
                print(json.dumps(dict(kernel=fn.__name__,depth=k,rows=rows,cubin_bytes=len(binary.asm['cubin']))),flush=True)
