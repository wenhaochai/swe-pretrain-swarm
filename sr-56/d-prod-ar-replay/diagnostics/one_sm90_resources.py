"""Read ptxas resource reports from fresh SM90 builds; no CUDA execution or timings."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import re
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_history_compile import _ar1_bwd_kernel,_ar1_history_bwd
from one_padded_compile import _ar1_fwd_kernel,_ar1_padded_fwd,_pick_warps,_pick_block_d,ASTSource,compile,GPUTarget
from triton.backends.nvidia.compiler import get_ptxas
import triton


def measure(fn,k,extra,stage,warps):
    d=1024; bd=_pick_block_d(d)
    const=dict(D=d,NB=k,FUSE_LN=False,BLOCK_D=bd,ROWS_PER_CTA=8,**extra)
    sig={n:('constexpr' if n in const else '*fp32' if n.endswith('_ptr') else 'fp32' if n in ('scale','eps') else 'i32') for n in fn.arg_names}
    for n in ['P_ptr',*[f'B{i}_ptr' for i in range(12)]]: sig[n]='*bf16'
    if stage=='backward':
        for n in ['DP_ptr',*[f'DB{i}_ptr' for i in range(12)]]: sig[n]='*bf16'
    log=StringIO()
    with redirect_stdout(log):
        binary=compile(ASTSource(fn,sig,const),target=GPUTarget('cuda',90,32),options={'num_warps':warps})
    out=log.getvalue(); assert fn.__name__ in out, out
    reg,=re.findall(r'Used (\d+) registers',out)
    info,=re.findall(r'(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads',out)
    stack,stores,loads=map(int,info)
    return dict(depth=k,stage=stage,kernel=fn.__name__,width=d,rows=8,warps=warps,registers=int(reg),stack_bytes=stack,
                spill_store_bytes=stores,spill_load_bytes=loads,shared_bytes=binary.metadata.shared,cubin_bytes=len(binary.asm['cubin']))


if __name__=='__main__':
    variants=[('forward',_ar1_fwd_kernel,{}),('forward',_ar1_padded_fwd,dict(CHUNK_RSTD=True,ORDERED_DOT=True)),
              ('backward',_ar1_bwd_kernel,{}),('backward',_ar1_history_bwd,dict(STATE_TILES=True,PARTIAL_MODE=2))]
    with tempfile.TemporaryDirectory() as cache:
        os.environ.update(TRITON_CACHE_DIR=cache,TRITON_DUMP_PTXAS_LOG='1')
        for depth in (0,1,2,4):
            for stage,fn,extra in variants:
                warps=int(sys.argv[1]) if len(sys.argv)>1 else _pick_warps(_pick_block_d(1024))
                row=measure(fn,depth,extra,stage,warps); row.update(triton=triton.__version__,ptxas=get_ptxas(90).version)
                print(json.dumps(row),flush=True)
