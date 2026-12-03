"""Assemble the FP32 lane outputs and both BF16 partial reducers offline."""
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_padded_compile import compile,ASTSource,GPUTarget
from three_joint_kernel import lane_kernel,_reduce_partial


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        os.environ['TRITON_CACHE_DIR']=tmp+'/cache'; lane=lane_kernel(Path(tmp))
        for k in (2,4):
            for arm in ('lane','separate','shared'):
                if arm=='lane':
                    fn=lane; const=dict(D=1024,NB=k,FUSE_LN=False,BLOCK_D=1024,ROWS_PER_CTA=8,STATE_TILES=True,PARTIAL_MODE=2)
                    sig={n:('constexpr' if n in const else '*fp32' if n.endswith('_ptr') else 'fp32' if n=='scale' else 'i32') for n in fn.arg_names}
                    for n in ['P_ptr','W_ptr',*[f'B{i}_ptr' for i in range(12)]]: sig[n]='*bf16'
                else:
                    fn=_reduce_partial; const=dict(D=1024,NB=k,BD=1024,SHARED=arm=='shared'); sig={n:'constexpr' for n in const}
                    sig.update(V='*fp32',C='*fp32',P='*bf16',R='*fp32',DP='*bf16',N='i32')
                b=compile(ASTSource(fn,sig,const),target=GPUTarget('cuda',90,32),options={'num_warps':8})
                print(json.dumps(dict(arm=arm,depth=k,cubin_bytes=len(b.asm['cubin']))),flush=True)
