"""Offline SM90 compilation check for fused Triton dynamic_sconv dx backward kernel (no H100 execution)."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.path[:0]=[str(Path(__file__).resolve().parent),'/opt/start/data_ref']


def main(tmp):
    os.environ['TRITON_INTERPRET']='0';os.environ['TRITON_CACHE_DIR']=str(tmp/'cache')
    import torch,triton
    from triton.compiler import ASTSource,make_backend
    from triton.backends.compiler import GPUTarget
    from triton.runtime.jit import MockTensor,create_function_from_signature
    from triton.tools.disasm import get_sass,path_to_cuobjdump
    from dyn_sconv_bwd_triton import _dyn_sconv_dx_kernel,BWD_BLOCK_N,_INV3
    target=GPUTarget('cuda',90,32);backend=make_backend(target);fn=_dyn_sconv_dx_kernel;bind=create_function_from_signature(fn.signature,fn.params,backend)
    fp=MockTensor(torch.float32);bf=MockTensor(torch.bfloat16)
    for dt_name,xdt in [('bf16',bf),('fp32',fp)]:
        for n in (4096,32768):
            c=256;hd=64
            args=(xdt,fp,fp,fp,fp,fp,xdt,c,16,4,1,1,1,c,n,c,_INV3,hd,BWD_BLOCK_N)
            bound,specs,opts=bind(*args,num_warps=4,num_stages=2,enable_fp_fusion=False)
            _,sig,const,attrs=fn._pack_args(backend,opts,bound,specs,opts)
            k=triton.compile(ASTSource(fn,sig,const,attrs),target=target,options=opts)
            ops=[l.split('\t')[-1] for l in get_sass(k.asm['cubin']).splitlines() if '\t' in l]
            cubin=tmp/'probe.cubin';cubin.write_bytes(k.asm['cubin'])
            usage=subprocess.check_output([path_to_cuobjdump(),'-res-usage',str(cubin)],text=True)
            print(json.dumps(dict(dtype=dt_name,n=n,c=c,hd=hd,non_nop=sum('NOP;' not in op for op in ops),registers=int(re.search(r'REG:(\d+)',usage)[1]),stack=int(re.search(r'STACK:(\d+)',usage)[1]),shared=k.metadata.shared)),flush=True)


with tempfile.TemporaryDirectory() as t:main(Path(t))
