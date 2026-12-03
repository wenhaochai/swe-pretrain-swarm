"""Offline SM90 build check at the two production row/width dimensions (no execution)."""
import json
import os
from pathlib import Path
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parent))


def main(tmp):
    os.environ['TRITON_CACHE_DIR']=tmp;os.environ['TRITON_INTERPRET']='0'
    import torch,triton
    from triton.compiler import ASTSource,make_backend
    from triton.backends.compiler import GPUTarget
    from triton.runtime.jit import MockTensor,create_function_from_signature
    from lane_pack import _pack
    target=GPUTarget('cuda',90,32);backend=make_backend(target);fn=_pack;bind=create_function_from_signature(fn.signature,fn.params,backend)
    for dt in (torch.bfloat16,torch.float32):
        p=MockTensor(dt)
        for mask in range(1,8):
            args=(p,p,p,p,32768,1024,*((1024,1)*3),mask,mask.bit_count()>1,256);bound,specs,opts=bind(*args,num_warps=4);_,sig,const,attrs=fn._pack_args(backend,opts,bound,specs,opts);k=triton.compile(ASTSource(fn,sig,const,attrs),target=target,options=opts);assert k.asm['cubin'];print(json.dumps(dict(dtype=str(dt),mask=mask,cubin_bytes=len(k.asm['cubin']),shared=k.metadata.shared)),flush=True)


with tempfile.TemporaryDirectory() as tmp:main(tmp)
