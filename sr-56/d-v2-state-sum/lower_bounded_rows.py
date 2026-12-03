"""Compare checked, complete, and per-CTA bounded shallow split-route SM90 loops."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parent));from bounded_rows import build
from full_rows import build as complete


def run(tmp):
    os.environ['TRITON_INTERPRET']='0';os.environ['TRITON_CACHE_DIR']=str(tmp/'cache')
    import torch,triton
    from triton.compiler import ASTSource,make_backend
    from triton.backends.compiler import GPUTarget
    from triton.runtime.jit import MockTensor,create_function_from_signature
    from triton.tools.disasm import get_sass,path_to_cuobjdump
    target=GPUTarget('cuda',90,32);backend=make_backend(target);m=build(tmp);c=complete(tmp);bf=MockTensor(torch.bfloat16);fp=MockTensor(torch.float32);n,d=32768,1024;tile=m._nq_tile_rows(n,d,1,3,4)
    for length in (tile,8,7):
        args=(fp,bf,fp,bf,*([bf]*12),fp,fp,fp,fp,fp,fp,*([fp]*12),n*d,d,d,d,n*2,2,tile*d,d,tile*d,d,length,d,n//4,n,d**-.5,1,False,d,4)
        for mode,fn,x in [('checked',m._ar_nq_bwd_kernel,args),('bounded',m._ar_nq_bounded_kernel,args)]+([('full',c._ar_nq_bwd_kernel,args+(True,))] if length%4==0 else []):
            bind=create_function_from_signature(fn.signature,fn.params,backend);bound,spec,opts=bind(*x,num_warps=8);_,sig,const,attrs=fn._pack_args(backend,opts,bound,spec,opts);k=triton.compile(ASTSource(fn,sig,const,attrs),target=target,options=opts);ops=[l.split('\t')[-1] for l in get_sass(k.asm['cubin']).splitlines() if '\t' in l];cubin=tmp/'probe.cubin';cubin.write_bytes(k.asm['cubin']);usage=subprocess.check_output([path_to_cuobjdump(),'-res-usage',str(cubin)],text=True);print(json.dumps(dict(length=length,mode=mode,non_nop=sum('NOP;' not in op for op in ops),global_load_sites=sum(bool(re.search(r'\bLDG\.',op)) for op in ops),global_store_sites=sum(bool(re.search(r'\bSTG\.',op)) for op in ops),registers=int(re.search(r'REG:(\d+)',usage)[1]),stack=int(re.search(r'STACK:(\d+)',usage)[1]),shared=k.metadata.shared)),flush=True)


with tempfile.TemporaryDirectory() as t:run(Path(t))
