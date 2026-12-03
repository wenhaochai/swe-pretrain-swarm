"""Compare complete-row vs checked four-row SM90 backward for real full and tail lengths."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parent));from full_rows import build


def run(tmp):
    os.environ['TRITON_INTERPRET']='0';os.environ['TRITON_CACHE_DIR']=str(tmp/'cache')
    import torch,triton
    from triton.compiler import ASTSource,make_backend
    from triton.backends.compiler import GPUTarget
    from triton.runtime.jit import MockTensor,create_function_from_signature
    from triton.tools.disasm import get_sass,path_to_cuobjdump
    target=GPUTarget('cuda',90,32);backend=make_backend(target);m=build(tmp);fn=m._ar_nq_bwd_kernel;bind=create_function_from_signature(fn.signature,fn.params,backend);bf=MockTensor(torch.bfloat16);fp=MockTensor(torch.float32);n,d=32768,1024
    for nb in (1,3):
        tile=m._nq_tile_rows(n,d,nb,3,4)
        for length in (tile,n%tile):
            for fused in (True,False):
                dy=bf if fused else fp;out={}
                for full in (False,True):
                    args=(dy,bf,fp,fp if fused else bf,*([bf]*12),fp,fp,fp,fp,fp,fp,*([fp]*12),n*d,d,d,d,n*(nb+1),nb+1,tile*d,d,tile*d,d,length,d,n//4,n,d**-.5,nb,fused,d,4,full)
                    bound,specs,opts=bind(*args,num_warps=8);_,sig,const,attrs=fn._pack_args(backend,opts,bound,specs,opts);k=triton.compile(ASTSource(fn,sig,const,attrs),target=target,options=opts);ops=[l.split('\t')[-1] for l in get_sass(k.asm['cubin']).splitlines() if '\t' in l];cubin=tmp/'probe.cubin';cubin.write_bytes(k.asm['cubin']);usage=subprocess.check_output([path_to_cuobjdump(),'-res-usage',str(cubin)],text=True);out['full' if full else 'checked']=dict(non_nop=sum('NOP;' not in op for op in ops),registers=int(re.search(r'REG:(\d+)',usage)[1]),stack=int(re.search(r'STACK:(\d+)',usage)[1]),shared=k.metadata.shared)
                print(json.dumps(dict(nb=nb,length=length,fused=fused,**out)),flush=True)


with tempfile.TemporaryDirectory() as t:run(Path(t))
