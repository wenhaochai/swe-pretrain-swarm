"""Compare stock and output-only v2 NQ forward disassembly, without a GPU or data."""
import json
import os
from pathlib import Path
import re
import sys
import tempfile
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here))
from score_only import build


def run(tmp):
    os.environ['TRITON_INTERPRET']='0';os.environ['TRITON_CACHE_DIR']=str(tmp/'cache')
    import torch,triton
    from triton.compiler import ASTSource,make_backend
    from triton.backends.compiler import GPUTarget
    from triton.runtime.jit import MockTensor,create_function_from_signature
    from triton.tools.disasm import get_sass
    target=GPUTarget('cuda',90,32);backend=make_backend(target);m=build(tmp);d=1024;bf=MockTensor(torch.bfloat16);fp=MockTensor(torch.float32)
    modes=['stock','output_only']
    if sys.argv[1:]==['weights']:
        from score_weights import unpacked
        separate=unpacked(tmp);modes.append('separate_weights')
    else:assert not sys.argv[1:]
    for nb in (1,3):
        for n in (511,512,513,32768):
            rows=m._rows_per_cta(n,d,nb,3);out={}
            for mode in modes:
                stock=mode=='stock';fn=m._ar_nq_fwd_kernel if stock else (separate if mode=='separate_weights' else m)._score_only_kernel
                args=(bf,fp,*([fp]*3 if mode=='separate_weights' else [fp]),*([bf]*12),bf,*([fp]*3 if stock else []),d,d,n*d,d,*([n*(nb+1),nb+1] if stock else []),n,d,d**-.5,1.e-6,nb,True,d,rows)
                bound,spec,opts=create_function_from_signature(fn.signature,fn.params,backend)(*args,num_warps=m._pick_warps(d));_,sig,const,attrs=fn._pack_args(backend,opts,bound,spec,opts);k=triton.compile(ASTSource(fn,sig,const,attrs),target=target,options=opts);sass=get_sass(k.asm['cubin']);ops=[line.split('\t')[-1] for line in sass.splitlines() if '\t' in line];stores=sum(bool(re.search(r'\bSTG\.',op)) for op in ops);assert stores>0
                import subprocess
                from triton.tools.disasm import path_to_cuobjdump
                cubin=tmp/'probe.cubin';cubin.write_bytes(k.asm['cubin']);usage=subprocess.check_output([path_to_cuobjdump(),'-res-usage',str(cubin)],text=True);reg=re.search(r'REG:(\d+)',usage);stack=re.search(r'STACK:(\d+)',usage);assert reg and stack
                out[mode]=dict(global_store_sites=stores,non_nop=sum('NOP;' not in op for op in ops),shared=k.metadata.shared,registers=int(reg[1]),stack_bytes=int(stack[1]))
            assert out['output_only']['global_store_sites']<out['stock']['global_store_sites'];print(json.dumps(dict(n=n,depth=nb,rows=rows,**out)),flush=True)


with tempfile.TemporaryDirectory() as t:run(Path(t))
