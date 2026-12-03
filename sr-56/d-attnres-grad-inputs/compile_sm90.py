"""Compile stock versus separate cotangent pointers; no GPU launch or timing."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget

root=Path(__file__).resolve().parent
sys.path[:0]=[str(root), str(root.parent/'d-stock-bwd-tiles/job')]
import inkling_attnres as stock
import unpacked

with tempfile.TemporaryDirectory() as td:
    cubin=Path(td)/'ar.cubin'
    dump=Path(triton.__file__).parent/'backends/nvidia/bin/cuobjdump'
    for nb in (1,2,3,4):
        nq=3; kp=triton.next_power_of_2(nb+1)
        for mod in (stock,unpacked):
            c=dict(D=1024,NB=nb,NQ=nq,KP=kp,W=triton.next_power_of_2(kp*nq),BLOCK_N=8,BLOCK_D=64,TILES=16)
            sig=dict(S=('*bf16',)*nb,P='*bf16',Qw='*fp32',G='*fp32' if mod is stock else ('*fp32',)*3,
                     Rstd='*fp32',Probs='*fp32',dS=('*bf16',)*nb,dP='*bf16',dQpart='*fp32',N='i32',scale='fp32',
                     **{k:'constexpr' for k in c})
            attrs={}
            for i,ty in enumerate(sig.values()):
                if isinstance(ty,tuple):
                    for j in range(len(ty)): attrs[i,j]=[['tt.divisibility',16]]
                elif ty.startswith('*') or i==9: attrs[i,]=[['tt.divisibility',16]]
            for alignment in (False,True):
                k=triton.compile(ASTSource(mod._ar_bwd_kernel,sig,c,attrs if alignment else {}),target=GPUTarget('cuda',90,32),options={'num_warps':4})
                cubin.write_bytes(k.asm['cubin']); res=subprocess.check_output([dump,'-res-usage',cubin],text=True)
                print(nb,mod.__name__,'align16',alignment,*re.findall(r'\b(?:REG|STACK|LOCAL):\d+',res),flush=True)
