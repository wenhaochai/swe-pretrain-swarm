from pathlib import Path
import re, sys, subprocess, tempfile
sys.path.insert(0,str(Path(__file__).resolve().parent / 'job'))
import triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from inkling_direct3 import _direct
with tempfile.TemporaryDirectory() as tmp:
 out=Path(tmp)/'out.cubin'; dump=Path(triton.__file__).parent/'backends/nvidia/bin/cuobjdump'
 for d in [512,1024]:
  for nb in [2,4]:
   for bm,nw in [(1,4),(2,4),(2,8),(4,8)]:
    const=dict(D=d,BM=bm,BD=d,GROUP=16); sig=dict(P='*bf16',S=('*bf16',)*nb,Q='*fp32',W='*fp32',DY=('*bf16',)*3,RP='*fp32',PROB='*fp32',RM='*fp32',DP='*bf16',DS=('*bf16',)*nb,DQ='*fp32',DW='*fp32',N='i32',**{k:'constexpr' for k in const}); result=triton.compile(ASTSource(_direct,sig,const),target=GPUTarget('cuda',90,32),options={'num_warps':nw}); out.write_bytes(result.asm['cubin']); stats=subprocess.check_output([dump,'-res-usage',out],text=True);print(d,nb,bm,nw, *re.findall(r'\b(?:REG|STACK|LOCAL):\d+',stats), flush=True)
