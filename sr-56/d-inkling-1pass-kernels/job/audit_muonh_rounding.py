"""Offline SM90 rounding audit. Compile with contraction both disabled and enabled."""
from collections import Counter
import importlib.util
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


def witnesses(a,b):
    rng=np.random.default_rng(5608)
    x=rng.uniform(-1,1,4097).astype(np.float32); y=rng.uniform(-1,1,len(x)).astype(np.float32)
    a,b=np.float32(a),np.float32(b)
    # FP64 is sufficient for these bounded 24-bit inputs/products to expose
    # ordinary FP32 multiply/add contraction. No GPU execution is implied.
    separate=a*x+b*y
    fused_left=(float(a)*x.astype(np.float64)+(b*y).astype(np.float64)).astype(np.float32)
    fused_right=((a*x).astype(np.float64)+float(b)*y.astype(np.float64)).astype(np.float32)
    return int(np.count_nonzero(separate!=fused_left)),int(np.count_nonzero(separate!=fused_right))


def main():
    spec=importlib.util.spec_from_file_location('muonh_audit',Path(__file__).with_name('inkling_muonh_fast.py'))
    mod=importlib.util.module_from_spec(spec); sys.modules[spec.name]=mod; spec.loader.exec_module(mod)
    dump=Path(triton.__file__).parent/'backends/nvidia/bin/cuobjdump'
    with tempfile.TemporaryDirectory() as tmp:
        binary=Path(tmp)/'kernel.cubin'
        for a,b in ((-4.775,2.0315),(3.4445,1.)):
            diff=witnesses(a,b); assert diff[0]>0 and (b==1 or diff[1]>0),diff
            for fuse in (False,True):
                sig=dict(x='*fp32',y='*fp32',out='*fp32',n='i32',a='constexpr',b='constexpr',BLOCK='constexpr')
                src=ASTSource(mod._combine_kernel,sig,dict(a=a,b=b,BLOCK=256))
                cubin=triton.compile(src,target=GPUTarget('cuda',90,32),options=dict(enable_fp_fusion=fuse)).asm['cubin']
                binary.write_bytes(cubin)
                sass=subprocess.check_output([dump,'-sass',binary],text=True)
                ops=Counter(re.findall(r'\b(FADD|FMUL|FFMA)\b',sass))
                if fuse: assert ops['FFMA']>0,ops
                else: assert ops['FFMA']==0 and ops['FADD']>0 and ops['FMUL']>0,ops
                print(a,b,'fusion',fuse,'SASS',dict(ops),'left/right contraction witnesses',diff,flush=True)


if __name__=='__main__': main()
