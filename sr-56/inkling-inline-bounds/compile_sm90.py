"""Offline compiler resource comparison; no GPU is used or timed."""
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


def resources(mod, sliding, tmp):
    cfg = dict(GQA=3, HD=64, DR=16, REL=1024, WINDOW=1024, IS_SLIDING=sliding, BM=64, BN=64, LAGW=128)
    types = {k:'*bf16' for k in 'Q K V R OUT DO DQ DR_OUT DK DV'.split()}
    types.update({k:'*fp32' for k in 'P SINK LSE DELTA DPS'.split()})
    types.update({k:'*i32' for k in 'DS DE KVLO QHI'.split()}); types['sm_scale'] = 'fp32'
    result = {}
    for fn in (mod._fwd_kernel, mod._bwd_dq_kernel, mod._bwd_dkv_kernel):
        sig = {k:'constexpr' if k in cfg else types.get(k,'i32') for k in fn.arg_names}
        src = ASTSource(fn=fn, signature=sig, constexprs={k:cfg[k] for k in fn.arg_names if k in cfg})
        obj = triton.compile(src, target=GPUTarget('cuda',90,32), options=dict(num_warps=8,num_stages=2))
        tmp.write_bytes(obj.asm['cubin'])
        tool = Path(triton.__file__).parent/'backends/nvidia/bin/cuobjdump'
        text = subprocess.check_output([tool,'-res-usage',tmp], text=True)
        vals = {k:int(v) for k,v in re.findall(r'\b(REG|STACK|LOCAL|SHARED):(\d+)',text)}
        assert 'REG' in vals and 'STACK' in vals, text
        result[fn.fn.__name__] = vals
    return result


if __name__ == '__main__':
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name,path in [('ref_attn', sys.argv[1]), ('inline_attention', Path(__file__).with_name('inline_attention.py'))]:
            spec = importlib.util.spec_from_file_location(name,path)
            mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
            results[name] = {str(s):resources(mod,s,Path(tmp)/'kernel.cubin') for s in (True,False)}
    print(json.dumps(results, indent=2))
