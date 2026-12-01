"""Offline only: compile BF16 storage, FP32 reductions and output for sm90."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sink_prelude import _prelude

if __name__=='__main__':
    result={}
    with tempfile.TemporaryDirectory() as tmp:
        for d in (16,47,64,128):
            sig={k:'*bf16' for k in ('DO','OUT')};sig.update({k:'*fp32' for k in ('SINK','LSE','DELTA','DSINK')})
            cfg=dict(HD=d,BR=16,BD=triton.next_power_of_2(d));sig.update(rows='i32',**dict.fromkeys(cfg,'constexpr'))
            obj=triton.compile(ASTSource(fn=_prelude,signature=sig,constexprs=cfg),target=GPUTarget('cuda',90,32),options=dict(num_warps=4))
            f=Path(tmp)/'kernel.cubin';f.write_bytes(obj.asm['cubin'])
            tool=Path(triton.__file__).parent/'backends/nvidia/bin/cuobjdump'
            text=subprocess.check_output([tool,'-res-usage',f],text=True)
            vals={k:int(v) for k,v in re.findall(r'\b(REG|STACK|LOCAL):(\d+)',text)}
            assert 'REG' in vals and 'STACK' in vals
            result[d]=dict(**vals,launch_shared_bytes=obj.metadata.shared)
    print(json.dumps(result,indent=2))
