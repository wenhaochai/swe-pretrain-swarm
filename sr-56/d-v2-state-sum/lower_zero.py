"""Compare signed-zero canonicalization lowerings; offline only, no changes to the candidate."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tempfile

here=Path(__file__).resolve().parent


def main(tmp):
    os.environ['TRITON_CACHE_DIR']=str(tmp/'cache');os.environ['TRITON_INTERPRET']='0'
    import torch,triton
    from triton.compiler import ASTSource,make_backend
    from triton.backends.compiler import GPUTarget
    from triton.runtime.jit import MockTensor,create_function_from_signature
    from triton.tools.disasm import get_sass
    target=GPUTarget('cuda',90,32);backend=make_backend(target);fp=MockTensor(torch.float32);bf=MockTensor(torch.bfloat16);src=(here/'fused_copy.py').read_text();old='tl.where(total==0.,0.,total)';assert src.count(old)==1
    for name,expr in [('select',old),('bare_add','total+0.'),('ptx_add','tl.inline_asm_elementwise("add.rn.f32 $0, $1, 0f00000000;",constraints="=f,f",args=[total],dtype=tl.float32,is_pure=True,pack=1)')]:
        path=tmp/(name+'.py');path.write_text(src.replace(old,expr));spec=importlib.util.spec_from_file_location('variant_'+name,path);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);fn=m._sum_store
        for states,tile in [(2,5460),(4,2728)]:
            for length in (tile,32768%tile):
                bound,specs,opts=create_function_from_signature(fn.signature,fn.params,backend)(fp,(bf,)*states,length,1024,tile,states,256,num_warps=4);_,sig,const,attrs=fn._pack_args(backend,opts,bound,specs,opts);k=triton.compile(ASTSource(fn,sig,const,attrs),target=target,options=opts);sass=get_sass(k.asm['cubin']);ops=[l.split('\t')[-1] for l in sass.splitlines() if '\t' in l];adds=[l for l in ops if l.startswith('FADD ')];zero=sum(bool(re.search(r'\bRZ\b|, 0(?:\.0*)?;',l)) for l in adds);sel=sum(l.startswith('FSEL ') for l in ops);cmp=sum(l.startswith('FSETP.') for l in ops);pack=sum('F2FP.BF16' in l for l in ops);assert pack and adds
                print(json.dumps(dict(variant=name,states=states,length=length,adds=len(adds),zero_adds=zero,selects=sel,compares=cmp,bf16_packs=pack,ftz_ops=sum('.FTZ' in l for l in ops),sass_sha256=hashlib.sha256(sass.encode()).hexdigest())),flush=True)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as t:main(Path(t))
