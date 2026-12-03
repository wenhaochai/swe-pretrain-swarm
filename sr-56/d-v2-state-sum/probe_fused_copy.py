"""Exercise output strides, cast points, and cancellation; optionally lower actual /v2 shapes offline."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))


def parity(shim):
    import torch
    from fused_copy import run
    sys.path.insert(0,str(shim));from check_parity import enable_interpreter_rne
    torch.set_num_threads(1);gen=torch.Generator().manual_seed(5679)
    with ExitStack() as stack:
        enable_interpreter_rne(stack)
        for states in (2,4):
            tile,d=29,129;x=torch.randn(states,3,tile,d,generator=gen)
            # Right-association loses the unit; left-association preserves it.
            x[:,0,:,0]=2**25;x[:,1,:,0]=-2**25;x[:,2,:,0]=1
            for length in (tile,7):
                for dt in (torch.bfloat16,torch.float32):
                    dst=[torch.full((length+2,d),float('nan'),dtype=dt) for _ in range(states)]
                    ys=[y[1:-1] for y in dst];run(x,ys,length)
                    for s,(y,z) in enumerate(zip(ys,dst,strict=True)):
                        ref=x[s,:,:length].sum(0).to(dt);assert (ref[:,0]==1).all() and torch.isfinite(y).all() and torch.isnan(z[[0,-1]]).all()
                        bits=torch.int16 if dt==torch.bfloat16 else torch.int32
                        assert torch.equal(y.view(bits),ref.view(bits))
                    print(json.dumps(dict(states=states,length=length,tile=tile,d=d,dtype=str(dt),exact=states*length*d)),flush=True)


def compile_all():
    import torch,triton
    from triton.compiler import ASTSource,make_backend
    from triton.backends.compiler import GPUTarget
    from triton.runtime.jit import MockTensor,create_function_from_signature
    from triton.tools.disasm import get_sass
    from fused_copy import _sum_store as fn
    target=GPUTarget('cuda',90,32);backend=make_backend(target);fp=MockTensor(torch.float32);bf=MockTensor(torch.bfloat16)
    for states,tile in ((2,5460),(4,2728)):
        for length in (tile,32768%tile):
            bound,spec,opts=create_function_from_signature(fn.signature,fn.params,backend)(fp,(bf,)*states,length,1024,tile,states,256,num_warps=4)
            _,sig,const,attrs=fn._pack_args(backend,opts,bound,spec,opts);k=triton.compile(ASTSource(fn,sig,const,attrs),target=target,options=opts)
            sass=get_sass(k.asm['cubin']);assert 'FADD' in sass and 'STG' in sass
            print(json.dumps(dict(states=states,tile=tile,length=length,programs=triton.cdiv(length*1024,256),shared=k.metadata.shared,offline=True)),flush=True)


if __name__=='__main__':
    cmd=sys.argv[1];assert cmd in ('interp','compile');os.environ['TRITON_INTERPRET']=str(int(cmd=='interp'))
    with tempfile.TemporaryDirectory() as t:
        os.environ['TRITON_CACHE_DIR']=t
        if cmd=='interp':parity(Path(sys.argv[2]))
        else:compile_all()
