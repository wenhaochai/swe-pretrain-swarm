"""Offline only: python -IB /workspace/dq-local56/compile.py"""
import hashlib, importlib.util, json, os, re, subprocess, sys
from pathlib import Path
H = Path(__file__).resolve().parent
os.environ.update(CUDA_VISIBLE_DEVICES='', TRITON_CACHE_DIR=str(H/'cache'))
import triton
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import get_ptxas
from triton.compiler import ASTSource


def load(name):
    spec = importlib.util.spec_from_file_location(name, H/(name+'.py'))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def compile_one(name, nb, nq, tiles, nw=4):
    fn = load(name)._ar_bwd_kernel
    kp = max(2,triton.next_power_of_2(nb+1))
    const = dict(D=1024, NB=nb, NQ=nq, KP=kp, W=triton.next_power_of_2(nq*kp), BLOCK_N=8, BLOCK_D=64, TILES=tiles)
    partial = '*fp32' if nq==1 else '*bf16'
    sig = dict(S=('*bf16',)*nb, P=partial, Qw='*fp32', G='*fp32', Rstd='*fp32', Probs='*fp32', dS=('*bf16',)*nb, dP=partial, dQpart='*fp32', N='i32', scale='fp32', **dict.fromkeys(const, 'constexpr'))
    # Aligned allocations and N=32768 divisible by 16, same as runtime specialization.
    attrs = {}
    for i,ty in enumerate(sig.values()):
        if isinstance(ty,tuple):
            for j in range(nb): attrs[i,j] = [['tt.divisibility',16]]
        elif ty.startswith('*') or i==9: attrs[i,] = [['tt.divisibility',16]]
    k = triton.compile(ASTSource(fn, sig, const, attrs), target=GPUTarget('cuda',90,32), options={'num_warps':nw})
    # Reassemble Triton's emitted PTX with the backend's own assembler and normal optimization flags.
    stem = H/'asm'/f'{name}-{nb}-{nq}-{tiles}-{nw}'
    stem.parent.mkdir(exist_ok=True)
    ptx = stem.with_suffix('.ptx'); ptx.write_text(k.asm['ptx'])
    log = subprocess.run([get_ptxas(90).path,'-lineinfo','-v','--gpu-name=sm_90a',ptx,'-o',os.devnull],check=True,capture_output=True,text=True).stderr
    stem.with_suffix('.log').write_text(log)
    frame, st, ld = map(int,re.search(r'(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads',log).groups())
    regs = int(re.search(r'Used (\d+) registers',log)[1]); shared = k.metadata.shared
    return dict(name=name,NB=nb,NQ=nq,TILES=tiles,warps=nw,regs=regs,shared=shared,frame=frame,spill_st=st,spill_ld=ld)

if __name__=='__main__':
    assert hashlib.sha256((H/'stock.py').read_bytes()).hexdigest()=='f7cb5d7e12a8f30ccb6e15dbe93081d3c1dc31be4d3876e0beb8580fa36c25e5'
    print(triton.__version__,subprocess.check_output([get_ptxas(90).path,'--version'],text=True),flush=True)
    if sys.argv[1:]==['controls']:
        for name,nw in [('local',8),('chunk',4)]:
            print(json.dumps(compile_one(name,4,3,4,nw)),flush=True)
        sys.exit(0)
    assert len(sys.argv)==1
    for nb,nq in [(4,3),(4,1)]:
        for t in [16,4]:
            for name in ['stock','local']:
                print(json.dumps(compile_one(name,nb,nq,t)),flush=True)
