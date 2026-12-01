"""Offline SM90 compilation only; does not launch or measure a GPU kernel."""
import re,subprocess,sys,tempfile
from triton.backends.nvidia.compiler import get_ptxas,sm_arch_from_capability
from pathlib import Path
from triton.compiler import ASTSource,compile
from triton.backends.compiler import GPUTarget
sys.path.insert(0,str(Path(__file__).resolve().parent));import model as M
fn=M._inkling_attn_fwd_kernel;c=M.CONFIG
sweep="--launch-sweep" in sys.argv
for sliding in (False,True):
    arms=[(64,False,w,s) for w in (4,8) for s in (1,2,3)] if sweep else [(64,False,4,2),((32,False,4,2) if "--query32" in sys.argv else (64,True,4,2))]
    for bm,interior,warps,stages in arms:
        const=dict(H=c['heads'],GQA_GROUPS=c['heads']//c['kv_heads'],HD=c['head_dim'],REL_EXTENT=c['rel_extent'],WINDOW=c['sliding_window_size'],IS_SLIDING=sliding,BLOCK_M=bm,BLOCK_N=64,INTERIOR=interior)
        types=['*bf16']*4+['*fp32','*i32','*bf16','*fp32']+['i32']*8+['fp32']+['constexpr']*len(const)
        # T2048, fresh contiguous tensors: pointers, q/k/rel strides and N aligned;
        # sink row stride is H=6. These are assumptions, not a captured JIT signature.
        attrs={(i,):[['tt.divisibility',16]] for i in (*range(14),15)} if '--aligned' in sys.argv else {}
        src=ASTSource(fn,dict(zip(fn.arg_names,types,strict=True)),const,attrs);out=compile(src,target=GPUTarget('cuda',90,32),options=dict(num_warps=warps,num_stages=stages))
        print(sliding,interior,'query rows',bm,'warps/stages',warps,stages,'cubin bytes',len(out.asm['cubin']),flush=True)
        if '--resources' in sys.argv:
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'kernel.ptx';path.write_text(out.asm['ptx'])
                proc=subprocess.run([get_ptxas(90).path,'-lineinfo','-v','--gpu-name='+sm_arch_from_capability(90),str(path),'-o',str(path.with_suffix('.o'))],capture_output=True,text=True,check=True)
                print(proc.stderr.strip());regs=int(re.search(r'Used (\d+) registers',proc.stderr)[1]);static=int((re.findall(r'(\d+) bytes smem',proc.stderr) or [0])[0]);shared=static+out.metadata.shared
                # H100 SM: 64K registers, 256-register allocation units per warp,
                # 228 KiB shared, 64 warps. Upper bound ignores other constraints.
                reg_blocks=65536//(warps*((32*regs+255)//256)*256)
                blocks=min(reg_blocks,64//warps,233472//max(1,shared))
                print('dynamic shared bytes',out.metadata.shared,'static shared bytes',static,'resource ceiling CTAs/SM',blocks,'resident warp ceiling',blocks*warps,flush=True)
