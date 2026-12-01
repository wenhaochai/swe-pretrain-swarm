"""Offline BF16 SM90a resource screen, not a backward launch or throughput test."""
import json,re,subprocess,sys,tempfile
from pathlib import Path
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import get_ptxas,sm_arch_from_capability
from triton.compiler import ASTSource,compile
sys.path.insert(0,str(Path(__file__).resolve().parent));import model as M

for name,fn,last in [('dq_drel',M._inkling_attn_bwd_dq_drel_kernel,'*fp32'),('dkv',M._inkling_attn_bwd_dkv_kernel,'*bf16')]:
    for sliding in (False,True):
        const=dict(GQA_GROUPS=3,HD=64,REL_EXTENT=1024,WINDOW=1024,IS_SLIDING=sliding,BLOCK_M=64,BLOCK_N=64)
        types=['*bf16']*5+['*fp32','*fp32','*i32','*bf16',last]+['i32']*8+['fp32']+['constexpr']*len(const)
        # Ten pointers, six Q/K/rel strides and N. LSE row stride H=6 is unaligned.
        attrs={(i,):[['tt.divisibility',16]] for i in (*range(16),17)}
        src=ASTSource(fn,dict(zip(fn.arg_names,types,strict=True)),const,attrs)
        for warps in (4,8):
            out=compile(src,target=GPUTarget('cuda',90,32),options=dict(num_warps=warps,num_stages=2))
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)/'backward.ptx';p.write_text(out.asm['ptx'])
                log=subprocess.run([get_ptxas(90).path,'-lineinfo','-v','--gpu-name='+sm_arch_from_capability(90),str(p),'-o',str(p.with_suffix('.o'))],check=True,capture_output=True,text=True).stderr
            regs=int(re.search(r'Used (\d+) registers',log)[1]);store,load=map(int,re.search(r'(\d+) bytes spill stores, (\d+) bytes spill loads',log).groups());static=int((re.findall(r'(\d+) bytes smem',log) or [0])[0]);shared=static+out.metadata.shared
            blocks=min(65536//(warps*((regs*32+255)//256)*256),64//warps,233472//max(shared,1))
            print(json.dumps(dict(kernel=name,sliding=sliding,warps=warps,regs=regs,spill_store=store,spill_load=load,shared=shared,block_ceiling=blocks,warp_ceiling=warps*blocks)),flush=True)
