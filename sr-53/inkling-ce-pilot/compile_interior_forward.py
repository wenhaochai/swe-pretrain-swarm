"""Offline SM90 compilation only; does not launch or measure a GPU kernel."""
import sys
from pathlib import Path
from triton.compiler import ASTSource,compile
from triton.backends.compiler import GPUTarget
sys.path.insert(0,str(Path(__file__).resolve().parent));import model as M
fn=M._inkling_attn_fwd_kernel;c=M.CONFIG
for sliding in (False,True):
    for interior in (False,True):
        const=dict(H=c['heads'],GQA_GROUPS=c['heads']//c['kv_heads'],HD=c['head_dim'],REL_EXTENT=c['rel_extent'],WINDOW=c['sliding_window_size'],IS_SLIDING=sliding,BLOCK_M=64,BLOCK_N=64,INTERIOR=interior)
        types=['*bf16']*4+['*fp32','*i32','*bf16','*fp32']+['i32']*8+['fp32']+['constexpr']*len(const)
        src=ASTSource(fn,dict(zip(fn.arg_names,types,strict=True)),const);out=compile(src,target=GPUTarget('cuda',90,32),options=dict(num_warps=4,num_stages=2))
        print(sliding,interior,'cubin bytes',len(out.asm['cubin']),flush=True)
