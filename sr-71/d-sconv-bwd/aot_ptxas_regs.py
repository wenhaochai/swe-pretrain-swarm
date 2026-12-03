import sys, subprocess, os, tempfile, itertools
sys.path.insert(0, "/workspace/exp_sb")
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
import inkling_static_sconv as S
tgt = GPUTarget("cuda", 90, 64)
PTXAS = os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/ptxas")
base = {"DY_ptr": "*bf16", "X_ptr": "*bf16", "W_ptr": "*fp32", "S1_ptr": "*bf16", "S2_ptr": "*bf16", "S3_ptr": "*bf16",
        "DS_ptr": "*i32", "DX_ptr": "*bf16", "DW_PART_ptr": "*fp32",
        "stride_gn": "i32", "stride_xn": "i32", "stride_s1": "constexpr", "stride_s2": "constexpr", "stride_s3": "constexpr", "stride_dxn": "i32",
        "N": "i32", "C": "i32", "scale": "fp32", "USE_DOC_START": "constexpr", "ROWS": "constexpr", "BLOCK_N": "constexpr", "BLOCK_C": "constexpr"}
def go(fn, sig, cx, nw, ns):
    k = triton.compile(ASTSource(fn=fn, signature=sig, constexprs=cx), target=tgt, options={"num_warps": nw, "num_stages": ns})
    with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as f:
        f.write(k.asm["ptx"])
    r = subprocess.run([PTXAS, "-arch=sm_90a", "-v", f.name, "-o", "/dev/null"], capture_output=True, text=True)
    regs = [l.split("Used")[1].split(",")[0].strip() for l in r.stderr.splitlines() if "Used" in l]
    sp = [l.split(",")[1].strip() for l in r.stderr.splitlines() if "spill stores" in l]
    return regs, sp
mode = sys.argv[1]
if mode == "acc":
    for (bn, bc), nw, ns in itertools.product(((8, 64), (16, 64), (8, 128), (16, 128), (32, 64)), (4, 8), (1, 2)):
        cx = dict(USE_DOC_START=False, ROWS=256, BLOCK_N=bn, BLOCK_C=bc, stride_s1=1, stride_s2=1, stride_s3=1)
        print(f"acc2d bn={bn} bc={bc} nw={nw} ns={ns}", *go(S._sconv_bwd_acc2d_kernel, base, cx, nw, ns))
else:
    sig = dict(base); sig.pop("BLOCK_N")
    for bc, nw, ns in ((128, 1, 3), (256, 2, 3), (256, 2, 4), (256, 1, 3), (512, 4, 3), (512, 2, 3), (1024, 4, 3)):
        cx = dict(USE_DOC_START=False, ROWS=64, BLOCK_C=bc, stride_s1=1, stride_s2=1, stride_s3=1)
        print(f"scan bc={bc} nw={nw} ns={ns}", *go(S._sconv_bwd_scan_kernel, sig, cx, nw, ns))
