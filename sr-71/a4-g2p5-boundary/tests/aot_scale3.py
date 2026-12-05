import sys, os, subprocess, glob, tempfile
sys.path.insert(0, sys.argv[1])
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
import inkling_static_sconv as SS
for has_res in (True, False):
    sig = {"X_ptr": "*bf16", "W_ptr": "*fp32", "S1_ptr": "*fp32", "S2_ptr": "*fp32", "S3_ptr": "*fp32", "SC_ptr": "*fp32",
           "R_ptr": "*bf16", "Y_ptr": "*bf16", "OUT_ptr": "*fp32", "stride_xn": "i32", "stride_s1": "i32", "stride_s2": "i32",
           "stride_s3": "i32", "stride_rn": "i32", "stride_yn": "i32", "stride_on": "i32", "N": "i32", "C": "i32", "inv_sqrt5": "fp32",
           "EXACT_RN": "constexpr", "BLOCK_N": "constexpr", "BLOCK_C": "constexpr", "STORE_Y": "constexpr", "HAS_RES": "constexpr"}
    k = triton.compile(ASTSource(fn=SS._sconv_res_fwd_kernel, signature=sig,
                                 constexprs=dict(EXACT_RN=True, BLOCK_N=SS.FWD_CFG[0], BLOCK_C=SS.FWD_CFG[1], STORE_Y=False, HAS_RES=has_res)),
                       target=GPUTarget("cuda", 90, 64), options={"num_warps": SS.FWD_CFG[2], "num_stages": SS.FWD_CFG[3]})
    ptx = k.asm["ptx"]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "k.ptx"); open(p, "w").write(ptx)
        ptxas = glob.glob(os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/ptxas"))[0]
        r = subprocess.run([ptxas, "-arch=sm_90a", "-v", p, "-o", os.path.join(d, "k.o")], capture_output=True, text=True)
        info = " | ".join(l.split("info    : ")[-1] for l in r.stderr.splitlines() if "registers" in l or "spill" in l)
    print(f"HAS_RES={has_res}: ld.global={ptx.count('ld.global')} st.global={ptx.count('st.global')} fma={ptx.count('fma.rn')} "
          f"mul.rn.f32={ptx.count('mul.rn.f32')} mul.f32={ptx.count('mul.f32')} :: {info}")
