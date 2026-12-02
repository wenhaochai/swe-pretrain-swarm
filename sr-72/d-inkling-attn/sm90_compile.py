import sys, re, triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
sys.path.insert(0, "/workspace/dattn")
import inkling_attn_fused as F
tgt = GPUTarget("cuda", 90, 32)
ptr = lambda t: "*" + t
def run(fn, sig, const, nw, ns):
    src = ASTSource(fn=fn, signature=sig, constexprs=const)
    k = triton.compile(src, target=tgt, options={"num_warps": nw, "num_stages": ns})
    meta = k.metadata
    print(fn.fn.__name__, "ok", "shared", meta.shared, "regs?", getattr(k, "n_regs", None), flush=True)
    return k
dt = sys.argv[1] if len(sys.argv) > 1 else "bf16"
mode = sys.argv[2] if len(sys.argv) > 2 else "tile"   # BIAS_MODE: tile | mat | hyb
mat = mode == "mat"
tiles = [(64, 64, 8, 2), (32, 64, 8, 2), (32, 64, 4, 2), (32, 32, 4, 2)] + ([(128, 64, 8, 2), (64, 64, 4, 2)] if mat else [])
for sl in (True, False):
  for (BM, BN, nw, ns) in tiles:
    common = dict(GQA=3, HD=64, DR=16, REL=1024, WINDOW=1024, IS_SLIDING=sl, BM=BM, BN=BN,
                  LAGW=triton.next_power_of_2(BM + BN), MAT=mat)
    names = F._fwd_kernel.arg_names
    def sig_of(fn, types):
        s = {}
        for n in fn.arg_names:
            if n in common or n == "DENSE_DRL": s[n] = "constexpr"
            else: s[n] = types.get(n, "i32")
        return s
    T = {"Q": ptr(dt), "K": ptr(dt), "V": ptr(dt), "R": ptr(dt), "P": "*fp32", "SINK": "*fp32", "DS": "*i32",
         "KVLO": "*i32", "OUT": ptr(dt), "LSE": "*fp32", "sm_scale": "fp32", "DO": ptr(dt), "DELTA": "*fp32",
         "DQ": ptr(dt), "DR_OUT": ptr(dt), "DPS": "*fp32", "DE": "*i32", "QHI": "*i32", "DK": ptr(dt), "DV": ptr(dt),
         "RL": ptr(dt), "DRL": ptr(dt)}
    print("sliding", sl, (BM, BN, nw, ns), mode)
    for fn in (F._fwd_kernel, F._bwd_dq_kernel, F._bwd_dkv_kernel):
        c = {n: common[n] for n in fn.arg_names if n in common}
        if fn is F._bwd_dq_kernel and mode == "hyb":
            c["DENSE_DRL"] = True
        k = run(fn, sig_of(fn, T), c, nw, ns)
        open("/tmp/k.cubin", "wb").write(k.asm["cubin"])
        import subprocess, os
        cu = os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/cuobjdump")
        r = subprocess.run([cu, "-res-usage", "/tmp/k.cubin"], capture_output=True, text=True).stdout
        print("   ", " ".join(re.findall(r"(REG:\d+|STACK:\d+|LOCAL:\d+)", r)), flush=True)
