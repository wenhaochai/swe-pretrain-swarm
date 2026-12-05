import sys, os, subprocess, glob, tempfile
sys.path.insert(0, sys.argv[1])
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
import inkling_static_sconv as SS
for gdt in ("*fp32", "*bf16"):
    sig = {"GO_ptr": gdt, "Y_ptr": "*bf16", "X_ptr": "*bf16", "W_ptr": "*fp32", "SC_ptr": "*fp32",
           "S1_ptr": "*fp32", "S2_ptr": "*fp32", "S3_ptr": "*fp32", "DX_ptr": "*bf16", "DW_PART_ptr": "*fp32",
           "DSC_PART_ptr": "*fp32", "stride_gn": "i32", "stride_yn": "i32", "stride_xn": "i32", "stride_s1": "i32",
           "stride_s2": "i32", "stride_s3": "i32", "stride_dxn": "i32", "N": "i32", "C": "i32", "scale": "fp32",
           "ROWS": "constexpr", "BLOCK_C": "constexpr"}
    for name, (rows, bc, nw, ns) in SS.RES_BWD_VARIANTS.items():
        k = triton.compile(ASTSource(fn=SS._sconv_res_bwd_scan_kernel, signature=sig, constexprs=dict(ROWS=rows, BLOCK_C=bc)),
                           target=GPUTarget("cuda", 90, 64), options={"num_warps": nw, "num_stages": ns})
        ttir = k.asm["ttir"]
        fors = [l.strip() for l in ttir.splitlines() if "scf.for" in l]
        yields = [l.strip() for l in ttir.splitlines() if "scf.yield" in l]
        nyield = yields[0].count("%") if yields else -1
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "k.ptx"); open(p, "w").write(k.asm["ptx"])
            ptxas = glob.glob(os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/ptxas"))[0]
            r = subprocess.run([ptxas, "-arch=sm_90a", "-v", p, "-o", os.path.join(d, "k.o")], capture_output=True, text=True)
            info = " | ".join(l.split("info    : ")[-1] for l in r.stderr.splitlines() if "registers" in l or "spill" in l)
        print(f"{gdt} {name}: loops={len(fors)} yield_vals={nyield} :: {info}")
