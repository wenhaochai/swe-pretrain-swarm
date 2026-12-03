"""Where does the 1-pass Inkling step go? torch.profiler over sr-69's exp08 model (bench_e2e2's harness) with one
attention variant: CUDA time per step grouped by kernel family, plus the top kernels.

Env: PROF_VARIANT (a bench_e2e2 variant name, default fourier), E2E_SEQ, E2E_DOCS, E2E_CKPT, PROF_STEPS (default 3).
Prints `[prof] {...}` json lines.
"""
import json
import os
import re
import time

import torch

import bench_e2e2 as B

FAMILIES = [   # first match wins; patterns on the CUDA kernel name
    ("attn_fa3", r"flash|fmha|FlashAttn"),
    ("attn_triton", r"_fwd_kernel|_bwd_dq_kernel|_bwd_dkv_kernel|_band|attn"),
    ("gemm", r"gemm|cutlass|sm90_xmma|nvjet|cublas|wgmma"),
    ("inductor", r"^triton_|fused_"),
    ("reduce", r"reduce|softmax|norm|cross_entropy|nll|logsumexp"),
    ("copy_cast", r"copy|cast|cat|index|gather|scatter|pad|fill|memset|Memcpy|memcpy"),
    ("elementwise", r"elementwise|vectorized|unrolled"),
]


def family(name):
    for fam, pat in FAMILIES:
        if re.search(pat, name):
            return fam
    return "other"


def main():
    dev = torch.device("cuda")
    v = os.environ.get("PROF_VARIANT", "fourier")
    T = int(os.environ.get("E2E_SEQ", "32768"))
    docs = os.environ.get("E2E_DOCS", "4")
    ckpt = os.environ.get("E2E_CKPT", "split")
    n_prof = int(os.environ.get("PROF_STEPS", "3"))
    c = dict(B.M.CONFIG, loop_num_passes=1, seq_len=T, checkpoint_loop=ckpt != "none",
             split_checkpoint_loop=ckpt == "split")
    B.M.compile_blocks()
    torch.manual_seed(0)
    model = B.M.Inkling2Mini(c).to(dev)
    model.init_weights(0)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, fused=True)
    B.M.inkling_attn_fused = B.make_attn(v)

    def step(i):
        ids, cu, mx = B.batch(i, T, docs, c["vocab"], dev, c["eos_id"])
        loss = B.loss_fn(model, ids, cu, mx)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    for i in range(4):
        step(i)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(4, 8):
        step(i)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / 4 * 1e3
    acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=acts) as prof:
        for i in range(8, 8 + n_prof):
            step(i)
        torch.cuda.synchronize()
    per = {}
    for e in prof.key_averages():
        if e.device_type != torch.autograd.DeviceType.CUDA:   # kernels only; CPU ops would double count
            continue
        t = getattr(e, "device_time_total", None) or getattr(e, "cuda_time_total", 0)
        per[e.key] = per.get(e.key, 0.0) + t / 1e3 / n_prof
    fams = {}
    for k, t in per.items():
        fams[family(k)] = fams.get(family(k), 0.0) + t
    tot = sum(per.values())
    out = {"variant": v, "tag": f"T{T}_docs{docs}_{ckpt}", "step_ms_wall": round(ms, 1),
           "gpu_ms_per_step": round(tot, 1), "families_ms": {k: round(x, 1) for k, x in sorted(fams.items(),
                                                                                         key=lambda kv: -kv[1])}}
    print("[prof] " + json.dumps(out), flush=True)
    top = sorted(per.items(), key=lambda kv: -kv[1])[:25]
    print("[prof] " + json.dumps({"variant": v, "top": [[k[:90], round(t, 2), family(k)] for k, t in top]}), flush=True)


if __name__ == "__main__":
    main()
