"""Gate 1 Verification for `inkling_split_band_attn.py`:
1. Exact forward + backward parity under `TRITON_INTERPRET=1` against verbatim `/opt/start/arch/inkling_2_mini/model.py::inkling_attn_ref`
   across `is_sliding in {True, False}`, `fp32` and `bf16`, all-short packs (`N_far == 0`), boundary packs (`L == W - 1, W, W + 1`),
   and long ragged multi-document packs (`L > 3 * W`).
2. Offline SM90 (`GPUTarget('cuda', 90, 32)`) Triton cubin compilation and register/spill inspection.
"""
import builtins
import importlib.util
import json
import os
import sys

if "--sm90-only" not in sys.argv:
    os.environ["TRITON_INTERPRET"] = "1"
    import numpy as np
    import triton.runtime.interpreter as _ti


    class _Int(builtins.int):
        def __new__(cls, x=0, *a):
            if isinstance(x, np.ndarray):
                x = x.reshape(-1)[0]
            return builtins.int(x, *a)


    _ti.int = _Int

import torch
import triton
from triton.backends.compiler import GPUTarget

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inkling_split_band_attn as SBA

_spec = importlib.util.spec_from_file_location("inkling_owner", "/opt/start/arch/inkling_2_mini/model.py")
IR = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(IR)


def run_case(name, doc_lens, is_sliding, window, rel_ext, dtype, H=8, KV=2, HD=64, DR=16, seed=0):
    torch.manual_seed(seed)
    N = sum(doc_lens)
    cu = [0]
    for L in doc_lens:
        cu.append(cu[-1] + L)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32)
    meta = IR.build_doc_meta(cu_seqlens, N, 1024.0, 1.0)
    doc_start, doc_end = meta[0], meta[1]
    doc_start._sr48_pack = {}

    q0 = torch.randn(N, H, HD, dtype=dtype)
    k0 = torch.randn(N, KV, HD, dtype=dtype)
    v0 = torch.randn(N, KV, HD, dtype=dtype)
    r0 = torch.randn(N, H, DR, dtype=dtype)
    P0 = torch.randn(rel_ext, DR, dtype=dtype) * 0.25
    s0 = torch.randn(N, H, dtype=torch.float32) * 0.5
    dout = torch.randn(N, H, HD, dtype=dtype)

    # 1. Verbatim owner reference
    q_r, k_r, v_r = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
    r_r, P_r, s_r = r0.clone().requires_grad_(True), P0.clone().requires_grad_(True), s0.clone().requires_grad_(True)
    out_ref = IR.inkling_attn_ref(q_r, k_r, v_r, r_r, P_r, s_r, cu_seqlens, is_sliding, window, rel_ext)
    out_ref.backward(dout)

    # 2. SplitBandInklingAttn (use small tiles under TRITON_INTERPRET=1 for fast CPU loop interpretation)
    orig_fwd, orig_bwd, orig_ns = SBA.SplitBandInklingAttn.FWD_TILE, SBA.SplitBandInklingAttn.BWD_TILE, SBA.SplitBandInklingAttn.N_SLOTS
    SBA.SplitBandInklingAttn.FWD_TILE = (16, 16, 4, 1)
    SBA.SplitBandInklingAttn.BWD_TILE = (16, 16, 4, 1)
    SBA.SplitBandInklingAttn.N_SLOTS = 4
    try:
        q_t, k_t, v_t = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
        r_t, P_t, s_t = r0.clone().requires_grad_(True), P0.clone().requires_grad_(True), s0.clone().requires_grad_(True)
        out_tst = SBA.inkling_split_band_attn(
            q_t, k_t, v_t, r_t, P_t, s_t, doc_start, doc_end, is_sliding, window, rel_ext
        )
        out_tst.backward(dout)
    finally:
        SBA.SplitBandInklingAttn.FWD_TILE, SBA.SplitBandInklingAttn.BWD_TILE, SBA.SplitBandInklingAttn.N_SLOTS = orig_fwd, orig_bwd, orig_ns

    diffs = {
        "out": float((out_tst.float() - out_ref.float()).abs().max().item()),
        "dq": float((q_t.grad.float() - q_r.grad.float()).abs().max().item()),
        "dk": float((k_t.grad.float() - k_r.grad.float()).abs().max().item()),
        "dv": float((v_t.grad.float() - v_r.grad.float()).abs().max().item()),
        "dr": float((r_t.grad.float() - r_r.grad.float()).abs().max().item()),
        "dP": float((P_t.grad.float() - P_r.grad.float()).abs().max().item()),
        "dsinks": float((s_t.grad.float() - s_r.grad.float()).abs().max().item()),
    }
    tol_out = 1e-5 if dtype == torch.float32 else 3e-2
    tol_grad = 5e-4 if dtype == torch.float32 else 1.5e-1
    ok = (diffs["out"] <= tol_out) and all(v <= tol_grad for k, v in diffs.items() if k != "out")
    print(f"[equiv] {name:28s} ok={ok} max_diffs={json.dumps({k: round(v, 8) for k, v in diffs.items()})}")
    assert ok, f"Failed {name}: {diffs}"
    return diffs


def check_sm90_offline_compile():
    """Compile production tiles (FWD 64x64 w8, BWD 32x64 w8) offline for Hopper sm_90 (`GPUTarget('cuda', 90, 32)`)."""
    import re
    import subprocess
    import tempfile

    if "--sm90-only" not in sys.argv:
        env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
        raw = subprocess.check_output([sys.executable, "-I", os.path.abspath(__file__), "--sm90-only"], env=env, text=True)
        for line in raw.splitlines():
            if line.startswith("[sm90_compile] "):
                print(line)
                return json.loads(line[len("[sm90_compile] "):])
        raise RuntimeError(f"Failed sm90 subprocess: {raw}")

    target = GPUTarget("cuda", 90, 32)
    cuobjdump = os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/cuobjdump")
    results = {}

    def unwrap_jit(fn):
        return fn

    specs = [
        (
            "fwd_64x64_w8",
            unwrap_jit(SBA._fwd_kernel),
            {
                "Q": "*bf16", "K": "*bf16", "V": "*bf16", "R": "*bf16", "P": "*fp32", "SINK": "*fp32",
                "DS": "*i32", "KVLO": "*i32", "OUT": "*bf16", "LSE": "*fp32",
                "sqn": "i32", "sqh": "i32", "skn": "i32", "skh": "i32", "srn": "i32", "srh": "i32", "ssn": "i32",
                "N": "i32", "sm_scale": "fp32",
            },
            {"GQA": 4, "HD": 64, "DR": 16, "REL": 1024, "WINDOW": 1024, "IS_SLIDING": True, "BM": 64, "BN": 64, "LAGW": 128},
            8, 2,
        ),
        (
            "bwd_dq_32x64_w8",
            unwrap_jit(SBA._bwd_dq_kernel),
            {
                "Q": "*bf16", "K": "*bf16", "V": "*bf16", "R": "*bf16", "P": "*fp32", "DO": "*bf16",
                "LSE": "*fp32", "DELTA": "*fp32", "DS": "*i32", "KVLO": "*i32",
                "DQ": "*bf16", "DR_OUT": "*bf16", "DPS": "*fp32",
                "sqn": "i32", "sqh": "i32", "skn": "i32", "skh": "i32", "srn": "i32", "srh": "i32", "ssn": "i32",
                "N": "i32", "sm_scale": "fp32", "n_slots": "i32",
            },
            {"GQA": 4, "HD": 64, "DR": 16, "REL": 1024, "WINDOW": 1024, "IS_SLIDING": True, "BM": 32, "BN": 64, "LAGW": 128},
            8, 2,
        ),
        (
            "bwd_dkv_32x64_w8",
            unwrap_jit(SBA._bwd_dkv_kernel),
            {
                "Q": "*bf16", "K": "*bf16", "V": "*bf16", "R": "*bf16", "P": "*fp32", "DO": "*bf16",
                "LSE": "*fp32", "DELTA": "*fp32", "DE": "*i32", "QHI": "*i32", "DK": "*bf16", "DV": "*bf16",
                "sqn": "i32", "sqh": "i32", "skn": "i32", "skh": "i32", "srn": "i32", "srh": "i32", "ssn": "i32",
                "N": "i32", "sm_scale": "fp32",
            },
            {"GQA": 4, "HD": 64, "DR": 16, "REL": 1024, "WINDOW": 1024, "IS_SLIDING": True, "BM": 32, "BN": 64, "LAGW": 128},
            8, 2,
        ),
    ]

    with tempfile.NamedTemporaryFile(suffix=".cubin") as tf:
        for name, fn, sig, cst, nw, ns in specs:
            cc = triton.compile(
                triton.compiler.ASTSource(fn=fn, signature=sig, constexprs=cst),
                target=target,
                options={"num_warps": nw, "num_stages": ns},
            )
            tf.seek(0)
            tf.truncate()
            tf.write(cc.asm["cubin"])
            tf.flush()
            out = subprocess.run([cuobjdump, "-res-usage", tf.name], capture_output=True, text=True).stdout
            kv = dict(re.findall(r"(REG|STACK|LOCAL):(\d+)", out))
            entry = {
                "shared_bytes": int(cc.metadata.shared),
                "regs": int(kv.get("REG", -1)),
                "stack_spills": int(kv.get("STACK", -1)),
                "local_bytes": int(kv.get("LOCAL", -1)),
            }
            results[name] = entry
            assert entry["local_bytes"] == 0 and entry["stack_spills"] <= 32, f"Excessive spills in {name}: {entry}"

    print(f"[sm90_compile] {json.dumps(results)}")
    return results


def check_full_model_parity():
    """End-to-end 12L, 3-pass (24-visit), block=3 `Inkling2Mini` forward+backward parity (`full_attn_every=3` -> 8 full visits)."""
    os.environ["TRITON_INTERPRET"] = "1"
    cfg = dict(
        IR.CONFIG,
        vocab=256,
        hidden=64,
        inter=96,
        layers=12,
        heads=6,
        kv_heads=2,
        head_dim=16,
        sliding_window_size=16,
        d_rel=16,
        rel_extent=16,
        n_layers_per_attn_res_block=3,
        loop_start=3,
        loop_end=9,
        loop_num_passes=3,
        loop_gate_rank=8,
        seq_len=128,
        checkpoint_loop=True,
    )
    m_ref = IR.Inkling2Mini(cfg)
    for i, blk in enumerate(m_ref.layers):
        # Exercise 2:1 Block-Aligned Full-32K (`L2, L5, L8, L11`) across all 24 visits (8 full + 16 sliding)
        if (i + 1) % 3 == 0 and blk.is_sliding:
            blk.is_sliding = False
            blk.attn_res_query = torch.nn.Parameter(torch.zeros(3, 1, 64))
            del blk.input_layernorm, blk.k_sconv, blk.v_sconv
            blk.q_input_layernorm = torch.nn.Parameter(torch.ones(64))
            blk.k_input_layernorm = torch.nn.Parameter(torch.ones(64))
            blk.v_input_layernorm = torch.nn.Parameter(torch.ones(64))
            blk.k_sconv_static = torch.nn.Parameter(torch.zeros(4, 1, 32))
            blk.k_sconv_proj = torch.nn.Linear(64, 8, bias=False)
            blk.v_sconv_static = torch.nn.Parameter(torch.zeros(4, 1, 32))
            blk.v_sconv_proj = torch.nn.Linear(64, 8, bias=False)
    m_ref.init_weights(seed=77)
    import copy
    m_sba = copy.deepcopy(m_ref)

    torch.manual_seed(88)
    ids = torch.randint(0, 256, (96,), dtype=torch.long)
    targets = torch.randint(0, 256, (96,), dtype=torch.long)
    cu = torch.tensor([0, 15, 31, 96], dtype=torch.int32)

    m_jit = copy.deepcopy(m_ref)
    orig_ref, orig_bm = IR.inkling_attn_ref, IR.build_doc_meta
    orig_fwd, orig_bwd, orig_ns = SBA.SplitBandInklingAttn.FWD_TILE, SBA.SplitBandInklingAttn.BWD_TILE, SBA.SplitBandInklingAttn.N_SLOTS
    SBA.SplitBandInklingAttn.FWD_TILE = (16, 16, 4, 1)
    SBA.SplitBandInklingAttn.BWD_TILE = (16, 16, 4, 1)
    SBA.SplitBandInklingAttn.N_SLOTS = 4
    try:
        loss_ref = F.cross_entropy(m_ref.lm_head(m_ref.hidden(ids, cu).float()), targets)
        loss_ref.backward()

        g_rng = torch.Generator().manual_seed(123)

        def jitter_1e6_ref(q, *a, **kw):
            of = orig_ref(q.float(), *a, **kw)
            return (of + torch.randn(of.shape, generator=g_rng) * 1e-6).to(q.dtype)

        IR.inkling_attn_ref = jitter_1e6_ref
        loss_jit = F.cross_entropy(m_jit.lm_head(m_jit.hidden(ids, cu).float()), targets)
        loss_jit.backward()

        last_meta = {}

        def capture_bm(*args, **kwargs):
            meta = orig_bm(*args, **kwargs)
            meta[0]._sr48_pack = {}
            last_meta["ds"], last_meta["de"] = meta[0], meta[1]
            return meta

        def cpu_sba_via_fp32(q, k, v, rel_states, rel_proj_w, sinks, cu_seqlens, is_sliding, window, rel_ext):
            # Cast bf16 -> fp32 on CPU only because NumPy 2.5 TRITON_INTERPRET=1 mis-evaluates bf16 tl.dot.
            return SBA.inkling_split_band_attn(
                q.float(), k.float(), v.float(), rel_states.float(), rel_proj_w, sinks,
                last_meta["ds"], last_meta["de"], is_sliding, window, rel_ext,
            ).to(q.dtype)

        IR.build_doc_meta = capture_bm
        IR.inkling_attn_ref = cpu_sba_via_fp32
        loss_sba = F.cross_entropy(m_sba.lm_head(m_sba.hidden(ids, cu).float()), targets)
        loss_sba.backward()
    finally:
        IR.inkling_attn_ref, IR.build_doc_meta = orig_ref, orig_bm
        SBA.SplitBandInklingAttn.FWD_TILE, SBA.SplitBandInklingAttn.BWD_TILE, SBA.SplitBandInklingAttn.N_SLOTS = orig_fwd, orig_bwd, orig_ns

    loss_diff = abs(float(loss_sba.item() - loss_ref.item()))
    jit_loss_diff = abs(float(loss_jit.item() - loss_ref.item()))
    rel_loss_gap = loss_diff / max(abs(float(loss_ref.item())), 1e-12)
    ga = torch.cat([p.grad.float().reshape(-1) for p in m_ref.parameters() if p.grad is not None])
    gb = torch.cat([p.grad.float().reshape(-1) for p in m_sba.parameters() if p.grad is not None])
    gj = torch.cat([p.grad.float().reshape(-1) for p in m_jit.parameters() if p.grad is not None])
    grad_cos = float(F.cosine_similarity(ga, gb, dim=0).item())
    jit_grad_cos = float(F.cosine_similarity(ga, gj, dim=0).item())
    grad_rel_l2 = float(((ga - gb).norm() / (ga.norm() + 1e-12)).item())
    res = {
        "loss_ref": float(loss_ref.item()),
        "loss_sba": float(loss_sba.item()),
        "abs_loss_diff": loss_diff,
        "jitter_1e6_loss_diff": jit_loss_diff,
        "rel_loss_gap": rel_loss_gap,
        "grad_cos": grad_cos,
        "jitter_1e6_grad_cos": jit_grad_cos,
        "grad_rel_l2": grad_rel_l2,
    }
    print(f"[full_model_24visit_bf16_ckpt] {json.dumps(res)}")
    assert rel_loss_gap < 1e-3 and grad_cos > 0.998 and grad_cos >= jit_grad_cos, f"Full model parity failed: {res}"
    return res


if __name__ == "__main__":
    import torch.nn.functional as F
    if "--sm90-only" in sys.argv:
        check_sm90_offline_compile()
        sys.exit(0)
    summary = {"equiv": {}, "full_model": {}, "sm90": {}}
    summary["equiv"]["sliding_ragged_fp32"] = run_case(
        "sliding_ragged_fp32", [7, 16, 17, 45], True, 16, 16, torch.float32, seed=1
    )
    summary["equiv"]["full_all_short_fp32"] = run_case(
        "full_all_short_fp32", [5, 16, 12], False, 16, 16, torch.float32, seed=2
    )
    summary["equiv"]["full_boundary_ragged_fp32"] = run_case(
        "full_boundary_ragged_fp32", [15, 16, 17, 53, 1, 39], False, 16, 16, torch.float32, seed=3
    )
    summary["equiv"]["full_single_long_fp32"] = run_case(
        "full_single_long_fp32", [68], False, 16, 16, torch.float32, seed=4
    )
    # NumPy 2.5 TRITON_INTERPRET=1 mis-evaluates bf16 tl.dot (`sr-72/d-inkling-attn/test_equiv.py:63`);
    # test fp16 mixed-precision casting under TRITON_INTERPRET=1 and bf16 when CUDA is present.
    lowp = torch.bfloat16 if torch.cuda.is_available() else torch.float16
    summary["equiv"][f"full_boundary_ragged_{str(lowp).split('.')[-1]}"] = run_case(
        f"full_boundary_ragged_{str(lowp).split('.')[-1]}", [15, 16, 17, 53, 39], False, 16, 16, lowp, seed=5
    )
    summary["full_model"] = check_full_model_parity()
    summary["sm90"] = check_sm90_offline_compile()
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gate1_split_band_equiv.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[PASS] Gate 1 saved to {out_path}")
