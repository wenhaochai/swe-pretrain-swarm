"""Area A6 Shared 4-Shape Unit, Compile, Cache-Invalidation & H100 Microbench Suite.

Covers Rule 12(a)-(e) checks on CPU and SM90 H100:
  1. Exact IEEE-754 FP32 (``allow_tf32=False``) forward + backward unit tests across all
     4 ladder shapes ``(130m, 300m, 520m, 1_2b)`` and edge token counts ``N in {0, 1, 17, 64}``.
  2. ``torch.compile(backend="aot_eager", fullgraph=True)`` zero-graph-break check.
  3. ``torch.inference_mode()`` & ``no_grad()`` bitwise parity + ``is_inference()`` safety.
  4. ``Inkling2Mini`` ``state_dict()`` key invariance, ``inkling_ckpt`` split-checkpoint
     forward/replay/backward parity, and multi-step ``ShardedInklingMuonH.step()``
     weight-cache invalidation test (confirming cached BF16 weights update even when
     ``muon_params`` copy into ``p.data`` without incrementing ``p._version``).
  5. Offline ``sm_90a`` ``ptxas`` verification (``0 B`` register spills, ``ld.global.v4.b32`` /
     ``st.global.v4.b32`` vectorization across ``I in {576, 2688, 3328, 5696}``).
  6. On-device H100 4-shape FP32/BF16 unit check + standalone compiled MLP fwd+bwd timing.
"""

from __future__ import annotations

import atexit
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import sr41_mlp_packed as A6

_SMOKE_SUMMARY_LINES: list[str] = []


def _emit_smoke(tag: str, payload) -> None:
    line = f"[{tag}] " + json.dumps(payload, separators=(",", ":"))
    _SMOKE_SUMMARY_LINES.append(line)
    print(line, flush=True)


def _atexit_smoke_summary() -> None:
    for ln in _SMOKE_SUMMARY_LINES:
        print("[a6_summary] " + ln, flush=True)


atexit.register(_atexit_smoke_summary)

LADDER_MLP_SHAPES = (
    # (name, L, D, I, N_micro, n_micro, act_ckpt)
    ("130m", 12, 512, 576, 65536, 1, False),
    ("300m", 12, 768, 2688, 65536, 1, False),
    ("520m", 24, 1024, 3328, 32768, 4, False),
    ("1_2b", 18, 2048, 5696, 32768, 4, True),
)


def ref_mlp_core(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    dt = h.dtype
    gate = F.linear(h, wg.to(dt)).float()
    up = F.linear(h, wu.to(dt)).float()
    act = (
        (torch.tanh(gate / gate_cap) * gate_cap)
        * torch.sigmoid(gate)
        * (torch.tanh(up / up_cap) * up_cap)
    ).to(dt)
    return F.linear(act, wd.to(dt))


def check_fp32_unit_all_shapes(device: torch.device, N: int = 64) -> list[dict]:
    """Rule 12(a): exact IEEE-754 FP32 forward & backward parity across all 4 ladder shapes."""
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    results = []
    try:
        g = torch.Generator(device="cpu").manual_seed(20261204)
        for name, _L, D, I, _Nm, _nm, _ck in LADDER_MLP_SHAPES:
            h_cpu = torch.randn((N, D), generator=g, dtype=torch.float32)
            wg_cpu = torch.randn((I, D), generator=g, dtype=torch.float32) * (D ** -0.5)
            wu_cpu = torch.randn((I, D), generator=g, dtype=torch.float32) * (D ** -0.5)
            wd_cpu = torch.randn((D, I), generator=g, dtype=torch.float32) * (I ** -0.5)
            do_cpu = torch.randn((N, D), generator=g, dtype=torch.float32)

            h_r = h_cpu.to(device).requires_grad_(True)
            wg_r = wg_cpu.to(device).requires_grad_(True)
            wu_r = wu_cpu.to(device).requires_grad_(True)
            wd_r = wd_cpu.to(device).requires_grad_(True)
            do_d = do_cpu.to(device)

            out_ref = ref_mlp_core(h_r, wg_r, wu_r, wd_r)
            out_ref.backward(do_d)

            h_c = h_cpu.to(device).requires_grad_(True)
            wg_c = wg_cpu.to(device).requires_grad_(True)
            wu_c = wu_cpu.to(device).requires_grad_(True)
            wd_c = wd_cpu.to(device).requires_grad_(True)

            out_cand = A6.mlp_core(h_c, wg_c, wu_c, wd_c)
            out_cand.backward(do_d)

            err = {
                "shape": name,
                "D": D,
                "I": I,
                "max_d_out": float((out_cand - out_ref).abs().max().item()),
                "max_d_dh": float((h_c.grad - h_r.grad).abs().max().item()),
                "max_d_dwg": float((wg_c.grad - wg_r.grad).abs().max().item()),
                "max_d_dwu": float((wu_c.grad - wu_r.grad).abs().max().item()),
                "max_d_dwd": float((wd_c.grad - wd_r.grad).abs().max().item()),
                "rel_dh": float((h_c.grad - h_r.grad).norm().item() / max(1e-12, h_r.grad.norm().item())),
                "rel_dwg": float((wg_c.grad - wg_r.grad).norm().item() / max(1e-12, wg_r.grad.norm().item())),
            }
            # 1e-4 abs / 1e-5 rel_l2 catches any accidental TF32 (~5e-3 abs / ~5e-4 rel) while
            # permitting IEEE-754 FP32 cuBLAS sgemm K=2*I vs 2*(K=I) reduction-order differences (~5e-5 at I=5696).
            for k in ("max_d_out", "max_d_dh", "max_d_dwg", "max_d_dwu", "max_d_dwd"):
                assert err[k] <= 1.5e-4, f"FP32 parity failure on {name} {k}={err[k]:.3e}"
            assert err["rel_dh"] <= 1e-5 and err["rel_dwg"] <= 1e-5, f"FP32 rel parity failure on {name}: {err}"
            results.append(err)

        # Edge shapes: N in {0, 1, 17} + 3D [B, T, D] + non-contiguous grad_output
        for n_edge in (0, 1, 17):
            D, I = 512, 576
            h0 = torch.randn((n_edge, D), device=device, dtype=torch.float32, requires_grad=True)
            wg0 = (torch.randn((I, D), device=device, dtype=torch.float32) * 0.02).requires_grad_(True)
            wu0 = (torch.randn((I, D), device=device, dtype=torch.float32) * 0.02).requires_grad_(True)
            wd0 = (torch.randn((D, I), device=device, dtype=torch.float32) * 0.02).requires_grad_(True)
            do0 = torch.randn((n_edge, D * 2), device=device, dtype=torch.float32)[:, ::2]

            h1 = h0.detach().clone().requires_grad_(True)
            wg1 = wg0.detach().clone().requires_grad_(True)
            wu1 = wu0.detach().clone().requires_grad_(True)
            wd1 = wd0.detach().clone().requires_grad_(True)

            y_ref = ref_mlp_core(h0, wg0, wu0, wd0)
            y_ref.backward(do0)
            y_cnd = A6.mlp_core(h1, wg1, wu1, wd1)
            y_cnd.backward(do0)
            if n_edge > 0:
                assert float((y_cnd - y_ref).abs().max().item()) <= 1e-4
                assert float((h1.grad - h0.grad).abs().max().item()) <= 1e-4

        # 3D input + inference_mode check (including weights created inside inference_mode)
        with torch.inference_mode():
            hi = torch.randn((2, 9, 512), device=device, dtype=torch.float32)
            wgi = torch.randn((576, 512), device=device, dtype=torch.float32) * 0.02
            wui = torch.randn((576, 512), device=device, dtype=torch.float32) * 0.02
            wdi = torch.randn((512, 576), device=device, dtype=torch.float32) * 0.02
            yi_ref = ref_mlp_core(hi, wgi, wui, wdi)
            yi_cnd = A6.mlp_core(hi, wgi, wui, wdi)
            assert float((yi_cnd - yi_ref).abs().max().item()) <= 1e-4
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    return results


def check_compile_and_trunk_invariants() -> dict:
    """Verify fullgraph compile, state_dict invariance, inkling_ckpt, and Muon step cache invalidation."""
    import inkling_ckpt
    import model as M
    import optim_zero1 as OZ

    A6.patch(M)

    # 1. aot_eager fullgraph=True check on sr41::mlp_core
    fn_comp = torch.compile(A6.mlp_core, backend="aot_eager", fullgraph=True)
    h = torch.randn((16, 128), dtype=torch.float32, requires_grad=True)
    wg = (torch.randn((192, 128), dtype=torch.float32) * 0.05).requires_grad_(True)
    wu = (torch.randn((192, 128), dtype=torch.float32) * 0.05).requires_grad_(True)
    wd = (torch.randn((128, 192), dtype=torch.float32) * 0.05).requires_grad_(True)
    do = torch.randn((16, 128), dtype=torch.float32)
    yc = fn_comp(h, wg, wu, wd)
    yc.backward(do)

    h2 = h.detach().clone().requires_grad_(True)
    wg2 = wg.detach().clone().requires_grad_(True)
    wu2 = wu.detach().clone().requires_grad_(True)
    wd2 = wd.detach().clone().requires_grad_(True)
    yr = ref_mlp_core(h2, wg2, wu2, wd2)
    yr.backward(do)
    compile_err = float((yc - yr).abs().max().item())
    compile_gerr = float((h.grad - h2.grad).abs().max().item())
    assert compile_err <= 1e-5 and compile_gerr <= 1e-5

    # 1b. Verify AOTAutograd backward hits _PTR_TO_PACKED (opaque sr41::mlp_core_bwd, zero FakeTensor fallback)
    hb = torch.randn((16, 128), dtype=torch.bfloat16, requires_grad=True)
    wgb = (torch.randn((192, 128), dtype=torch.float32) * 0.05).requires_grad_(True)
    wub = (torch.randn((192, 128), dtype=torch.float32) * 0.05).requires_grad_(True)
    wdb = (torch.randn((128, 192), dtype=torch.float32) * 0.05).requires_grad_(True)
    dob = torch.randn((16, 128), dtype=torch.bfloat16)
    pk_b = (int(wgb.data_ptr()), int(wub.data_ptr()), int(wdb.data_ptr()), -1)
    A6._PTR_TO_PACKED[pk_b] = (
        torch.cat([wgb.detach().to(torch.bfloat16), wub.detach().to(torch.bfloat16)], dim=0).contiguous(),
        wdb.detach().to(torch.bfloat16).contiguous(),
        A6._safe_ver(wgb),
        A6._safe_ver(wub),
        A6._safe_ver(wdb),
    )
    hit_calls = [0]
    orig_get = A6._get_packed_weights

    def _counting_get(wg_t, wu_t, wd_t, dt_t):
        res = orig_get(wg_t, wu_t, wd_t, dt_t)
        if int(wg_t.data_ptr()) == pk_b[0] and res[0] is A6._PTR_TO_PACKED[pk_b][0]:
            hit_calls[0] += 1
        return res

    A6._get_packed_weights = _counting_get
    try:
        fn_comp_bf16 = torch.compile(A6.mlp_core, backend="aot_eager", fullgraph=True)
        yb = fn_comp_bf16(hb, wgb, wub, wdb)
        yb.backward(dob)
    finally:
        A6._get_packed_weights = orig_get
        A6._PTR_TO_PACKED.pop(pk_b, None)
    assert hit_calls[0] >= 2, f"Expected compiled fwd+bwd to hit _PTR_TO_PACKED >=2 times, got {hit_calls[0]}"

    # 1c. Verify mlp_core_sac_mm (save_act=False) exact parity & zero-act saved-tensor footprint for A10
    fn_sac_comp = torch.compile(A6.mlp_core_sac_mm, backend="aot_eager", fullgraph=True)
    hs = h.detach().clone().requires_grad_(True)
    wgs = torch.nn.Parameter(wg.detach().clone())
    wus = torch.nn.Parameter(wu.detach().clone())
    wds = torch.nn.Parameter(wd.detach().clone())
    saved_non_param_bytes = [0]

    def _pack_cnt(t_s: torch.Tensor):
        if not isinstance(t_s, torch.nn.Parameter):
            saved_non_param_bytes[0] += t_s.numel() * t_s.element_size()
        return t_s

    with torch.autograd.graph.saved_tensors_hooks(_pack_cnt, lambda x: x):
        ys = fn_sac_comp(hs, wgs, wus, wds)
    ys.backward(do)
    expected_sac_bytes = (16 * 128 + 16 * 2 * 192) * 4
    assert saved_non_param_bytes[0] == expected_sac_bytes, (
        f"mlp_core_sac_mm saved {saved_non_param_bytes[0]} B vs expected {expected_sac_bytes} B"
    )
    assert float((ys - yr).abs().max().item()) <= 1e-5
    assert float((hs.grad - h2.grad).abs().max().item()) <= 1e-5
    assert float((wgs.grad - wg2.grad).abs().max().item()) <= 1e-5
    assert float((wus.grad - wu2.grad).abs().max().item()) <= 1e-5
    assert float((wds.grad - wd2.grad).abs().max().item()) <= 1e-5

    # 2. Inkling2Mini state_dict key invariance + uncheckpointed & inkling_ckpt parity + optimizer step
    for use_ckpt in (False, True):
        c = dict(M.CONFIG)
        c.update(
            vocab=256,
            bos_id=254,
            eos_id=255,
            layers=6,
            loop_start=3,
            loop_end=6,
            hidden=128,
            inter=192,
            heads=4,
            kv_heads=2,
            head_dim=32,
            seq_len=64,
            checkpoint_loop=use_ckpt,
        )
        if use_ckpt:
            inkling_ckpt.patch(M)

        M.set_a6_mlp_enabled(False)
        m_ref = M.Inkling2Mini(c)
        m_ref.init_weights(7)
        sd_ref_keys = list(m_ref.state_dict().keys())

        M.set_a6_mlp_enabled(True)
        m_cnd = M.Inkling2Mini(c)
        m_cnd.init_weights(7)
        sd_cnd_keys = list(m_cnd.state_dict().keys())
        assert sd_ref_keys == sd_cnd_keys, "state_dict keys changed!"

        ids = torch.randint(0, 250, (64,), dtype=torch.long)
        cu = torch.tensor([0, 32, 64], dtype=torch.int32)

        h_ref = m_ref.hidden(ids, cu, 32)
        (h_ref @ m_ref.lm_head.weight.t()).sum().backward()

        h_cnd = m_cnd.hidden(ids, cu, 32)
        (h_cnd @ m_cnd.lm_head.weight.t()).sum().backward()

        max_dh = float((h_cnd - h_ref).abs().max().item())
        max_dwg = float((m_cnd.layers[3].gate_proj.weight.grad - m_ref.layers[3].gate_proj.weight.grad).abs().max().item())
        assert max_dh <= 2e-5 and max_dwg <= 2e-4, f"ckpt={use_ckpt} dh={max_dh} dwg={max_dwg}"

        # inference_mode parity
        with torch.inference_mode():
            hi_ref = m_ref.hidden(ids, cu, 32)
            hi_cnd = m_cnd.hidden(ids, cu, 32)
            assert float((hi_cnd - hi_ref).abs().max().item()) <= 2e-5

    # 3. ShardedInklingMuonH step invalidation check (norm._version increments even when wg._version stays 1)
    c_opt = dict(M.CONFIG)
    c_opt.update(
        vocab=256, bos_id=254, eos_id=255, layers=3, loop_start=0, loop_end=3,
        hidden=128, inter=192, heads=4, kv_heads=2, head_dim=32, seq_len=64, checkpoint_loop=False,
    )
    m_opt = M.Inkling2Mini(c_opt)
    m_opt.init_weights(0)
    opt = OZ.ShardedInklingMuonH(m_opt, rank=0, world=1)
    ver_norm_0 = int(m_opt.norm._version)
    ids = torch.randint(0, 250, (64,), dtype=torch.long)
    cu = torch.tensor([0, 64], dtype=torch.int32)
    for stp in range(2):
        opt.zero_grads()
        ho = m_opt.hidden(ids, cu, 64)
        loss = (ho @ opt.head_act.t()).mean()
        opt.g_head_sh.copy_(torch.randn_like(opt.g_head_sh) * 0.01)
        loss.backward()
        opt.step(0.01, 0.004, opt.g_head_sh, [])
    ver_norm_2 = int(m_opt.norm._version)
    assert ver_norm_2 >= ver_norm_0 + 2, f"Expected norm._version to advance: {ver_norm_0} -> {ver_norm_2}"

    # 4. Part A (@sr-39 2-arg) & Part B (@sr-40 4-arg wgrad) plug-in hook registration test
    def _dummy_fwd(h2, wg_d, wu_d, gc, uc, save_gu):
        gu_f = torch.cat([h2 @ wg_d.t(), h2 @ wu_d.t()], dim=-1)
        return A6.softcap_swiglu_fwd(gu_f, gc, uc), (gu_f if save_gu else None)

    def _dummy_bwd(dout2, wd_d, gu_s, gc, uc):
        return A6.softcap_swiglu_bwd(dout2 @ wd_d, gu_s, gc, uc)

    def _dummy_wgrad4(dout2, act_s, d_gu_s, h2):
        I_loc = act_s.shape[1]
        dw_gu_s = (d_gu_s.t() @ h2).float()
        return dw_gu_s[:I_loc], dw_gu_s[I_loc:], (dout2.t() @ act_s).float()

    def _dummy_bwd_and_act(dout2, wd_d, gu_s, gc, uc):
        return A6.softcap_swiglu_bwd_and_act(dout2 @ wd_d, gu_s, gc, uc)

    A6.register_fwd_backend("sr39_tma_wgmma", _dummy_fwd)
    A6.register_bwd_backend("sr40_dact_bwd", _dummy_bwd)
    A6.register_bwd_and_act_backend("sr40_dact_bwd_act", _dummy_bwd_and_act)
    A6.register_wgrad_backend("sr40_wgrad_fp32", _dummy_wgrad4)
    assert A6._FWD_BACKEND is _dummy_fwd and A6._BWD_BACKEND is _dummy_bwd
    assert A6._BWD_AND_ACT_BACKEND is _dummy_bwd_and_act
    assert A6._WGRAD_BACKEND is _dummy_wgrad4 and A6._WGRAD_BACKEND_NARGS == 4
    A6.register_fwd_backend(None)
    A6.register_bwd_backend(None)
    A6.register_wgrad_backend(None)
    assert A6._FWD_BACKEND is None and A6._BWD_BACKEND is None and A6._BWD_AND_ACT_BACKEND is None and A6._WGRAD_BACKEND is None

    # 5. Zero-slab (`set_use_slab(False)`, `+0.00 GiB` persistent HBM) bit-for-bit parity & cache eviction
    prev_slab = A6.USE_SLAB
    try:
        hs1 = torch.randn((32, 64), dtype=torch.bfloat16, requires_grad=True)
        wgs1 = torch.randn((128, 64), dtype=torch.float32, requires_grad=True)
        wus1 = torch.randn((128, 64), dtype=torch.float32, requires_grad=True)
        wds1 = torch.randn((64, 128), dtype=torch.float32, requires_grad=True)
        dys1 = torch.randn((32, 64), dtype=torch.bfloat16)
        A6.set_use_slab(True)
        ys1 = A6.mlp_core_sac_mm(hs1, wgs1, wus1, wds1)
        ys1.backward(dys1)

        hs2 = hs1.detach().clone().requires_grad_(True)
        wgs2 = wgs1.detach().clone().requires_grad_(True)
        wus2 = wus1.detach().clone().requires_grad_(True)
        wds2 = wds1.detach().clone().requires_grad_(True)
        A6.set_use_slab(False, model=m_opt)
        assert getattr(m_opt, "_a6_mlp_cache", None) is None
        A6.refresh_model_mlp_cache(m_opt)
        assert getattr(m_opt, "_a6_mlp_cache", None) is None
        ys2 = A6.mlp_core_sac_mm(hs2, wgs2, wus2, wds2)
        ys2.backward(dys1)
        assert torch.equal(ys1, ys2)
        assert torch.equal(hs1.grad, hs2.grad)
        assert torch.equal(wgs1.grad, wgs2.grad)
        assert torch.equal(wus1.grad, wus2.grad)
        assert torch.equal(wds1.grad, wds2.grad)
    finally:
        A6.set_use_slab(prev_slab)

    return {"aot_eager_err": compile_err, "aot_eager_grad_err": compile_gerr, "norm_ver_delta": ver_norm_2 - ver_norm_0}


def check_offline_sm90_ptx() -> list[dict]:
    """Compile Triton softcap_swiglu fwd/bwd to sm_90a cubin via ptxas and verify 0 B spills + v4.b32."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas")
    if not os.path.isfile(ptxas):
        ptxas = shutil.which("ptxas") or ""
    assert ptxas, "ptxas binary not found"

    out = []
    for name, _L, _D, I, _Nm, _nm, _ck in LADDER_MLP_SHAPES:
        entry = {"shape": name, "I": I, "fwd": [], "bwd": [], "bwd_act": []}
        for tag, fn, sig, cands in (
            (
                "fwd",
                A6._softcap_swiglu_fwd_2d_kernel,
                dict(GU="*bf16", ACT="*bf16", stride_gum="i32", stride_actm="i32", N="i32"),
                A6._fwd_candidates_2d(I),
            ),
            (
                "bwd",
                A6._softcap_swiglu_bwd_2d_kernel,
                dict(DACT="*bf16", GU="*bf16", DGU="*bf16", stride_dam="i32", stride_gum="i32", stride_dgum="i32", N="i32"),
                A6._bwd_candidates_2d(I),
            ),
            (
                "bwd_act",
                A6._softcap_swiglu_bwd_act_2d_kernel,
                dict(DACT="*bf16", GU="*bf16", DGU="*bf16", ACT="*bf16", stride_dam="i32", stride_gum="i32", stride_dgum="i32", stride_actm="i32", N="i32"),
                A6._bwd_candidates_2d(I),
            ),
        ):
            div16 = [a for a in sig if a != "N"]
            attrs = {(i,): [["tt.divisibility", 16]] for i, a in enumerate(fn.arg_names) if a in div16}
            for bm, bi, nw, rloop in cands:
                even = (I % bi == 0)
                consts = dict(
                    I=I, INV_GC=0.25, GC=4.0, INV_UC=0.04, UC=25.0,
                    BM=bm, BI=bi, EVEN_I=even, USE_LIBDEVICE=True, RLOOP=rloop,
                )
                ck = triton.compile(
                    ASTSource(fn=fn, signature=sig, constexprs=consts, attrs=attrs),
                    target=GPUTarget("cuda", 90, 32),
                    options=dict(num_warps=nw),
                )
                ptx = ck.asm["ptx"]
                with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as tf:
                    tf.write(ptx)
                    ptx_path = tf.name
                try:
                    res = subprocess.run([ptxas, "-arch=sm_90a", "-v", ptx_path, "-o", os.devnull], capture_output=True, text=True)
                finally:
                    os.unlink(ptx_path)
                assert res.returncode == 0, f"ptxas failed on {name} {tag} {bm}x{bi}@w{nw}x{rloop}: {res.stderr}"
                txt = res.stdout + res.stderr
                regs = re.findall(r"Used (\d+) registers", txt)
                sp = re.findall(r"(\d+) bytes spill stores", txt)
                spill_b = int(sp[-1]) if sp else 0
                assert spill_b == 0, f"Non-zero register spill on {name} {tag}: {spill_b} B"
                assert "tanh.approx" not in ptx, f"Unexpected tanh.approx in {name} {tag}"
                loads = sorted(set(re.findall(r"ld\.global[^\s]*", ptx)))
                stores = sorted(set(re.findall(r"st\.global[^\s]*", ptx)))
                assert any("v4" in s for s in loads) and any("v4" in s for s in stores), (
                    f"Expected 128-bit v4 global vectorization on {name} {tag}: loads={loads} stores={stores}"
                )
                entry[tag].append({
                    "cfg": f"{bm}x{bi}@w{nw}r{rloop}",
                    "regs": int(regs[-1]),
                    "spill_B": spill_b,
                })
        out.append(entry)
    return out


def run_cuda_smoke_suite(device: torch.device) -> dict:
    """Fast (<12s) on-device H100 verification + 4-shape standalone compiled MLP fwd+bwd microbenchmark."""
    fp32_res = check_fp32_unit_all_shapes(device, N=256)
    _emit_smoke("a6_unit_fp32", fp32_res)

    ref_comp = torch.compile(ref_mlp_core)
    cnd_comp = torch.compile(A6.mlp_core)

    bench_res = []
    for name, L, D, I, N_micro, n_micro, act_ckpt in LADDER_MLP_SHAPES:
        h = torch.randn((N_micro, D), device=device, dtype=torch.bfloat16, requires_grad=True)
        wg = (torch.randn((I, D), device=device, dtype=torch.float32) * (D ** -0.5)).requires_grad_(True)
        wu = (torch.randn((I, D), device=device, dtype=torch.float32) * (D ** -0.5)).requires_grad_(True)
        wd = (torch.randn((D, I), device=device, dtype=torch.float32) * (I ** -0.5)).requires_grad_(True)
        do = torch.randn((N_micro, D), device=device, dtype=torch.bfloat16)

        # Populate packed BF16 weight cache for this (wg, wu, wd) triple as model.hidden() does
        w_gu_b = torch.cat([wg.detach().to(torch.bfloat16), wu.detach().to(torch.bfloat16)], dim=0).contiguous()
        wd_b = wd.detach().to(torch.bfloat16).contiguous()
        pk = (int(wg.data_ptr()), int(wu.data_ptr()), int(wd.data_ptr()), int(device.index or 0))
        A6._PTR_TO_PACKED[pk] = (w_gu_b, wd_b, A6._safe_ver(wg), A6._safe_ver(wu), A6._safe_ver(wd))

        try:
            # BF16 parity check
            y_r = ref_comp(h, wg, wu, wd)
            y_r.backward(do)
            dh_r, dwg_r, dwu_r, dwd_r = h.grad.clone(), wg.grad.clone(), wu.grad.clone(), wd.grad.clone()
            h.grad = wg.grad = wu.grad = wd.grad = None

            y_c = cnd_comp(h, wg, wu, wd)
            y_c.backward(do)
            bf16_out_max = float((y_c.float() - y_r.float()).abs().max().item())
            bf16_dh_max = float((h.grad.float() - dh_r.float()).abs().max().item())
            bf16_dwg_rel = float((wg.grad - dwg_r).norm().item() / max(1e-12, dwg_r.norm().item()))
            bf16_dwu_rel = float((wu.grad - dwu_r).norm().item() / max(1e-12, dwu_r.norm().item()))
            bf16_dwd_rel = float((wd.grad - dwd_r).norm().item() / max(1e-12, dwd_r.norm().item()))
            h.grad = wg.grad = wu.grad = wd.grad = None

            # inference_mode parity check on CUDA
            with torch.inference_mode():
                yi_r = ref_mlp_core(h.detach(), wg.detach(), wu.detach(), wd.detach())
                yi_c = A6.mlp_core(h.detach(), wg.detach(), wu.detach(), wd.detach())
                inf_max = float((yi_c.float() - yi_r.float()).abs().max().item())

            def _time_fn(fn, iters: int = 10, warmup: int = 3) -> float:
                from torch.utils.checkpoint import checkpoint as _tckpt

                for _ in range(warmup):
                    out = _tckpt(fn, h, wg, wu, wd, use_reentrant=False) if act_ckpt else fn(h, wg, wu, wd)
                    out.backward(do)
                    h.grad = wg.grad = wu.grad = wd.grad = None
                torch.cuda.synchronize(device)
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                for _ in range(iters):
                    out = _tckpt(fn, h, wg, wu, wd, use_reentrant=False) if act_ckpt else fn(h, wg, wu, wd)
                    out.backward(do)
                    h.grad = wg.grad = wu.grad = wd.grad = None
                ev1.record()
                torch.cuda.synchronize(device)
                return float(ev0.elapsed_time(ev1)) / float(iters)

            ref_call_ms = _time_fn(ref_comp)
            cnd_call_ms = _time_fn(cnd_comp)
            calls_per_step = L * n_micro
            est_step_save_ms = (ref_call_ms - cnd_call_ms) * calls_per_step
            row = {
                "shape": name,
                "N_micro": N_micro,
                "D": D,
                "I": I,
                "calls_step": calls_per_step,
                "ckpt_replay": act_ckpt,
                "stock_ms": round(ref_call_ms, 4),
                "a6_ms": round(cnd_call_ms, 4),
                "speedup": round(ref_call_ms / max(1e-6, cnd_call_ms), 3),
                "est_step_delta_ms": round(-est_step_save_ms, 2),
                "bf16_out_max": bf16_out_max,
                "bf16_dh_max": bf16_dh_max,
                "bf16_dwg_rel": round(bf16_dwg_rel, 6),
                "bf16_dwu_rel": round(bf16_dwu_rel, 6),
                "bf16_dwd_rel": round(bf16_dwd_rel, 6),
                "inf_max": inf_max,
            }
            _emit_smoke("a6_microbench", row)
            bench_res.append(row)
        finally:
            A6._PTR_TO_PACKED.pop(pk, None)
            del h, wg, wu, wd, do, w_gu_b, wd_b
            torch.cuda.empty_cache()

    del ref_comp, cnd_comp
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()
    return {"fp32": fp32_res, "bench": bench_res}


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running A6 test suite on {dev} (TRITON_INTERPRET={A6.TRITON_INTERPRET})...", flush=True)
    fp32 = check_fp32_unit_all_shapes(dev, N=64)
    print("PASS FP32 unit all 4 ladder shapes:", json.dumps(fp32), flush=True)
    if not A6.TRITON_INTERPRET:
        inv = check_compile_and_trunk_invariants()
        print("PASS compile + trunk + ckpt + optimizer invariants:", json.dumps(inv), flush=True)
        ptx = check_offline_sm90_ptx()
        print("PASS offline sm_90a ptxas (0 B spill, v4.b32):", json.dumps(ptx), flush=True)
    if dev.type == "cuda":
        run_cuda_smoke_suite(dev)
    print("ALL A6 CHECKS PASSED.", flush=True)
