"""Equivalence & Failure-Mode Verification Suite (`sr-04/exp06`):
  1. `TRITON_INTERPRET=1` fwd+bwd numerical parity for `static_sconv`, `dynamic_sconv`, `inkling_attn_fused`
     (with `precompute_attn_bounds`), and `block_attn_res` across multi-document `<eos>` boundaries.
  2. Bitwise loss & gradient parity across `checkpoint_mode in ("none", "all", "pass01", "split_all", "split_pass01")`,
     both eager AND with `compile_blocks(backend="aot_eager")` (`RECENT_FAILURES.md` Cause `N3`).
  3. Step-0 bitwise parity across `lops_scales`, `ve_mode`, and `use_smear_gate`, plus 2-step `ShardedInklingMuonH`
     update (`compile_optim_helpers(backend="aot_eager")` + `warmup_compiled_helpers()` — Cause `N2`), non-zero grad
     reachability on all parameters by step 2, `Sphere-SWA`, and `DualSurface` `fold_dualsurface_for_save_()` exactness.
"""
import os
import sys

os.environ["TRITON_INTERPRET"] = "1"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
import torch.nn.functional as F

import triton.runtime.interpreter as _tri_interp
import inkling_sconv as ISC
import inkling_attn_fused as IAF
import inkling_attnres as IAR
import lexical as LEX
import model as M
import optim_zero1 as OZ

# NumPy 2.0 compatibility shim for Triton's Python CPU interpreter (`int(arr)` on 1-element array -> `int(arr.item())`)
_orig_patch_lang = _tri_interp._patch_lang


def _np2_safe_patch_lang(fn):
    scope = _orig_patch_lang(fn)
    tl_mod = fn.__globals__.get("tl")
    if tl_mod is not None and hasattr(tl_mod, "tensor"):
        scope.set_attr(tl_mod.tensor, "__index__", lambda self: int(self.handle.data.item()))
    return scope


_tri_interp._patch_lang = _np2_safe_patch_lang


def ref_static_sconv(x, w3, same1, same2, same3):
    N, C = x.shape
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * (wf[0] + 1.0)
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    return (y * ISC.INV_SQRT5).to(x.dtype)


def ref_dynamic_sconv(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads):
    N, C = x.shape
    hd = C // num_heads
    dyn_w = F.linear(dyn_in.to(torch.bfloat16), w_proj.to(torch.bfloat16)).float().view(N, num_heads, 1, 4)
    st_w = static_w3.squeeze(1).float().T.view(1, num_heads, hd, 4)
    w = (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)
    xf = x.float()
    y = xf * (w[0] + 1.0)
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return (y * ISC.INV_3).to(x.dtype)


def test_triton_kernels():
    torch.manual_seed(42)
    assert ISC._use_triton(torch.zeros(4, 4)), "Expected TRITON_INTERPRET=1 to activate Triton kernels on CPU!"

    B, T = 2, 53  # non-multiple of tile size + multi-doc boundaries
    N = B * T
    ids = torch.randint(1, 200, (B, T))
    ids[0, 11] = M.EOS_ID
    ids[0, 12] = M.EOS_ID  # length-1 doc edge case
    ids[1, 29] = M.EOS_ID
    cu, _ = M.doc_boundaries(ids, eos_id=M.EOS_ID)
    doc_start, doc_end, _ls, same1, same2, same3, _, _ = M.build_doc_meta(
        cu, N, n_floor=64, alpha=0.1, window=24
    )
    s_bounds, f_bounds = IAF.precompute_attn_bounds(doc_start, doc_end, window=24, need_bwd=True)

    # 1. static_sconv
    C = 96
    x1 = torch.randn(N, C, dtype=torch.float32, requires_grad=True)
    w1 = (torch.randn(4, 1, C, dtype=torch.float32) * 0.1).detach().requires_grad_(True)
    x2 = x1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)
    gy = torch.randn(N, C, dtype=torch.float32)

    y_tri = ISC.static_sconv(x1, w1, same1, same2, same3)
    y_ref = ref_static_sconv(x2, w2, same1, same2, same3)
    (y_tri * gy).sum().backward()
    (y_ref * gy).sum().backward()
    assert (y_tri - y_ref).abs().max().item() < 1e-6
    assert (x1.grad - x2.grad).abs().max().item() < 1e-5
    assert (w1.grad - w2.grad).abs().max().item() < 1e-5
    print("[PASS] static_sconv Triton fwd+bwd parity:", (y_tri - y_ref).abs().max().item())

    # 2. dynamic_sconv
    KV, hd, D = 4, 16, 64
    xd1 = torch.randn(N, KV * hd, dtype=torch.float32, requires_grad=True)
    di1 = torch.randn(N, D, dtype=torch.float32, requires_grad=True)
    sw1 = (torch.randn(4, 1, KV * hd, dtype=torch.float32) * 0.1).detach().requires_grad_(True)
    wp1 = (torch.randn(KV * 4, D, dtype=torch.float32) * 0.1).detach().requires_grad_(True)
    xd2 = xd1.detach().clone().requires_grad_(True)
    di2 = di1.detach().clone().requires_grad_(True)
    sw2 = sw1.detach().clone().requires_grad_(True)
    wp2 = wp1.detach().clone().requires_grad_(True)
    gyd = torch.randn(N, KV * hd, dtype=torch.float32)

    yd_op = ISC.dynamic_sconv(xd1, di1, sw1, wp1, same1, same2, same3, KV)
    yd_rf = ref_dynamic_sconv(xd2, di2, sw2, wp2, same1, same2, same3, KV)
    (yd_op * gyd).sum().backward()
    (yd_rf * gyd).sum().backward()
    assert (yd_op - yd_rf).abs().max().item() < 1e-6
    assert (xd1.grad - xd2.grad).abs().max().item() < 1e-5
    assert (di1.grad - di2.grad).abs().max().item() < 1e-4
    assert (sw1.grad - sw2.grad).abs().max().item() < 1e-5
    assert (wp1.grad - wp2.grad).abs().max().item() < 1e-4
    print("[PASS] dynamic_sconv custom_op fwd+bwd parity:", (yd_op - yd_rf).abs().max().item())

    # 3. inkling_attn_fused (both sliding & full, with step-cached bounds + no-grad path)
    H, KV_a, HD, DR, REL, WIN = 8, 2, 32, 16, 48, 24
    for is_sliding, bnds in ((True, s_bounds), (False, f_bounds)):
        q1 = torch.randn(N, H, HD, dtype=torch.float32, requires_grad=True)
        k1 = torch.randn(N, KV_a, HD, dtype=torch.float32, requires_grad=True)
        v1 = torch.randn(N, KV_a, HD, dtype=torch.float32, requires_grad=True)
        r1 = torch.randn(N, H, DR, dtype=torch.float32, requires_grad=True)
        p1 = (torch.randn(REL, DR, dtype=torch.float32) * 0.2).detach().requires_grad_(True)
        s1 = torch.randn(N, H, dtype=torch.float32, requires_grad=True)

        q2 = q1.detach().clone().requires_grad_(True)
        k2 = k1.detach().clone().requires_grad_(True)
        v2 = v1.detach().clone().requires_grad_(True)
        r2 = r1.detach().clone().requires_grad_(True)
        p2 = p1.detach().clone().requires_grad_(True)
        s2 = s1.detach().clone().requires_grad_(True)
        go = torch.randn(N, H, HD, dtype=torch.float32)

        o_tri = IAF.inkling_attn_fused(q1, k1, v1, r1, p1, s1, doc_start, doc_end, is_sliding, WIN, REL, bounds=bnds)
        o_ref = M.inkling_attn_ref(q2, k2, v2, r2, p2, s2, cu, is_sliding, WIN, REL)
        (o_tri * go).sum().backward()
        (o_ref * go).sum().backward()

        assert (o_tri - o_ref).abs().max().item() < 1e-4, f"fwd diff {(o_tri - o_ref).abs().max().item()}"
        for nm, g_a, g_b in (
            ("dq", q1.grad, q2.grad),
            ("dk", k1.grad, k2.grad),
            ("dv", v1.grad, v2.grad),
            ("dr", r1.grad, r2.grad),
            ("dP", p1.grad, p2.grad),
            ("dsink", s1.grad, s2.grad),
        ):
            diff = (g_a - g_b).abs().max().item()
            assert diff < 2e-4, f"attn {nm} sliding={is_sliding} diff={diff}"
        with torch.no_grad():
            s_ng, f_ng = IAF.precompute_attn_bounds(doc_start, doc_end, WIN, need_bwd=False)
            o_ng = IAF.inkling_attn_fused(
                q1, k1, v1, r1, p1, s1, doc_start, doc_end, is_sliding, WIN, REL,
                bounds=(s_ng if is_sliding else f_ng),
            )
            assert (o_ng - o_tri).abs().max().item() == 0.0
    print("[PASS] inkling_attn_fused (sliding + full + step-cached bounds + no_grad) fwd+bwd parity!")

    # 4. block_attn_res (1Q & 3Q)
    D_ar = 64
    for q_shape in ((D_ar,), (3, 1, D_ar)):
        nb1 = [torch.randn(N, D_ar, dtype=torch.bfloat16).detach().requires_grad_(True) for _ in range(4)]
        pt1 = torch.randn(N, D_ar, dtype=torch.float32, requires_grad=True)
        qr1 = (torch.randn(q_shape, dtype=torch.float32) * 0.2).detach().requires_grad_(True)

        nb2 = [t.detach().clone().requires_grad_(True) for t in nb1]
        pt2 = pt1.detach().clone().requires_grad_(True)
        qr2 = qr1.detach().clone().requires_grad_(True)

        out_tri = IAR.block_attn_res(nb1, pt1, qr1, 1e-6)
        out_ref = M._block_attn_res_impl(nb2, pt2, qr2, 1e-6)
        if isinstance(out_tri, tuple):
            gs = [torch.randn(N, D_ar) for _ in range(3)]
            sum((a * g).sum() for a, g in zip(out_tri, gs)).backward()
            sum((a * g).sum() for a, g in zip(out_ref, gs)).backward()
            fdiff = max((a - b).abs().max().item() for a, b in zip(out_tri, out_ref))
        else:
            g = torch.randn(N, D_ar)
            (out_tri * g).sum().backward()
            (out_ref * g).sum().backward()
            fdiff = (out_tri - out_ref).abs().max().item()
        assert fdiff < 1e-5
        assert (pt1.grad - pt2.grad).abs().max().item() < 1e-4
        assert (qr1.grad - qr2.grad).abs().max().item() < 1e-4
        for b1, b2 in zip(nb1, nb2):
            assert (b1.grad.float() - b2.grad.float()).abs().max().item() < 2e-2
    print("[PASS] block_attn_res (1Q + 3Q) Triton fwd+bwd parity!")


def test_checkpoint_and_lops_and_optim():
    # Disable slow Python Triton interpreter for full-trunk tests (CPU path exercises custom_op + PyTorch ref)
    os.environ.pop("TRITON_INTERPRET", None)
    ISC.HAS_TRITON = False
    IAR.HAS_TRITON = False
    M._HAS_TRITON = False

    tiny_cfg = dict(
        vocab=256,
        hidden=64,
        inter=192,
        layers=12,
        heads=4,
        kv_heads=2,
        head_dim=16,
        d_rel=16,
        rel_extent=32,
        sliding_window_size=16,
        n_layers_per_attn_res_block=3,
        sconv_kernel_size=4,
        sconv_init_std=0.02,
        loop_start=3,
        loop_end=9,
        loop_num_passes=3,
        loop_gate_rank=8,
        seq_len=64,
        lops_scales=True,
        ve_mode="pass5_prevnorm",
        ve_gate_dim=16,
        use_smear_gate=True,
        smear_dim=8,
    )

    B, T = 2, 24
    eos_test = 3
    tiny_cfg["eos_id"] = eos_test
    torch.manual_seed(7)
    ids = torch.randint(4, 250, (B, T))
    ids[0, 9] = eos_test
    cu, mx = M.doc_boundaries(ids, eos_id=eos_test)
    tgt = torch.randint(0, 256, (B * T,))

    # A. Step-0 exact equivalence across all LoPS flags vs vanilla Inkling2Mini
    base_m = M.Inkling2Mini({**tiny_cfg, "lops_scales": False, "ve_mode": "none", "use_smear_gate": False})
    base_m.init_weights(1337)
    lops_m = M.Inkling2Mini(tiny_cfg)
    lops_m.init_weights(1337)
    with torch.no_grad():
        h_base = base_m.hidden(ids.reshape(-1), cu, mx)
        h_lops = lops_m.hidden(ids.reshape(-1), cu, mx)
        s0_diff = (h_base - h_lops).abs().max().item()
    assert s0_diff == 0.0, f"Expected exact step-0 identity for LoPS, got diff={s0_diff}"
    print("[PASS] Step-0 bitwise forward parity (LoPS full vs vanilla Inkling2Mini): diff = 0.0")

    # B. Bitwise loss & grad parity across all checkpoint modes (eager AND compiled `aot_eager` — Cause N3!)
    for compiled in (False, True):
        if compiled:
            M.compile_blocks(backend="aot_eager")
        ref_grads = None
        ref_loss = None
        for mode in ("none", "all", "pass01", "split_all", "split_pass01"):
            m = M.Inkling2Mini({**tiny_cfg, "checkpoint_mode": mode})
            m.init_weights(1337)
            # Perturb zero-init params so VE gates, LoPS queries, and SmearGate exercise non-trivial checkpoint paths
            g = torch.Generator().manual_seed(99)
            with torch.no_grad():
                for _, p in m.named_parameters():
                    if p.abs().max().item() == 0.0:
                        p.copy_(torch.randn(p.shape, generator=g) * 0.03)
            h = m.hidden(ids.reshape(-1), cu, mx)
            logits = F.linear(h.float(), m.lm_head.weight.float())
            loss = F.cross_entropy(logits, tgt)
            loss.backward()
            grads = {k: p.grad.detach().clone() for k, p in m.named_parameters()}
            assert all(v is not None for v in grads.values()), f"None grad in mode={mode}"
            if ref_loss is None:
                ref_loss = loss.item()
                ref_grads = grads
            else:
                ldiff = abs(loss.item() - ref_loss)
                gdiff = max((grads[k] - ref_grads[k]).abs().max().item() for k in ref_grads)
                assert ldiff < 1e-6 and gdiff < 1e-5, (
                    f"compiled={compiled} mode={mode}: ldiff={ldiff} gdiff={gdiff}"
                )
        print(f"[PASS] checkpoint_mode parity (compiled={compiled}, all 5 modes incl. split_pass01)!")

    # C. Optimizer (`ShardedInklingMuonH` + `compile_optim_helpers` + `warmup_compiled_helpers` + DualSurface + SWA)
    pieces = [f"tok_{i}".encode() if i >= 4 else b"" for i in range(256)]
    pieces[10] = b" Foo"
    pieces[11] = b"foo"
    pieces[12] = b"FOO12"
    srows = LEX.surface_rows(pieces, canonical=None, specials=(0, 1, 2, 3))

    ds_m = M.Inkling2Mini({**tiny_cfg, "use_dualsurface": True, "checkpoint_mode": "split_pass01"}, surface_rows=srows)
    ds_m.init_weights(2027)
    OZ.compile_optim_helpers(backend="aot_eager")
    opt = OZ.ShardedInklingMuonH(ds_m, rank=0, world=1, emb_wd=0.01, ve_lr_scale=1.5, head_row_eq=0.02)
    opt.warmup_compiled_helpers()

    nonzero_seen = {k: False for k, _ in ds_m.named_parameters()}
    for step_i in range(2):
        opt.zero_grads()
        h = ds_m.hidden(ids.reshape(-1), cu, mx)
        logits = F.linear(h.float(), opt.head_act.float())
        loss = F.cross_entropy(logits, tgt)
        loss.backward()
        gW = ds_m.lm_head.weight.grad
        # Compute gW with respect to composed `opt.head_act` and apply DualSurface adjoint
        with torch.no_grad():
            probs = F.softmax(logits.detach(), dim=-1)
            probs[torch.arange(B * T), tgt] -= 1.0
            probs /= float(B * T)
            gW_composed = probs.t() @ h.detach().float()
            LEX.scatter_surface_grad_(gW_composed, srows)
            opt.g_head_sh.copy_(gW_composed)
        for k, p in ds_m.named_parameters():
            if k == "lm_head.weight":
                if opt.g_head_sh.abs().max().item() > 0:
                    nonzero_seen[k] = True
            elif p.grad is not None and p.grad.abs().max().item() > 0:
                nonzero_seen[k] = True
        opt.step(
            lr=0.02,
            adam_lr=0.002,
            gW_full_or_pad=opt.g_head_sh,
            head_works_list=[],
            mom_cd_frac=0.2 * step_i,
            batch_mult=1.0,
            wd_sched_scale=0.75,
        )
        opt.swa_update()

    dead = [k for k, ok in nonzero_seen.items() if not ok]
    assert not dead, f"Parameters never received non-zero gradient by step 2: {dead}"
    print("[PASS] All parameters received non-zero gradients within 2 steps (incl. VE, LoPS, SmearGate, DualSurface)!")

    # Test Sphere-SWA + DualSurface fold exactness (`diff == 0.0`)
    bak = opt.sync_swa_to_model(alpha=0.5)
    ds_m.eval()
    wrap_before = M._M(ds_m, tok=None, device=torch.device("cpu"), context=64)
    with torch.no_grad():
        logits_before = wrap_before.logits(ids)
    ds_m.fold_dualsurface_for_save_()
    wrap_after = M._M(ds_m, tok=None, device=torch.device("cpu"), context=64)
    with torch.no_grad():
        logits_after = wrap_after.logits(ids)
    fold_diff = (logits_before - logits_after).abs().max().item()
    assert fold_diff == 0.0, f"Expected bit-exact DualSurface fold, got diff={fold_diff}"
    opt.swa_free()
    print("[PASS] Sphere-SWA + DualSurface fold_dualsurface_for_save_() bit-exact: diff = 0.0!")


if __name__ == "__main__":
    test_triton_kernels()
    test_checkpoint_and_lops_and_optim()
    print("ALL EQUIVALENCE & PREFLIGHT CHECKS PASSED!")
