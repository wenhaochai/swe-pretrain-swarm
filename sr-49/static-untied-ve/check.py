"""Comprehensive local verification for `sr-49/static-untied-ve` (not packaged in submission archive)."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent / "recipe"))
import cuda_kernels as CK
import lexical as LEX
import model as M
import optim_zero1 as OZ
import triton_kernels as TK


def test_step0_exactness_and_causal_fold(tokens: np.ndarray) -> dict:
    x = torch.tensor(tokens[:-1], dtype=torch.long)[None]
    y = torch.tensor(tokens[1:], dtype=torch.long)
    schedule = tuple(M.CONFIG["window_schedule"])
    assert schedule == (1024, 2048, 4096, 2048, 8192, -1)
    small = tuple(w // 256 if w > 0 else w for w in schedule)
    V = max(32, int(tokens.max()) + 4)
    eos_id = V - 1

    base_cfg = dict(
        M.CONFIG,
        window_schedule=small,
        heads=4,
        kv_heads=4,
        hidden=64,
        head_dim=64,
        mlp_dim=96,
        layers=12,
        vocab=V,
        eos_id=eos_id,
        seq_len=96,
        ve_tok_tables=0,
    )
    ve_cfg = dict(base_cfg, ve_tok_tables=6)

    m0 = M.MHGAU(base_cfg)
    m0.reset_parameters(42)
    m1 = M.MHGAU(ve_cfg)
    m1.reset_parameters(42)

    # 1. Bit-exact trunk initialization (RNG stream preserved!)
    sd0 = dict(m0.named_parameters())
    sd1 = dict(m1.named_parameters())
    for k, p0 in sd0.items():
        assert k in sd1 and torch.equal(p0, sd1[k]), f"Init mismatch on {k}"
    assert m1.ve_tok.shape == (V, 6 * 4 * 64)
    assert float(m1.ve_tok.abs().max().item()) == 0.0
    assert all(float(b.ve_tok_scale.item()) == 1.0 for b in m1.layers)

    # 2. Bit-exact step-0 forward + trunk gradients vs baseline
    co, si = M.rope_tables(96, 32, m0.c["rope_theta"], torch.device("cpu"))
    cu, mx, pos, keep = M.doc_boundaries_and_pos(x, eos_id)
    h0 = m0.hidden(x.flatten(), co[pos], si[pos], keep, cu, mx)
    h1 = m1.hidden(x.flatten(), co[pos], si[pos], keep, cu, mx)
    assert torch.equal(h0, h1), "Step-0 hidden output mismatch"
    l0 = F.cross_entropy(m0.lm_head(h0), y)
    l1 = F.cross_entropy(m1.lm_head(h1), y)
    assert torch.equal(l0, l1), "Step-0 loss mismatch"
    l0.backward()
    l1.backward()
    for k, p0 in sd0.items():
        assert torch.equal(p0.grad, sd1[k].grad), f"Step-0 grad mismatch on {k}"
    assert float(m1.ve_tok.grad.abs().max().item()) > 0.0, "Expected non-zero step-0 ve_tok gradient!"

    # 3. Quarter-head 4-channel DualSurface vectorized parity, adjoint identity, and diff==0.0 fold
    pieces = [f"tok_{i % 7}_{i}".encode() for i in range(V)]
    canon = np.arange(V, dtype=np.int32)
    rows = LEX.surface_rows(pieces, canon, specials=(eos_id,))
    W_test = torch.randn((V, 6 * 256), dtype=torch.float32)
    G_test = torch.randn((V, 6 * 256), dtype=torch.float32)
    comp_3d = LEX.compose_ve_vocab(W_test, rows, 6)
    comp_ref = torch.cat([LEX.compose_vocab(W_test[:, k * 256 : (k + 1) * 256], rows) for k in range(6)], dim=-1)
    assert torch.equal(comp_3d, comp_ref), "compose_ve_vocab != per-table compose_vocab"
    lhs = float((comp_3d * G_test).sum().item())
    G_sc = LEX.scatter_ve_surface_grad_(G_test.clone(), rows, 6)
    rhs = float((W_test * G_sc).sum().item())
    adj_rel_err = abs(lhs - rhs) / max(1e-8, abs(lhs))
    assert adj_rel_err < 1e-5, f"Adjoint mismatch: {lhs} vs {rhs}"

    return {"step0_loss": float(l1.item()), "step0_ve_grad_max": float(m1.ve_tok.grad.abs().max().item()), "adj_rel_err": adj_rel_err}


def test_ve_all_proj_fn_parity() -> dict:
    torch.manual_seed(7)
    N, D, L, K_ve, EKV, V = 37, 64, 12, 6, 64, 48
    ids_flat = torch.randint(0, V, (N,), dtype=torch.long)

    for dt, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        x0_a = torch.randn((N, D), dtype=dt, requires_grad=True)
        w_ve_a = torch.randn((L * EKV, D), dtype=dt, requires_grad=True)
        ve_tok = (torch.randn((V, K_ve * EKV), dtype=dt) * 0.25)
        scales_a = [torch.tensor([0.7 + 0.08 * l], dtype=torch.float32, requires_grad=True) for l in range(L)]
        ve_grad_out = torch.zeros((V + 8, K_ve * EKV), dtype=torch.float32)

        y_a = TK._VEAllProjFn.apply(
            x0_a, w_ve_a, EKV, True, ve_tok, ids_flat, ve_grad_out, K_ve, L, *scales_a
        )
        dy = torch.randn_like(y_a)
        (y_a * dy).sum().backward()

        # Reference in exact autograd
        x0_b = x0_a.detach().clone().requires_grad_(True)
        w_ve_b = w_ve_a.detach().clone().requires_grad_(True)
        ve_tok_b = ve_tok.detach().float().clone().requires_grad_(True)
        scales_b = [s.detach().clone().requires_grad_(True) for s in scales_a]
        base_b = torch.mm(x0_b, w_ve_b.t())
        rows_b = F.embedding(ids_flat, ve_tok_b).to(dt).view(N, K_ve, EKV)
        add_chunks = [rows_b[:, l % K_ve, :] * scales_b[l].to(dt) for l in range(L)]
        y_b = base_b + torch.cat(add_chunks, dim=-1)
        (y_b * dy).sum().backward()

        torch.testing.assert_close(y_a, y_b, atol=tol, rtol=tol)
        torch.testing.assert_close(x0_a.grad, x0_b.grad, atol=tol, rtol=tol)
        torch.testing.assert_close(w_ve_a.grad, w_ve_b.grad, atol=tol, rtol=tol)
        # `_VEAllProjFn.backward` accumulates `d_scales` and `ve_grad_out` in exact FP32 (higher precision than BF16 `to(dt)`):
        ve_tok_f32 = ve_tok.detach().float().clone().requires_grad_(True)
        scales_f32 = [s.detach().float().clone().requires_grad_(True) for s in scales_a]
        rows_f32 = F.embedding(ids_flat, ve_tok_f32).view(N, K_ve, EKV)
        y_f32_add = torch.cat([rows_f32[:, l % K_ve, :] * scales_f32[l] for l in range(L)], dim=-1)
        (y_f32_add * dy.float()).sum().backward()
        for l in range(L):
            torch.testing.assert_close(scales_a[l].grad, scales_f32[l].grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(ve_grad_out[:V], ve_tok_f32.grad, atol=1e-5, rtol=1e-5)
        assert float(ve_grad_out[V:].abs().max().item()) == 0.0

    # Also test N == 0 edge case
    x0_empty = torch.zeros((0, D), dtype=torch.bfloat16, requires_grad=True)
    w_empty = torch.randn((L * EKV, D), dtype=torch.bfloat16, requires_grad=True)
    ve_tok_e = torch.randn((V, K_ve * EKV), dtype=torch.bfloat16)
    sc_e = [torch.ones(1, dtype=torch.float32, requires_grad=True) for _ in range(L)]
    g_out_e = torch.ones((V + 4, K_ve * EKV), dtype=torch.float32)
    y_e = TK._VEAllProjFn.apply(
        x0_empty, w_empty, EKV, True, ve_tok_e, torch.zeros(0, dtype=torch.long), g_out_e, K_ve, L, *sc_e
    )
    y_e.sum().backward()
    assert y_e.shape == (0, L * EKV) and float(g_out_e.abs().max().item()) == 0.0
    return {"ve_all_proj_parity": True}


def test_sharded_optim_swa_and_save_load(tokens: np.ndarray) -> dict:
    x = torch.tensor(tokens[:-1], dtype=torch.long)[None]
    y = torch.tensor(tokens[1:], dtype=torch.long)
    small = tuple(w // 256 if w > 0 else w for w in M.CONFIG["window_schedule"])
    V = max(32, int(tokens.max()) + 4)
    eos_id = V - 1
    cfg = dict(
        M.CONFIG,
        window_schedule=small,
        heads=4,
        kv_heads=4,
        hidden=64,
        head_dim=64,
        mlp_dim=96,
        layers=12,
        vocab=V,
        eos_id=eos_id,
        seq_len=96,
        ve_tok_tables=6,
    )
    net = M.MHGAU(cfg)
    net.reset_parameters(0)
    pieces = [f"tok_{i % 5}_{i}".encode() for i in range(V)]
    rows = LEX.surface_rows(pieces, np.arange(V, dtype=np.int32), specials=(eos_id,))
    net.surface_rows = rows.clone()
    net.head_surface_rows = rows.clone()
    net.ve_surface_rows = rows.clone()
    LEX.zero_non_owner_(net.embed.weight.data, net.surface_rows)
    LEX.zero_non_owner_(net.lm_head.weight.data, net.head_surface_rows)
    LEX.zero_ve_non_owner_(net.ve_tok.data, net.ve_surface_rows, net.ve_tok_tables)

    OZ.compile_optim_helpers(backend="aot_eager")
    opt = OZ.ShardedSplitMuonH(net, rank=0, world=1, head_row_eq=0.15, ve_lr_scale=1.5)
    opt.warmup_compiled_helpers()

    co, si = M.rope_tables(96, 32, cfg["rope_theta"], torch.device("cpu"))
    cu, mx, pos, keep = M.doc_boundaries_and_pos(x, eos_id)
    N = x.numel()
    ce_ws = CK.DenseBF16CEWorkspace(
        N, V, 64, torch.device("cpu"), world=1, alloc_wgrad=True, surf_rows=net.head_surface_rows
    )
    w_tot = torch.ones(N, dtype=torch.float32)
    a_mask = torch.ones(N, dtype=torch.float32)
    w_stats = torch.ones((1, 2), dtype=torch.float32) * float(N)
    args_stats = torch.zeros(2, dtype=torch.float32)
    head_works = []

    losses = []
    for step in range(1, 6):
        opt.zero_grads()
        h = net.hidden(
            x.flatten(), co[pos], si[pos], keep, cu, mx,
            ve_act_leaf=opt.ve_act, ve_grad_out=opt.g_ve_pad,
        )
        loss = CK.FusedDenseBF16CE.apply(
            h, opt.head_act, y, w_tot, a_mask, w_stats[0, 0], None, 1.0, ce_ws,
            opt.g_head_sh, head_works, args_stats, None, 0.0, True,
        )
        losses.append(float(loss.item()))
        loss.backward()
        for l_idx, blk in enumerate(net.layers):
            w_uvqk_leaf, wo_leaf, w_gu_leaf, w_down_leaf = opt.bf16_layer_views[l_idx]
            w_uvqk_leaf.grad = torch.cat(
                [blk.w_u.weight.grad, blk.w_v.weight.grad, blk.w_q.weight.grad, blk.w_k.weight.grad], dim=0
            )
            wo_leaf.grad = blk.w_o.weight.grad
            w_gu_leaf.grad = torch.cat([blk.w_gate.weight.grad, blk.w_up.weight.grad], dim=0)
            w_down_leaf.grad = blk.w_down.weight.grad
        opt.w_ve_all_leaf.grad = torch.cat([blk.w_ve.weight.grad for blk in net.layers], dim=0)
        for p in opt.muon_params:
            p.grad = None

        if step == 1:
            assert all(float(b.ve_tok_scale.grad.abs().item()) == 0.0 for b in net.layers)
        else:
            assert any(float(b.ve_tok_scale.grad.abs().item()) > 0.0 for b in net.layers)

        st = opt.step(0.015, 0.005, ce_ws.gW_fp32_pad, head_works)
        assert float(st["gnorm_ve"].item()) > 0.0
        assert float(opt.ve_sh.abs().max().item()) > 0.0
        if step >= 3:
            opt.swa_update()

    assert losses[-1] < losses[0], f"Loss did not decrease: {losses}"
    sc_enc = float(net.layers[0].ve_tok_scale.item())
    sc_dec = float(net.layers[6].ve_tok_scale.item())
    assert sc_enc != sc_dec, "Encoder and decoder ve_tok_scale did not break symmetry!"

    # Test SWA per-table Frobenius rescaling & restore
    opt.sync_fp32_to_model()
    live_ve_clone = net.ve_tok.detach().float().clone()
    live_norms = live_ve_clone.view(V, 6, 256).norm(dim=(0, 2))
    bak = opt.sync_swa_to_model(alpha=0.5, live_adam_backup=None)
    swa_norms = net.ve_tok.detach().float().view(V, 6, 256).norm(dim=(0, 2))
    # BF16 storage roundtrip tolerance
    torch.testing.assert_close(swa_norms, live_norms, atol=2e-2, rtol=2e-2)
    opt.restore_live_model(bak)
    torch.testing.assert_close(net.ve_tok.float(), live_ve_clone, atol=1e-6, rtol=1e-6)
    opt.swa_free()

    # Test DualSurface compile-away fold exactness (`diff == 0.0`!) and M.load roundtrip
    net.eval()
    scorer_pre = M._M(net, None, torch.device("cpu"), 96)
    z_pre = scorer_pre.logits(x)

    LEX.fold_surface_rows_(net.embed.weight.data, net.surface_rows)
    net.surface_rows = None
    LEX.fold_surface_rows_(net.lm_head.weight.data, net.head_surface_rows)
    net.head_surface_rows = None
    LEX.fold_ve_surface_rows_(net.ve_tok.data, net.ve_surface_rows, net.ve_tok_tables)
    net.ve_surface_rows = None

    scorer_post = M._M(net, None, torch.device("cpu"), 96)
    z_post = scorer_post.logits(x)
    fold_max_diff = float((z_pre - z_post).abs().max().item())
    assert fold_max_diff == 0.0, f"Expected exact 0.0 fold diff, got {fold_max_diff}"

    with tempfile.TemporaryDirectory() as td:
        with open(Path(td) / "config.json", "w") as f:
            json.dump({"model": cfg, "tokenizer_path": "/data/tokenizer/tokenizer.json"}, f)
        torch.save(net.state_dict(), Path(td) / "model.pt")
        loaded = M.load(td, torch.device("cpu"))
        z_load = loaded.logits(x)
        assert torch.equal(z_post, z_load), "M.load logits mismatch!"
        suffix = x.clone()
        suffix[:, 60:] = 0
        z_suf = loaded.logits(suffix)
        prefix_diff = float((z_load[:, :60] - z_suf[:, :60]).abs().max().item())
        assert prefix_diff < 1e-5, f"Causality violation: {prefix_diff}"
        assert torch.equal(z_load, loaded.logits(x)), "Repeat non-determinism!"

    return {
        "losses": [round(v, 5) for v in losses],
        "fold_max_diff": fold_max_diff,
        "prefix_max_diff": prefix_diff,
        "ve_tok_scales_0_6": [round(sc_enc, 6), round(sc_dec, 6)],
        "repeat_equal": True,
    }


def main():
    torch.set_num_threads(2)
    ids = np.memmap("/data/train/tokens.bin", mode="r", dtype=np.uint32)[:97]
    _, tokens = np.unique(ids, return_inverse=True)
    r1 = test_step0_exactness_and_causal_fold(tokens)
    r2 = test_ve_all_proj_fn_parity()
    r3 = test_sharded_optim_swa_and_save_load(tokens)
    out = {**r1, **r2, **r3}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
