"""End-to-end 3-way A7 Gen-14 (`Part 1 + Part 2 + Part 3 Gen-2`) FP32/BF16 integration & inference_mode verifier."""
from __future__ import annotations

import os
import sys
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import cuda_kernels as CK
import lexical as LEX
import model as M
import mtp_kernels as MK
from train import ToolCallMTPAdapter


def _clear_lex_meta_cache() -> None:
    mc = getattr(LEX, "_META_CACHE", None)
    if isinstance(mc, dict):
        mc.clear()


def _run_three_way_suite(device: torch.device, vocab: int, dtype: torch.dtype):
    V = int(vocab)
    eos_id = 3
    is_bf16 = (dtype == torch.bfloat16)
    _live_surf_rows: list[torch.Tensor] = []

    for D, n_micro, micro, T, mtp_cap in [
        (512, 1, 2, 64, 32),
        (768, 1, 2, 64, 32),
        (1024, 4, 1, 48, 64),
        (2048, 4, 1, 32, 64),
    ]:
        _clear_lex_meta_cache()
        gen = torch.Generator(device="cpu").manual_seed(9000 + D)
        surf_rows_cpu = torch.arange(V, dtype=torch.long)[:, None].repeat(1, 3)
        surf_rows_cpu[(3 * V) // 4 :, :] = torch.randint(
            0, (3 * V) // 4, (V - (3 * V) // 4, 3), generator=gen
        )
        for c in range(3):
            owners = torch.unique(surf_rows_cpu[:, c])
            surf_rows_cpu[owners, c] = owners
        surf_rows = surf_rows_cpu.to(device=device)
        _live_surf_rows.append(surf_rows)

        phi_lut = torch.full((V,), -1, dtype=torch.long, device=device)
        phi_lut[10:20] = torch.arange(20, 30, dtype=torch.long, device=device)
        phi_lut[20:30] = torch.arange(10, 20, dtype=torch.long, device=device)
        conj_cat_lut = torch.tensor(
            [True, False, True, True, False, False, False, False, True],
            dtype=torch.bool,
            device=device,
        )
        mtp_cat_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0],
            dtype=torch.float32,
            device=device,
        )
        w_lut_9 = [0.05, 0.02, 0.14, 0.10, 0.14, 0.18, 1.0, 1.0, 0.21]

        B = n_micro * micro
        N_micro = micro * T
        mtp_cap_micro = max(8, min(mtp_cap // n_micro, N_micro))

        ids_bl = torch.randint(4, V, (B, T), generator=gen, dtype=torch.long).to(device)
        ids_bl[:, T // 2] = eos_id
        cats_bl = torch.randint(0, 9, (B, T), generator=gen, dtype=torch.uint8).to(device)

        emb_init = (torch.randn((V, D), generator=gen, dtype=torch.float32) * 0.04).to(device)
        LEX.zero_non_owner_(emb_init, surf_rows)
        emb_ref = emb_init.clone().requires_grad_(True)
        emb_mrg = emb_init.clone().requires_grad_(True)

        W_base = (torch.randn((V, D), generator=gen, dtype=torch.float32) * 0.04).to(device)
        LEX.zero_non_owner_(W_base, surf_rows)
        W_comp = LEX.compose_vocab(W_base.detach(), surf_rows).to(dtype=dtype).detach()
        W_ref = W_comp.clone().requires_grad_(True)
        W_mrg = W_comp.clone().requires_grad_(True)

        mtp_ref = ToolCallMTPAdapter(D, eps=1e-6).to(device)
        mtp_ref.init_weights(seed=42)
        mtp_ref.head2._use_fused = False
        mtp_ref.head3._use_fused = False
        mtp_mrg = ToolCallMTPAdapter(D, eps=1e-6).to(device)
        mtp_mrg.init_weights(seed=42)

        h_raw_list = [
            (torch.randn((N_micro, D), generator=gen, dtype=torch.float32) * 0.2).to(device=device, dtype=dtype)
            for _ in range(n_micro)
        ]

        # Check torch.inference_mode() safety & mixed `(h: bf16, e: fp32)` parity across single & dual ops
        with torch.inference_mode():
            e_inf = LEX.embed(ids_bl[0], emb_mrg, surf_rows)
            assert e_inf.dtype == torch.float32
            z2_inf_s = mtp_mrg.head2(h_raw_list[0][:8], e_inf[:8])
            z2_inf_d, z3_inf_d = MK.horizon_heads_dual_forward(
                mtp_mrg, h_raw_list[0][:8], h_raw_list[0][8:16], e_inf[:8], e_inf[8:16], e_inf[16:24]
            )
            z2_inf_ref = mtp_ref.head2(h_raw_list[0][:8], e_inf[:8])
            z3_inf_ref = mtp_ref.head3(h_raw_list[0][8:16], e_inf[8:16], e_inf[16:24])
            assert bool(z2_inf_s.isfinite().all()) and bool(z2_inf_d.isfinite().all()) and bool(z3_inf_d.isfinite().all())
            inf_diff = max(
                float((z2_inf_s.float() - z2_inf_ref.float()).abs().max().item()),
                float((z2_inf_d.float() - z2_inf_ref.float()).abs().max().item()),
                float((z3_inf_d.float() - z3_inf_ref.float()).abs().max().item()),
            )
            assert inf_diff < (2e-2 if is_bf16 else 1e-5), f"inference_mode MTP diff={inf_diff}"

        # --- Reference stock v1_130m path ---
        torch.manual_seed(12345 + D)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(12345 + D)
        w_lut_t = torch.tensor(w_lut_9, dtype=torch.float32, device=device)
        micro_ref = []
        cu_mx_ref = []
        w_tot = torch.zeros((), device=device)
        w2_tot = torch.zeros((), device=device)
        w3_tot = torch.zeros((), device=device)
        for m_i in range(n_micro):
            ids_2d = ids_bl[m_i * micro : (m_i + 1) * micro]
            cats_2d = cats_bl[m_i * micro : (m_i + 1) * micro]
            cu_r, mx_r = M.doc_boundaries(ids_2d, eos_id=eos_id)
            cu_mx_ref.append((cu_r, mx_r))
            tgt_2d = torch.roll(ids_2d, -1, dims=1)
            cat_tgt_2d = torch.roll(cats_2d, -1, dims=1)
            boundary = (ids_2d == eos_id) | (tgt_2d == eos_id)
            boundary[:, -1] = True
            valid = (~boundary).reshape(-1)
            vf = valid.float()
            tgt_1d = tgt_2d.reshape(-1)
            cat_idx = cat_tgt_2d.reshape(-1).long()
            w_m = w_lut_t.index_select(0, cat_idx) * vf
            a_mask_m = ((cat_idx == 6) | (cat_idx == 7)).float() * vf
            w_tot = w_tot + w_m.sum()
            conj_m = torch.where(
                conj_cat_lut.index_select(0, cat_idx) & valid,
                phi_lut.index_select(0, tgt_1d),
                -1,
            )

            valid2 = valid[:-1] & valid[1:]
            w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.float()
            k2 = min(mtp_cap_micro, N_micro - 1)
            j2 = torch.rand_like(w2_cand) * (1e-4 * (w2_cand > 0.0).float())
            _, idx2 = torch.topk(w2_cand + j2, k=k2, largest=True, sorted=False)
            w2_sel = w2_cand.index_select(0, idx2)
            w2_tot = w2_tot + w2_sel.sum()

            valid3 = valid[:-2] & valid[1:-1] & valid[2:]
            w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.float()
            k3 = min(mtp_cap_micro, N_micro - 2)
            j3 = torch.rand_like(w3_cand) * (1e-4 * (w3_cand > 0.0).float())
            _, idx3 = torch.topk(w3_cand + j3, k=k3, largest=True, sorted=False)
            w3_sel = w3_cand.index_select(0, idx3)
            w3_tot = w3_tot + w3_sel.sum()
            micro_ref.append((ids_2d.reshape(-1), tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel))
        w_stats_ref = torch.stack([w_tot, w2_tot, w3_tot])

        ws_ref = CK.DenseBF16CEWorkspace(chunk=32, vocab=V, hidden=D, device=device, world=1, surf_rows=surf_rows)
        mtp_ws_ref = CK.DenseBF16CEWorkspace(
            chunk=mtp_cap_micro, vocab=V, hidden=D, device=device, world=1, alloc_wgrad=False
        )
        g_head_ref = torch.zeros((V, D), dtype=torch.float32, device=device)
        gW_acc_ref = torch.zeros((V, D), dtype=torch.float32, device=device) if n_micro > 1 else None
        stats_ref = [torch.zeros((), device=device), torch.zeros((), device=device)]
        loss_step_ref = torch.zeros((), device=device)
        anll_ref = torch.zeros((), device=device)
        acnt_ref = torch.zeros((), device=device)
        emb_det_ref = LEX.compose_vocab_eager(emb_ref.detach(), surf_rows)
        h_in_refs = []

        for m_i, (ids_1d, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel) in enumerate(micro_ref):
            is_last = (m_i == n_micro - 1)
            e_tok = LEX.embed_eager(ids_1d, emb_ref, surf_rows).to(dtype=dtype)
            h_var = (h_raw_list[m_i] + e_tok).detach().requires_grad_(True)
            h_var.retain_grad()
            h_in_refs.append(h_var)
            h_full = h_var + (e_tok - e_tok.detach())
            if n_micro == 1:
                lm = CK.FusedDenseBF16CE.apply(
                    h_full, W_ref, tgt_1d, w_m, a_mask_m, w_stats_ref[0], None, 1.0,
                    ws_ref, g_head_ref, [], stats_ref, conj_m, 0.10, True, 0.0,
                )
            else:
                lm = CK.FusedDenseBF16CE.apply(
                    h_full, W_ref, tgt_1d, w_m, a_mask_m, w_stats_ref[0], None, 1.0,
                    ws_ref, None, None, stats_ref, conj_m, 0.10, True, 0.0,
                )
            anll_ref = anll_ref + stats_ref[0]
            acnt_ref = acnt_ref + stats_ref[1]
            loss_step_ref = loss_step_ref + lm.detach()

            z2 = mtp_ref.head2(
                h_full.index_select(0, idx2),
                emb_det_ref.index_select(0, tgt_1d.index_select(0, idx2)),
            )
            l2 = CK.FusedDenseBF16CE.apply(
                z2, W_ref.detach(), tgt_1d.index_select(0, idx2 + 1), w2_sel, None,
                w_stats_ref[1], None, 8.0, mtp_ws_ref, None, None, None, None, 0.0, False, 0.0,
            )
            z3 = mtp_ref.head3(
                h_full.index_select(0, idx3),
                emb_det_ref.index_select(0, tgt_1d.index_select(0, idx3)),
                emb_det_ref.index_select(0, tgt_1d.index_select(0, idx3 + 1)),
            )
            l3 = CK.FusedDenseBF16CE.apply(
                z3, W_ref.detach(), tgt_1d.index_select(0, idx3 + 2), w3_sel, None,
                w_stats_ref[2], None, 8.0, mtp_ws_ref, None, None, None, None, 0.0, False, 0.0,
            )
            (lm + 0.15 * l2 + 0.08 * l3).backward()
            if n_micro > 1:
                gW_acc_ref.add_(ws_ref.gW_fp32_pad)
                if is_last:
                    g_head_ref.copy_(gW_acc_ref)
        LEX.scatter_surface_grad_eager_(emb_ref.grad, surf_rows)

        # --- Gen-14 Merged Part 1 + Part 2 (Gen-3) + Part 3 (Gen-2) path ---
        torch.manual_seed(12345 + D)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(12345 + D)
        prep_ws = MK.StepMTPPrepWorkspace(
            n_micro=n_micro,
            micro=micro,
            seq_len=T,
            mtp_cap_micro=mtp_cap_micro,
            phi_lut_gpu=phi_lut,
            conj_cat_lut=conj_cat_lut,
            mtp_cat_lut=mtp_cat_lut,
            eos_id=eos_id,
            device=device,
        )
        micro_mrg, w_stats_mrg = prep_ws.run_prep(
            ids_bl, cats_bl, w_lut_9, 0.10, 0.15, 0.08, M.doc_boundaries, defer_doc_sync=True
        )
        if device.type == "cpu":
            assert torch.allclose(w_stats_mrg, w_stats_ref, atol=1e-6), f"w_stats mismatch at D={D}"
        else:
            assert torch.allclose(w_stats_mrg[0], w_stats_ref[0], atol=1e-5), f"w_tot mismatch at D={D}"

        ws_mrg = CK.DenseBF16CEWorkspace(chunk=N_micro, vocab=V, hidden=D, device=device, world=1, surf_rows=surf_rows)
        mtp_ws_mrg = CK.DenseBF16CEWorkspace(
            chunk=2 * mtp_cap_micro, vocab=V, hidden=D, device=device, world=1, alloc_wgrad=False, alloc_z_cat=True
        )
        g_head_mrg = torch.zeros((V, D), dtype=torch.float32, device=device)
        ws_mrg.reset_step_stats()
        emb_mrg.grad = torch.zeros_like(emb_mrg)

        # Exercise BOTH standalone parameter `.grad` (`D in (512, 2048)`) AND `mtp_flat_buf` `.grad` (`D in (768, 1024)`)
        if D in (768, 1024):
            mtp_params_m = list(mtp_mrg.parameters())
            mtp_flat_m = torch.zeros(sum(p.numel() for p in mtp_params_m), dtype=torch.float32, device=device)
            off_m = 0
            for p in mtp_params_m:
                nm = p.numel()
                p.grad = mtp_flat_m[off_m : off_m + nm].view_as(p)
                off_m += nm
        else:
            for p in mtp_mrg.parameters():
                p.grad = torch.zeros_like(p)
        h_in_mrgs = []

        # On CUDA, `StepMTPPrepWorkspace` uses Philox jitter vs `torch.rand_like` on reference;
        # after checking `prep_ws` outputs & `resolve_doc_slices`, feed identical `idx2/idx3` on CUDA
        # so forward/backward math is compared at identical sampled positions even when ties straddle `k`.
        if device.type == "cuda":
            tok_chunks = []
            for m_i in range(n_micro):
                _, tgt_r, _, _, _, idx2_r, _, idx3_r, _ = micro_ref[m_i]
                tok_chunks.extend([
                    tgt_r.index_select(0, idx2_r),
                    tgt_r.index_select(0, idx3_r),
                    tgt_r.index_select(0, idx3_r + 1),
                ])
            tok_ids_step = torch.cat(tok_chunks, dim=0)
            emb_stride = tok_ids_step.numel() // n_micro
        else:
            t0_ids = micro_mrg[0][13]
            emb_stride = int(t0_ids.numel())
            tok_ids_step = torch.cat([mi[13] for mi in micro_mrg], dim=0)
        e_step_all = LEX.embed(tok_ids_step, emb_mrg.detach(), surf_rows)
        assert e_step_all.dtype == torch.float32

        LEX.begin_step_embed_grad(emb_mrg, surf_rows)
        micro_mrg = prep_ws.resolve_doc_slices(micro_mrg)
        for m_i, (cu_r, mx_r) in enumerate(cu_mx_ref):
            cu_m, mx_m = micro_mrg[m_i][1], micro_mrg[m_i][2]
            assert mx_m == mx_r and torch.equal(cu_m, cu_r), f"doc_boundaries mismatch at D={D}, m_i={m_i}"

        try:
            for m_i, (
                ids_1d, _cu, _mx, tgt_1d, w_m, a_mask_m, conj_m,
                idx2, w2_sel, tgt2_pre, idx3, w3_sel, tgt3_pre, _tok_ids_m,
            ) in enumerate(micro_mrg):
                if device.type == "cuda":
                    _, _, _, _, _, idx2, w2_sel, idx3, w3_sel = micro_ref[m_i]
                    tgt2_pre = tgt_1d.index_select(0, idx2 + 1)
                    tgt3_pre = tgt_1d.index_select(0, idx3 + 2)
                    w_stats_use = w_stats_ref
                else:
                    w_stats_use = w_stats_mrg

                is_last = (m_i == n_micro - 1)
                e_tok = LEX.embed(ids_1d, emb_mrg, surf_rows).to(dtype=dtype)
                h_var = (h_raw_list[m_i] + e_tok).detach().requires_grad_(True)
                h_var.retain_grad()
                h_in_mrgs.append(h_var)
                h_full = h_var + (e_tok - e_tok.detach())

                h_for_ce, h2_in, h3_in = MK.MTPForkGather.apply(h_full, idx2, idx3, True)
                lm = CK.FusedDenseBF16CE.apply(
                    h_for_ce, W_mrg, tgt_1d, w_m, a_mask_m,
                    w_stats_use, None, 1.0, ws_mrg,
                    (g_head_mrg if is_last else None), ([] if is_last else None), None,
                    conj_m, 0.10, True, 0.0,
                    (m_i > 0), is_last, True, 0, True,
                )
                e_all = e_step_all[m_i * emb_stride : (m_i + 1) * emb_stride]
                m2, m3 = idx2.numel(), idx3.numel()
                # Exercise BOTH `horizon_heads_dual_forward` (`D != 768`) AND single `head2`/`head3` (`D == 768`)
                if D != 768:
                    z2, z3 = MK.horizon_heads_dual_forward(
                        mtp_mrg, h2_in, h3_in, e_all[:m2], e_all[m2 : m2 + m3], e_all[m2 + m3 : m2 + 2 * m3]
                    )
                else:
                    z2 = mtp_mrg.head2(h2_in, e_all[:m2])
                    z3 = mtp_mrg.head3(h3_in, e_all[m2 : m2 + m3], e_all[m2 + m3 : m2 + 2 * m3])
                l_mtp = CK.FusedBatchedMTPDenseBF16CE.apply(
                    z2, z3, W_mrg.detach(), tgt2_pre, tgt3_pre, w2_sel, w3_sel, w_stats_use,
                    0.15, 0.08, 8.0, mtp_ws_mrg, True, True,
                )
                (lm + l_mtp).backward()
        finally:
            LEX.finish_step_embed_grad()

        loss_step_mrg, anll_mrg, acnt_mrg = ws_mrg.read_step_stats()

        loss_diff = abs(float(loss_step_mrg.item()) - float(loss_step_ref.item()))
        anll_diff = abs(
            float((anll_mrg / acnt_mrg.clamp(min=1.0)).item())
            - float((anll_ref / acnt_ref.clamp(min=1.0)).item())
        )
        gW_diff = float((g_head_mrg - g_head_ref).abs().max().item())
        gEmb_diff = float((emb_mrg.grad - emb_ref.grad).abs().max().item())
        gh_diff = max(float((hm.grad - hr.grad).abs().max().item()) for hm, hr in zip(h_in_mrgs, h_in_refs))
        if is_bf16:
            gmtp_diff = max(
                float((pm.grad - pr.grad).norm() / pr.grad.norm().clamp(min=1e-8))
                for pm, pr in zip(mtp_mrg.parameters(), mtp_ref.parameters())
            )
        else:
            gmtp_diff = max(
                float((pm.grad - pr.grad).abs().max().item())
                for pm, pr in zip(mtp_mrg.parameters(), mtp_ref.parameters())
            )
        tol_loss = 2e-2 if is_bf16 else 1e-5
        tol_grad = 5e-2 if is_bf16 else 2e-5
        assert loss_diff < tol_loss, f"D={D} ({device}/{dtype}): loss_diff={loss_diff}"
        assert anll_diff < tol_loss, f"D={D} ({device}/{dtype}): anll_diff={anll_diff}"
        assert gW_diff < tol_grad, f"D={D} ({device}/{dtype}): gW_diff={gW_diff}"
        assert gEmb_diff < tol_grad, f"D={D} ({device}/{dtype}): gEmb_diff={gEmb_diff}"
        assert gh_diff < tol_grad, f"D={D} ({device}/{dtype}): gh_diff={gh_diff}"
        assert gmtp_diff < tol_grad, f"D={D} ({device}/{dtype}): gmtp_diff={gmtp_diff}"
        print(
            f"[test_a7_merged_e2e] PASS {device.type}/{str(dtype).split('.')[-1]} V={V} D={D:4d} n_micro={n_micro}: "
            f"loss_diff={loss_diff:.2e} anll_diff={anll_diff:.2e} "
            f"gW={gW_diff:.2e} gEmb={gEmb_diff:.2e} gh={gh_diff:.2e} gMTP={gmtp_diff:.2e}",
            flush=True,
        )
    _clear_lex_meta_cache()


def test_three_way_a7_e2e(device: torch.device | None = None):
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        if device is not None and device.type == "cpu":
            _run_three_way_suite(torch.device("cpu"), vocab=1024, dtype=torch.float32)
            return
        _run_three_way_suite(torch.device("cpu"), vocab=1024, dtype=torch.float32)
        if torch.cuda.is_available():
            dev = device if (device is not None and device.type == "cuda") else torch.device("cuda", torch.cuda.current_device())
            _run_three_way_suite(dev, vocab=1024, dtype=torch.float32)
            _run_three_way_suite(dev, vocab=32768, dtype=torch.bfloat16)
    finally:
        _clear_lex_meta_cache()
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


if __name__ == "__main__":
    test_three_way_a7_e2e()
