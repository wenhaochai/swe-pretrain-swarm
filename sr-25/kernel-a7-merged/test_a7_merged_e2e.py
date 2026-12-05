"""End-to-end 3-way A7 (`Part 1 + Part 2 + Part 3`) FP32 integration & inference_mode verifier."""
from __future__ import annotations

import os
import sys
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import cuda_kernels as CK
import lexical as LEX
import mtp_kernels as MK
from train import ToolCallMTPAdapter


def test_three_way_a7_e2e(device: torch.device | None = None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    V = 1024
    eos_id = 3

    for D, n_micro, micro, T, mtp_cap in [
        (512, 1, 2, 64, 32),
        (768, 1, 2, 64, 32),
        (1024, 4, 1, 48, 64),
        (2048, 4, 1, 32, 64),
    ]:
        gen = torch.Generator(device="cpu").manual_seed(9000 + D)
        surf_rows = torch.arange(V, dtype=torch.long)[:, None].repeat(1, 3)
        surf_rows[(3 * V) // 4 :, :] = torch.randint(0, (3 * V) // 4, (V - (3 * V) // 4, 3), generator=gen)
        # Ensure idempotent owner rows (`rows[rows[i, c], c] == rows[i, c]`) like real `LEX.surface_rows`
        for c in range(3):
            owners = torch.unique(surf_rows[:, c])
            surf_rows[owners, c] = owners
        surf_rows = surf_rows.to(device)

        phi_lut = torch.full((V,), -1, dtype=torch.long)
        phi_lut[10:20] = torch.arange(20, 30, dtype=torch.long)
        phi_lut[20:30] = torch.arange(10, 20, dtype=torch.long)
        phi_lut = phi_lut.to(device)
        conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)
        mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
        w_lut_9 = [0.05, 0.02, 0.14, 0.10, 0.14, 0.18, 1.0, 1.0, 0.21]

        B = n_micro * micro
        N_micro = micro * T
        mtp_cap_micro = max(8, min(mtp_cap // n_micro, N_micro))

        ids_bl = torch.randint(4, V, (B, T), generator=gen, dtype=torch.long)
        ids_bl[:, T // 2] = eos_id
        ids_bl = ids_bl.to(device)
        cats_bl = torch.randint(0, 9, (B, T), generator=gen, dtype=torch.uint8).to(device)

        def _fake_doc_bounds(ids_2d, eos_id=eos_id):
            return torch.tensor([0, ids_2d.numel()], dtype=torch.int32, device=ids_2d.device), ids_2d.shape[1]

        # Build twin models / embeddings / heads / MTP modules
        emb_ref = (torch.randn((V, D), generator=gen, dtype=torch.float32) * 0.04).to(device)
        LEX.zero_non_owner_(emb_ref, surf_rows)
        emb_mrg = emb_ref.clone().requires_grad_(True)
        emb_ref.requires_grad_(True)

        W_base = (torch.randn((V, D), generator=gen, dtype=torch.float32) * 0.04).to(device)
        LEX.zero_non_owner_(W_base, surf_rows)
        W_ref = LEX.compose_vocab(W_base.detach(), surf_rows).detach().clone().requires_grad_(True)
        W_mrg = W_ref.detach().clone().requires_grad_(True)

        mtp_ref = ToolCallMTPAdapter(D, eps=1e-6).to(device)
        mtp_ref.init_weights(seed=42)
        mtp_ref.head2._use_fused = False
        mtp_ref.head3._use_fused = False
        mtp_mrg = ToolCallMTPAdapter(D, eps=1e-6).to(device)
        mtp_mrg.init_weights(seed=42)

        h_raw_list = [
            (torch.randn((N_micro, D), generator=gen, dtype=torch.float32) * 0.2).to(device)
            for _ in range(n_micro)
        ]

        # --- Reference stock v1_130m path ---
        torch.manual_seed(12345 + D)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(12345 + D)
        w_lut_t = torch.tensor(w_lut_9, dtype=torch.float32, device=device)
        micro_ref = []
        w_tot = torch.zeros((), device=device)
        w2_tot = torch.zeros((), device=device)
        w3_tot = torch.zeros((), device=device)
        for m_i in range(n_micro):
            ids_2d = ids_bl[m_i * micro : (m_i + 1) * micro]
            cats_2d = cats_bl[m_i * micro : (m_i + 1) * micro]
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
            conj_m = torch.where(conj_cat_lut.index_select(0, cat_idx) & valid, phi_lut.index_select(0, tgt_1d), -1)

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
        mtp_ws_ref = CK.DenseBF16CEWorkspace(chunk=mtp_cap_micro, vocab=V, hidden=D, device=device, world=1, alloc_wgrad=False)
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
            e_tok = LEX.embed_eager(ids_1d, emb_ref, surf_rows)
            h_var = (h_raw_list[m_i] + e_tok).requires_grad_(True)
            h_var.retain_grad()
            h_in_refs.append(h_var)
            if n_micro == 1:
                lm = CK.FusedDenseBF16CE.apply(
                    h_var, W_ref, tgt_1d, w_m, a_mask_m, w_stats_ref[0], None, 1.0,
                    ws_ref, g_head_ref, None, stats_ref, conj_m, 0.10, True, 0.0,
                )
            else:
                lm = CK.FusedDenseBF16CE.apply(
                    h_var, W_ref, tgt_1d, w_m, a_mask_m, w_stats_ref[0], None, 1.0,
                    ws_ref, None, None, stats_ref, conj_m, 0.10, True, 0.0,
                )
                gW_acc_ref.add_(ws_ref.gW_fp32_pad)
                if is_last:
                    g_head_ref.copy_(gW_acc_ref)
            anll_ref = anll_ref + stats_ref[0]
            acnt_ref = acnt_ref + stats_ref[1]
            loss_step_ref = loss_step_ref + lm.detach()

            z2 = mtp_ref.head2(h_var.index_select(0, idx2), emb_det_ref.index_select(0, tgt_1d.index_select(0, idx2)))
            l2 = CK.FusedDenseBF16CE.apply(
                z2, W_ref.detach(), tgt_1d.index_select(0, idx2 + 1), w2_sel, None,
                w_stats_ref[1], None, 8.0, mtp_ws_ref, None, None, None, None, 0.0, False, 0.0,
            )
            z3 = mtp_ref.head3(
                h_var.index_select(0, idx3),
                emb_det_ref.index_select(0, tgt_1d.index_select(0, idx3)),
                emb_det_ref.index_select(0, tgt_1d.index_select(0, idx3 + 1)),
            )
            l3 = CK.FusedDenseBF16CE.apply(
                z3, W_ref.detach(), tgt_1d.index_select(0, idx3 + 2), w3_sel, None,
                w_stats_ref[2], None, 8.0, mtp_ws_ref, None, None, None, None, 0.0, False, 0.0,
            )
            (lm + 0.15 * l2 + 0.08 * l3).backward()
        LEX.scatter_surface_grad_eager_(emb_ref.grad, surf_rows)

        # --- Merged Part 1 + Part 2 (Gen-3) + Part 3 path ---
        torch.manual_seed(12345 + D)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(12345 + D)
        prep_ws = MK.StepMTPPrepWorkspace(
            n_micro=n_micro, micro=micro, seq_len=T, mtp_cap_micro=mtp_cap_micro,
            phi_lut_gpu=phi_lut, conj_cat_lut=conj_cat_lut, mtp_cat_lut=mtp_cat_lut,
            eos_id=eos_id, device=device,
        )
        micro_mrg, w_stats_mrg = prep_ws.run_prep(
            ids_bl, cats_bl, w_lut_9, 0.10, 0.15, 0.08, _fake_doc_bounds
        )
        if device.type == "cpu":
            assert torch.allclose(w_stats_mrg, w_stats_ref, atol=1e-6), f"w_stats mismatch at D={D}"

        ws_mrg = CK.DenseBF16CEWorkspace(chunk=N_micro, vocab=V, hidden=D, device=device, world=1, surf_rows=surf_rows)
        mtp_ws_mrg = CK.DenseBF16CEWorkspace(
            chunk=2 * mtp_cap_micro, vocab=V, hidden=D, device=device, world=1, alloc_wgrad=False, alloc_z_cat=True
        )
        g_head_mrg = torch.zeros((V, D), dtype=torch.float32, device=device)
        emb_mrg.grad = torch.zeros((V, D), dtype=torch.float32, device=device)
        LEX.begin_step_embed_grad(emb_mrg, surf_rows)
        ws_mrg.reset_step_stats()
        h_in_mrgs = []

        # Note: on CUDA, StepMTPPrepWorkspace uses Philox jitter vs torch.rand_like on reference;
        # feed identical `idx2, w2_sel, idx3, w3_sel` when testing exact numerical equivalence on CUDA.
        for m_i, (
            ids_1d, _cu, _mx, tgt_1d, w_m, a_mask_m, conj_m,
            idx2, w2_sel, tgt2_pre, idx3, w3_sel, tgt3_pre, tok_ids_m,
        ) in enumerate(micro_mrg):
            if device.type == "cuda":
                _, _, _, _, _, idx2, w2_sel, idx3, w3_sel = micro_ref[m_i]
                tgt2_pre = tgt_1d.index_select(0, idx2 + 1)
                tgt3_pre = tgt_1d.index_select(0, idx3 + 2)
                tok_ids_m = torch.cat([
                    tgt_1d.index_select(0, idx2),
                    tgt_1d.index_select(0, idx3),
                    tgt_1d.index_select(0, idx3 + 1),
                ], dim=0)
                w_stats_use = w_stats_ref
            else:
                w_stats_use = w_stats_mrg

            is_last = (m_i == n_micro - 1)
            e_tok = LEX.embed(ids_1d, emb_mrg, surf_rows)
            h_var = (h_raw_list[m_i] + e_tok).requires_grad_(True)
            h_var.retain_grad()
            h_in_mrgs.append(h_var)

            h_for_ce, h2_in, h3_in = MK.MTPForkGather.apply(h_var, idx2, idx3, True)
            lm = CK.FusedDenseBF16CE.apply(
                h_for_ce, W_mrg, tgt_1d, w_m, a_mask_m,
                w_stats_use, None, 1.0, ws_mrg,
                (g_head_mrg if is_last else None), None, None,
                conj_m, 0.10, True, 0.0,
                (m_i > 0), is_last, True, 0, True,
            )
            e_all = LEX.embed(tok_ids_m, emb_mrg.detach(), surf_rows)
            m2, m3 = idx2.numel(), idx3.numel()
            z2 = mtp_mrg.head2(h2_in, e_all[:m2])
            z3 = mtp_mrg.head3(h3_in, e_all[m2 : m2 + m3], e_all[m2 + m3 : m2 + 2 * m3])
            l_mtp = CK.FusedBatchedMTPDenseBF16CE.apply(
                z2, z3, W_mrg.detach(), tgt2_pre, tgt3_pre, w2_sel, w3_sel, w_stats_use,
                0.15, 0.08, 8.0, mtp_ws_mrg, True, True,
            )
            (lm + l_mtp).backward()

        LEX.finish_step_embed_grad()
        loss_step_mrg, anll_mrg, acnt_mrg = ws_mrg.read_step_stats()

        loss_diff = abs(float(loss_step_mrg.item()) - float(loss_step_ref.item()))
        anll_diff = abs(float((anll_mrg / acnt_mrg.clamp(min=1.0)).item()) - float((anll_ref / acnt_ref.clamp(min=1.0)).item()))
        gW_diff = float((g_head_mrg - g_head_ref).abs().max().item())
        gEmb_diff = float((emb_mrg.grad - emb_ref.grad).abs().max().item())
        gh_diff = max(float((hm.grad - hr.grad).abs().max().item()) for hm, hr in zip(h_in_mrgs, h_in_refs))
        gmtp_diff = max(
            float((pm.grad - pr.grad).abs().max().item())
            for pm, pr in zip(mtp_mrg.parameters(), mtp_ref.parameters())
        )
        assert loss_diff < 1e-5, f"D={D}: loss_diff={loss_diff}"
        assert anll_diff < 1e-5, f"D={D}: anll_diff={anll_diff}"
        assert gW_diff < 5e-5, f"D={D}: gW_diff={gW_diff}"
        assert gEmb_diff < 5e-5, f"D={D}: gEmb_diff={gEmb_diff}"
        assert gh_diff < 5e-5, f"D={D}: gh_diff={gh_diff}"
        assert gmtp_diff < 5e-5, f"D={D}: gmtp_diff={gmtp_diff}"
        print(
            f"[test_a7_merged_e2e] PASS D={D:4d} n_micro={n_micro} dev={device.type}: "
            f"loss_diff={loss_diff:.2e} anll_diff={anll_diff:.2e} "
            f"gW={gW_diff:.2e} gEmb={gEmb_diff:.2e} gh={gh_diff:.2e} gMTP={gmtp_diff:.2e}",
            flush=True,
        )


if __name__ == "__main__":
    test_three_way_a7_e2e()
