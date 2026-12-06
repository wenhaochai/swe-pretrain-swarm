"""Area A7 Shared FP32 Reference Unit-Test, SM90 NVRTC PTX/CUBIN Verifier & 4-Shape Parity Harness (`sr-47`).

Verifies forward & backward numerical equivalence against pure FP32 reference implementations across all four
main-line ladder hidden widths (`130M D=512`, `300M D=768`, `520M D=1024`, `1.2B D=2048`) and microbatch regimes
(`n_micro = 1` and `n_micro = 4`), plus `torch.inference_mode()` / `torch.no_grad()` safety and SM90 NVRTC compilation:
  1. `cuda_kernels.py`: `FusedDenseBF16CE` (9-cat weights, `HomoConj-CE`, `z_loss`, `a_mask`, `DualSurface` `P^T`
     scatter, cross-microbatch `accum_wgrad` + `finalize_wgrad`, and `accum_stats` + `read_step_stats`) and
     `FusedBatchedMTPDenseBF16CE` (`[z2; z3]` single-pass `W_det` projection + 2-span CE + `dgrad`).
  2. `lexical.py`: `DualSurface` `embed` fwd+bwd, `compose_vocab` fwd+bwd, `scatter_surface_grad_`, `fold_surface_rows_`.
  3. `train.py`: `ToolCallMTPAdapter` (`head2`, `head3` fwd+bwd).
"""
import ctypes
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cuda_kernels as CK
import lexical as LEX
from train import ToolCallMTPAdapter

LADDER_WIDTHS = (512, 768, 1024, 2048)


def _make_surface_rows(vocab: int, device: torch.device) -> torch.Tensor:
    """Constructs a realistic 4-channel DualSurface row table `[V, 3]` (`lemma, prefix3, suffix3`) with non-owners."""
    rows = torch.arange(vocab, device=device, dtype=torch.long)[:, None].repeat(1, 3)
    c_start = (3 * vocab) // 4
    n_comp = vocab - c_start
    gen = torch.Generator(device="cpu").manual_seed(777)
    owners = torch.randint(0, c_start, (n_comp, 3), generator=gen, dtype=torch.long).to(device)
    rows[c_start:, :] = owners
    return rows


def verify_sm90_nvrtc_offline(vocab: int = 32768) -> dict:
    """Compiles all SM90 CE & aux kernels via NVRTC (`sm_90`) and verifies zero spills & IEEE div."""
    inc_dirs = CK._ensure_cuda_include_dirs()
    src, smem_elems = CK.build_ce_kernel_source(vocab, major=9)
    src_hyb_cs, hyb_shmem = CK.build_ce_hybrid_source(min_blocks=4, smem_vecs=8, store_cs=1)
    src_hyb_wb, _ = CK.build_ce_hybrid_source(min_blocks=4, smem_vecs=8, store_cs=0)
    src_smem_cs, _ = CK.build_ce_hybrid_source(min_blocks=3, smem_vecs=16, store_cs=1)
    src_reg = CK.build_ce_reg1024_source()
    src_aux = CK.build_ce_aux_source()

    for kname, ksrc, need_div in (
        ("dense_ce_joint_bf16_inplace_kernel", src, True),
        ("dense_ce_hybrid_bf16_inplace_kernel", src_hyb_cs, True),
        ("dense_ce_hybrid_bf16_inplace_kernel", src_hyb_wb, True),
        ("dense_ce_hybrid_bf16_inplace_kernel", src_smem_cs, True),
        ("dense_ce_reg1024_bf16_inplace_kernel", src_reg, True),
        ("scale_2span_bf16_inplace_kernel", src_aux, False),
        ("finalize_and_zero_ce_stats_kernel", src_aux, True),
    ):
        ptx_bytes, mangled = torch.cuda._utils._nvrtc_compile(
            ksrc,
            kname,
            compute_capability="90",
            cuda_include_dirs=inc_dirs,
            nvcc_options=["-lineinfo", "--use_fast_math"],
        )
        ptx_text = ptx_bytes.decode("utf-8", errors="replace") if isinstance(ptx_bytes, (bytes, bytearray)) else str(ptx_bytes)
        if need_div:
            assert "div.rn." in ptx_text, f"Expected IEEE-754 div.rn.* in {kname} PTX!"
        assert kname in mangled

    cubin_smem = 0
    cubin_hyb = 0
    cubin_reg = 0
    hyb_log = ""
    reg_log = ""
    sp = os.path.dirname(os.path.dirname(torch.__file__))
    nvrtc_so = os.path.join(sp, "nvidia", "cuda_nvrtc", "lib", "libnvrtc.so.12")
    if os.path.isfile(nvrtc_so):
        lib = ctypes.CDLL(nvrtc_so)
        for tag, ksrc in (
            ("smem", src),
            ("hybrid256_mb4_cs", src_hyb_cs),
            ("hybrid256_mb4_wb", src_hyb_wb),
            ("smem256_cs", src_smem_cs),
            ("reg1024", src_reg),
            ("aux", src_aux),
        ):
            prog = ctypes.c_void_p()
            c_src = ksrc.encode("utf-8")
            assert lib.nvrtcCreateProgram(ctypes.byref(prog), c_src, f"{tag}.cu".encode(), 0, None, None) == 0
            opts = [b"--gpu-architecture=sm_90", b"--use_fast_math", b"-lineinfo", b"--ptxas-options=-v"] + [
                f"-I{d}".encode("utf-8") for d in inc_dirs
            ]
            c_opts = (ctypes.c_char_p * len(opts))(*opts)
            rc = lib.nvrtcCompileProgram(prog, len(opts), c_opts)
            log_sz = ctypes.c_size_t()
            lib.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            buf = ctypes.create_string_buffer(max(1, log_sz.value))
            if log_sz.value > 1:
                lib.nvrtcGetProgramLog(prog, buf)
            log_txt = buf.value.decode("utf-8", "replace")
            if rc != 0:
                raise RuntimeError(f"NVRTC sm_90 CUBIN compile failed ({tag}):\n{log_txt}")
            assert "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in log_txt, (
                f"Expected zero register spills in {tag}:\n{log_txt}"
            )
            csz = ctypes.c_size_t()
            lib.nvrtcGetCUBINSize(prog, ctypes.byref(csz))
            if tag == "smem":
                cubin_smem = int(csz.value)
            elif tag == "hybrid256_mb4_cs":
                cubin_hyb = int(csz.value)
                hyb_log = " | ".join(ln.strip() for ln in log_txt.splitlines() if "registers" in ln or "spill" in ln)
            elif tag == "reg1024":
                cubin_reg = int(csz.value)
                reg_log = " | ".join(ln.strip() for ln in log_txt.splitlines() if "registers" in ln or "spill" in ln)
            lib.nvrtcDestroyProgram(ctypes.byref(prog))

    return {
        "vocab": vocab,
        "smem256_bytes": smem_elems * 2,
        "hybrid256_smem_bytes": hyb_shmem,
        "cubin_smem_bytes": cubin_smem,
        "cubin_hybrid256_bytes": cubin_hyb,
        "cubin_reg1024_bytes": cubin_reg,
        "hybrid256_ptxas": hyb_log,
        "reg1024_ptxas": reg_log,
    }


def _fp32_ref_ce_and_grads(
    h_list, W_raw, surf_rows, tgt_list, w_list, amask_list, conj_list,
    w_tot, min_denom: float, beta_conj: float, z_coeff: float,
):
    V = W_raw.shape[0]
    W_p = W_raw.detach().float().clone().requires_grad_(True)
    W_eff = LEX.compose_vocab(W_p, surf_rows) if surf_rows is not None else W_p
    inv_w = 1.0 / w_tot.float().clamp(min=min_denom)

    loss_tot = torch.zeros((), device=W_raw.device, dtype=torch.float32)
    a_nll_tot = torch.zeros((), device=W_raw.device, dtype=torch.float32)
    a_cnt_tot = torch.zeros((), device=W_raw.device, dtype=torch.float32)
    h_refs = []

    for h_m, tgt_m, w_m, am_m, conj_m in zip(h_list, tgt_list, w_list, amask_list, conj_list):
        hr = h_m.detach().float().clone().requires_grad_(True)
        h_refs.append(hr)
        valid = (tgt_m >= 0) & (tgt_m < V)
        t_safe = tgt_m.clamp(min=0, max=V - 1)
        w_eff = torch.where(valid, w_m.float(), torch.zeros_like(w_m, dtype=torch.float32))
        logits = hr @ W_eff.t()
        lse = torch.logsumexp(logits, dim=-1)
        logp = logits - lse[:, None]
        nll_t = F.nll_loss(logp, t_safe, reduction="none")
        if beta_conj > 0.0 and conj_m is not None:
            has_c = valid & (conj_m >= 0) & (conj_m < V) & (conj_m != tgt_m)
            c_safe = conj_m.clamp(min=0, max=V - 1)
            nll_c = F.nll_loss(logp, c_safe, reduction="none")
            nll_eff = torch.where(has_c, (1.0 - beta_conj) * nll_t + beta_conj * nll_c, nll_t)
        else:
            nll_eff = nll_t
        if z_coeff > 0.0:
            nll_eff = nll_eff + z_coeff * (lse * lse)
        loss_m = (nll_eff * w_eff).sum() * inv_w
        loss_m.backward(retain_graph=True)
        loss_tot = loss_tot + loss_m.detach()
        if am_m is not None:
            am_eff = torch.where(valid, am_m.float(), torch.zeros_like(am_m, dtype=torch.float32))
            a_nll_tot = a_nll_tot + (nll_t.detach() * am_eff).sum()
            a_cnt_tot = a_cnt_tot + am_eff.sum()

    return loss_tot, a_nll_tot, a_cnt_tot, [hr.grad for hr in h_refs], W_p.grad


def _clear_lex_meta_cache() -> None:
    mc = getattr(LEX, "_META_CACHE", None)
    if isinstance(mc, dict):
        mc.clear()


def test_part1_head_and_mtp(device: torch.device):
    is_cuda = (device.type == "cuda")
    act_dt = torch.bfloat16 if is_cuda else torch.float32
    V = 32768 if is_cuda else 2048
    loss_tol = 1e-2 if is_cuda else 1e-5
    grad_tol = 2e-2 if is_cuda else 1e-5
    _live_surf: list[torch.Tensor] = []

    for D in LADDER_WIDTHS:
        _clear_lex_meta_cache()
        surf_rows = _make_surface_rows(V, device)
        _live_surf.append(surf_rows)
        gen = torch.Generator(device="cpu").manual_seed(1000 + D)
        W_raw = (torch.randn((V, D), generator=gen, dtype=torch.float32) * 0.04).to(device=device, dtype=act_dt)
        LEX.zero_non_owner_(W_raw, surf_rows)
        W_act = LEX.compose_vocab(W_raw, surf_rows).detach()

        for n_micro in (1, 4):
            N_micro = 256 if not is_cuda else 512
            chunk = 128 if not is_cuda else 256  # exercise multi-chunk + multi-microbatch simultaneously
            ws = CK.DenseBF16CEWorkspace(chunk=chunk, vocab=V, hidden=D, device=device, world=1, surf_rows=surf_rows)
            g_head_sh = torch.zeros_like(ws.gW_fp32_pad)

            h_list, tgt_list, w_list, am_list, conj_list = [], [], [], [], []
            w_sum = torch.zeros((), device=device, dtype=torch.float32)
            for m_i in range(n_micro):
                hm = (torch.randn((N_micro, D), generator=gen, dtype=torch.float32) * 0.5).to(device=device, dtype=act_dt)
                tm = torch.randint(0, V, (N_micro,), generator=gen, dtype=torch.long).to(device)
                tm[::17] = -1  # boundary / invalid target rows
                cm = torch.randint(0, V, (N_micro,), generator=gen, dtype=torch.long).to(device)
                cm[::3] = -1
                cm[1::7] = tm[1::7]
                wm = torch.rand((N_micro,), generator=gen, dtype=torch.float32).to(device)
                wm[:32] = 0.0  # zero-weight rows (some with ta_mask=1 to exercise Pass-2 w_i==0 fast exit!)
                am = (torch.rand((N_micro,), generator=gen, dtype=torch.float32) > 0.65).float().to(device)
                w_sum = w_sum + wm[tm >= 0].sum()
                h_list.append(hm)
                tgt_list.append(tm)
                w_list.append(wm)
                am_list.append(am)
                conj_list.append(cm)

            m2, m3 = 96, 80
            mtp_ws = CK.DenseBF16CEWorkspace(
                chunk=2 * max(m2, m3), vocab=V, hidden=D, device=device, world=1, alloc_wgrad=False,
                alloc_z_cat=False, shared_buf_bf16=ws.buf_bf16, alloc_gz_cat=True,
            )
            z2_in = (torch.randn((m2, D), generator=gen, dtype=torch.float32) * 0.5).to(device=device, dtype=act_dt)
            z3_in = (torch.randn((m3, D), generator=gen, dtype=torch.float32) * 0.5).to(device=device, dtype=act_dt)
            t2 = torch.randint(0, V, (m2,), generator=gen, dtype=torch.long).to(device)
            t3 = torch.randint(0, V, (m3,), generator=gen, dtype=torch.long).to(device)
            w2 = torch.rand((m2,), generator=gen, dtype=torch.float32).to(device)
            w3 = torch.rand((m3,), generator=gen, dtype=torch.float32).to(device)
            w2[:8] = 0.0
            w_stats = torch.stack([w_sum, w2.sum(), w3.sum()])

            # 1) Test hot-loop `accum_stats=True` + cross-microbatch `accum_wgrad` / `finalize_wgrad` + multi-root bwd
            ws.reset_step_stats()
            mtp_ws.release_step_buffers()
            h_cands = []
            for m_i in range(n_micro):
                is_last = (m_i == n_micro - 1)
                hc = h_list[m_i].detach().clone().requires_grad_(True)
                h_cands.append(hc)
                loss_m = CK.FusedDenseBF16CE.apply(
                    hc, W_act, tgt_list[m_i], w_list[m_i], am_list[m_i],
                    w_stats, None, 1.0, ws,
                    (g_head_sh if is_last else None), None, None,
                    conj_list[m_i], 0.10, True, 2e-4,
                    (m_i > 0), is_last, True, 0, True,
                )
                if m_i == 0:
                    z2_c = z2_in.detach().clone().requires_grad_(True)
                    z3_c = z3_in.detach().clone().requires_grad_(True)
                    z_both = torch.cat((z2_c * 1.0, z3_c * 1.0), dim=0)
                    loss_mtp = CK.FusedBatchedMTPDenseBF16CE.apply(
                        z_both[:m2], z_both[m2:], W_act.detach(), t2, t3, w2, w3, w_stats,
                        0.12, 0.06, 8.0, mtp_ws, True, True,
                    )
                    torch.autograd.backward((loss_m, loss_mtp), ws.one_pair)
                else:
                    torch.autograd.backward((loss_m,), ws.one_single)

            loss_step_chk, a_nll, a_cnt = ws.read_step_stats()
            loss_step, a_nll_div = ws.read_and_reset_step_stats()
            loss_zero, a_nll_zero = ws.read_and_reset_step_stats()
            assert float(loss_zero.item()) == 0.0 and float(a_nll_zero.item()) == 0.0
            assert loss_step.untyped_storage().data_ptr() != loss_zero.untyped_storage().data_ptr()
            assert abs(float(loss_step.item()) - float(loss_step_chk.item())) <= 1e-5
            ref_anll_div = float((a_nll / a_cnt.clamp(min=1.0)).item())
            assert abs(float(a_nll_div.item()) - ref_anll_div) <= 1e-5
            ref_loss, ref_anll, ref_acnt, ref_ghs, ref_gW = _fp32_ref_ce_and_grads(
                h_list, W_raw, surf_rows, tgt_list, w_list, am_list, conj_list,
                w_stats[0], 1.0, 0.10, 2e-4,
            )

            assert abs(float(loss_step.item()) - float(ref_loss.item())) < loss_tol, (
                f"D={D} n_micro={n_micro} loss mismatch: {loss_step.item()} vs {ref_loss.item()}"
            )
            assert abs(float(a_nll.item()) - float(ref_anll.item())) < (2e-1 if is_cuda else 1e-3)
            assert abs(float(a_cnt.item()) - float(ref_acnt.item())) < 1e-4
            for m_i in range(n_micro):
                gh_rel = float((h_cands[m_i].grad.float() - ref_ghs[m_i]).norm() / ref_ghs[m_i].norm().clamp(min=1e-8))
                assert gh_rel < grad_tol, f"D={D} m_i={m_i} gh_rel={gh_rel}"
            gw_rel = float((g_head_sh[:V] - ref_gW).norm() / ref_gW.norm().clamp(min=1e-8))
            assert gw_rel < grad_tol, f"D={D} n_micro={n_micro} gw_rel={gw_rel}"

            # Verify batched MTP `z2, z3` gradients and standalone `accum_stats=False` MTP loss against FP32 ref
            z2_r = z2_in.detach().float().clone().requires_grad_(True)
            z3_r = z3_in.detach().float().clone().requires_grad_(True)
            W_det_f = W_act.detach().float()
            lp2 = F.log_softmax(z2_r @ W_det_f.t(), dim=-1)
            lp3 = F.log_softmax(z3_r @ W_det_f.t(), dim=-1)
            l_mtp_ref = (
                0.12 * (F.nll_loss(lp2, t2, reduction="none") * w2).sum() / w_stats[1].clamp(min=8.0)
                + 0.06 * (F.nll_loss(lp3, t3, reduction="none") * w3).sum() / w_stats[2].clamp(min=8.0)
            )
            l_mtp_ref.backward()
            gz2_rel = float((z2_c.grad.float() - z2_r.grad).norm() / z2_r.grad.norm().clamp(min=1e-8))
            gz3_rel = float((z3_c.grad.float() - z3_r.grad).norm() / z3_r.grad.norm().clamp(min=1e-8))
            assert gz2_rel < grad_tol and gz3_rel < grad_tol, f"D={D} gz2_rel={gz2_rel} gz3_rel={gz3_rel}"

            l_mtp_val = CK.FusedBatchedMTPDenseBF16CE.apply(
                z2_in.detach(), z3_in.detach(), W_act.detach(), t2, t3, w2, w3, w_stats,
                0.12, 0.06, 8.0, mtp_ws, False,
            )
            assert abs(float(l_mtp_val.item()) - float(l_mtp_ref.item())) < loss_tol

            # 2) Verify `torch.inference_mode()` and `torch.no_grad()` safety (`save_for_backward` never touched)
            with torch.inference_mode():
                l_inf = CK.FusedDenseBF16CE.apply(
                    h_list[0], W_act, tgt_list[0], w_list[0], am_list[0],
                    w_stats, None, 1.0, ws, None, None, None,
                    conj_list[0], 0.10, False, 2e-4, False, False, False, 0,
                )
                l_mtp_inf = CK.FusedBatchedMTPDenseBF16CE.apply(
                    z2_in, z3_in, W_act, t2, t3, w2, w3, w_stats,
                    0.12, 0.06, 8.0, mtp_ws, False,
                )
                assert torch.isfinite(l_inf) and torch.isfinite(l_mtp_inf)
    _clear_lex_meta_cache()


def test_part2_and_part3_interfaces(device: torch.device):
    """Shared FP32 reference checks for `lexical.py` (Part 2) and `ToolCallMTPAdapter` (Part 3) across ladder widths."""
    is_cuda = (device.type == "cuda")
    act_dt = torch.bfloat16 if is_cuda else torch.float32
    V = 4096 if is_cuda else 1024
    tol = 2e-2 if is_cuda else 1e-5
    _live_surf: list[torch.Tensor] = []

    for D in LADDER_WIDTHS:
        _clear_lex_meta_cache()
        surf_rows = _make_surface_rows(V, device)
        _live_surf.append(surf_rows)
        gen = torch.Generator(device="cpu").manual_seed(2000 + D)
        emb_w = (torch.randn((V, D), generator=gen, dtype=torch.float32) * 0.04).to(device=device, dtype=act_dt)
        LEX.zero_non_owner_(emb_w, surf_rows)
        ids = torch.randint(0, V, (384,), generator=gen, dtype=torch.long).to(device)

        # LEX.embed vs FP32 compose_vocab + index_select
        w1 = emb_w.detach().clone().requires_grad_(True)
        out1 = LEX.embed(ids, w1, surf_rows)
        g_out = torch.randn_like(out1)
        (out1 * g_out).sum().backward()

        w2 = emb_w.detach().float().clone().requires_grad_(True)
        s1, s2, s3 = D // 2, (3 * D) // 4, (7 * D) // 8
        w2_full = torch.cat(
            [
                w2[:, :s1],
                w2[:, s1:s2].index_select(0, surf_rows[:, 0]),
                w2[:, s2:s3].index_select(0, surf_rows[:, 1]),
                w2[:, s3:].index_select(0, surf_rows[:, 2]),
            ],
            dim=-1,
        )
        out2 = w2_full.index_select(0, ids)
        (out2 * g_out.float()).sum().backward()
        assert float((out1.float() - out2).abs().max().item()) <= (0.0 if not is_cuda else 1e-3)
        assert float((w1.grad.float() - w2.grad).norm() / w2.grad.norm().clamp(min=1e-8)) < tol

        # LEX.fold_surface_rows_ exact check
        wf_a = emb_w.detach().clone()
        wf_b = LEX.compose_vocab(emb_w.detach().clone(), surf_rows)
        LEX.fold_surface_rows_(wf_a, surf_rows)
        assert torch.equal(wf_a, wf_b)

        # ToolCallMTPAdapter fwd + bwd vs pure FP32 reference
        mtp = ToolCallMTPAdapter(D, eps=1e-6).to(device)
        mtp.init_weights(seed=7)
        mtp_ref = ToolCallMTPAdapter(D, eps=1e-6).to(device)
        mtp_ref.load_state_dict(mtp.state_dict())

        h_in = (torch.randn((64, D), generator=gen, dtype=torch.float32) * 0.5).to(device=device, dtype=act_dt).requires_grad_(True)
        e1 = (torch.randn((64, D), generator=gen, dtype=torch.float32) * 0.5).to(device=device, dtype=act_dt)
        e2 = (torch.randn((64, D), generator=gen, dtype=torch.float32) * 0.5).to(device=device, dtype=act_dt)
        z2 = mtp.head2(h_in, e1)
        z3 = mtp.head3(h_in, e1, e2)
        (z2.float().sum() + 0.5 * z3.float().sum()).backward()

        h_ref = h_in.detach().float().clone().requires_grad_(True)
        z2_r = mtp_ref.head2(h_ref, e1.float())
        z3_r = mtp_ref.head3(h_ref, e1.float(), e2.float())
        (z2_r.sum() + 0.5 * z3_r.sum()).backward()

        assert float((z2.detach().float() - z2_r.detach()).norm() / z2_r.detach().norm().clamp(min=1e-8)) < tol
        assert float((z3.detach().float() - z3_r.detach()).norm() / z3_r.detach().norm().clamp(min=1e-8)) < tol
        assert float((h_in.grad.float() - h_ref.grad).norm() / h_ref.grad.norm().clamp(min=1e-8)) < tol
    _clear_lex_meta_cache()


def main():
    nvrtc_info = verify_sm90_nvrtc_offline(32768)
    print("SM90_NVRTC_CHECK PASS", nvrtc_info, flush=True)

    test_part1_head_and_mtp(torch.device("cpu"))
    test_part2_and_part3_interfaces(torch.device("cpu"))
    print("CPU_FP32_ALL_4_LADDER_WIDTHS PASS", LADDER_WIDTHS, flush=True)

    if torch.cuda.is_available():
        dev = torch.device("cuda")
        for D in LADDER_WIDTHS:
            assert CK.verify_dense_bf16_ce(32768, D, dev), f"verify_dense_bf16_ce failed at D={D}"
        test_part1_head_and_mtp(dev)
        test_part2_and_part3_interfaces(dev)
        print("CUDA_FP32_ALL_4_LADDER_WIDTHS PASS", LADDER_WIDTHS, flush=True)


if __name__ == "__main__":
    main()
