"""Group D Main Line v2 G7: Zero-sync step orchestration, fused SM90 microbatch prep & doc_meta, and compiled TF-MTP.

Exact-same-math (`0.0 ULP` forward targets/weights/masks/doc_meta, identical RNG stream, `torch.inference_mode()` safe)
drop-in acceleration for `v1_130m` across all ladder sizes (`130M`, `300M`, `520M`, `1.2B`):

1. Eliminates both mid-step GPU->CPU stream synchronizations in `M.doc_boundaries` (`torch.nonzero` + `.max().item()`)
   by computing exact `int32` `cu_seqlens` in NumPy inside `InklingLoader`'s background prefetch thread before
   `pin_memory()` + async H2D transfer.
2. Replaces 14 eager kernel launches in `M.build_doc_meta` (`arange`, `searchsorted`, indexing, `log`, `same1/2/3`)
   with a single register binary-search SM90 Triton kernel (`_build_doc_meta_kernel`), `torch.inference_mode()` safe.
3. Replaces 22+9 eager kernel launches + 12 temporary tensor allocations at the start of `run_step` (`torch.roll`,
   boundary masks, `index_select` weights, `a_mask`, `HomoConj-CE` `conj_m`, and `TF-MTP-{2,3}` `w2_cand`/`w3_cand`)
   with a single L1-coalesced SM90 Triton kernel (`_prep_micro_targets_kernel`) writing into preallocated workspace
   buffers while preserving exact `torch.rand_like` RNG consumption order.
4. Compiles `ToolCallMTPAdapter` (`head2` and `head3` RMSNorm + concat + SwiGLU + residual + RMSNorm) via
   `torch.compile` (`~60` eager fwd+bwd launches -> fused Inductor kernels, warmed up before `clock.init()`).
5. Defers `args_nll.item()` D2H synchronization out of `clock.start()..clock.stop()` so non-logging steps (`49/50`)
   never stall on an extra host scalar read.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


def _use_triton(x: torch.Tensor) -> bool:
    if not _HAS_TRITON or os.environ.get("NANOTB_STEP_REF") == "1":
        return False
    if x.is_cuda:
        return True
    return os.environ.get("TRITON_INTERPRET") == "1"


def cu_seqlens_and_max_np(ids_2d: np.ndarray, eos_id: int) -> tuple[np.ndarray, int]:
    """Exact bit-identical NumPy counterpart of `M.doc_boundaries(ids_2d, eos_id)` -> `(cu int32, max_len int)`."""
    B, T = ids_2d.shape
    N = B * T
    if N == 0:
        return np.zeros(1, dtype=np.int32), 0
    starts = np.zeros((B, T), dtype=bool)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = np.flatnonzero(starts.reshape(-1))
    cu = np.empty(len(pos) + 1, dtype=np.int32)
    cu[:-1] = pos
    cu[-1] = N
    mx = int((cu[1:] - cu[:-1]).max())
    return cu, mx


if _HAS_TRITON:
    @triton.jit
    def _build_doc_meta_kernel(
        CU_PTR,
        DOC_START_PTR,
        DOC_END_PTR,
        LOG_SCALE_PTR,
        SAME1_PTR,
        SAME2_PTR,
        SAME3_PTR,
        N,
        K_SEGS,
        N_FLOOR_F,
        ALPHA_F,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N

        # Exact `torch.searchsorted(cu_seqlens[1:], idx, right=True)` via 20-step binary search
        lo = tl.zeros([BLOCK], dtype=tl.int32)
        hi = tl.full([BLOCK], K_SEGS, dtype=tl.int32)
        for _ in range(20):
            active = mask & (lo < hi)
            mid = (lo + hi) >> 1
            c_val = tl.load(CU_PTR + mid + 1, mask=active, other=2147483647)
            go_right = active & (c_val <= offs)
            lo = tl.where(go_right, mid + 1, lo)
            hi = tl.where(active & (~go_right), mid, hi)

        seg = lo
        ds = tl.load(CU_PTR + seg, mask=mask, other=0)
        de = tl.load(CU_PTR + seg + 1, mask=mask, other=0)

        tl.store(DOC_START_PTR + offs, ds, mask=mask)
        tl.store(DOC_END_PTR + offs, de, mask=mask)

        doc_pos_1 = (offs - ds + 1).to(tl.float32)
        ratio = tl.maximum(doc_pos_1 / N_FLOOR_F, 1.0)
        lscale = 1.0 + ALPHA_F * tl.math.log(ratio)
        tl.store(LOG_SCALE_PTR + offs, lscale, mask=mask)

        m1 = offs < (N - 1)
        s1 = tl.where(offs + 1 < de, 1.0, 0.0)
        tl.store(SAME1_PTR + offs, s1, mask=m1)

        m2 = offs < (N - 2)
        s2 = tl.where(offs + 2 < de, 1.0, 0.0)
        tl.store(SAME2_PTR + offs, s2, mask=m2)

        m3 = offs < (N - 3)
        s3 = tl.where(offs + 3 < de, 1.0, 0.0)
        tl.store(SAME3_PTR + offs, s3, mask=m3)

    @triton.jit
    def _prep_micro_targets_kernel(
        IDS_PTR,
        CATS_PTR,
        W_LUT_PTR,
        PHI_LUT_PTR,
        CONJ_LUT_PTR,
        MTP_LUT_PTR,
        TGT_OUT_PTR,
        W_OUT_PTR,
        AMASK_OUT_PTR,
        CONJ_OUT_PTR,
        W2_OUT_PTR,
        W3_OUT_PTR,
        N,
        T,
        EOS_ID,
        DO_CONJ: tl.constexpr,
        DO_MTP2: tl.constexpr,
        DO_MTP3: tl.constexpr,
        PAD_CAT: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        p = pid * BLOCK + tl.arange(0, BLOCK)
        m0 = p < N

        # Row-local column `p % T` and rolled column `(col + 1) % T`
        row0 = p // T
        col0 = p - row0 * T
        last0 = col0 == (T - 1)
        p0_next = tl.where(last0, p - col0, p + 1)

        id0 = tl.load(IDS_PTR + p, mask=m0, other=EOS_ID)
        tgt0 = tl.load(IDS_PTR + p0_next, mask=m0, other=EOS_ID)
        cat0 = tl.load(CATS_PTR + p0_next, mask=m0, other=0).to(tl.int64)

        if PAD_CAT >= 0:
            valid0 = m0 & (~last0) & (id0 != EOS_ID) & (tgt0 != EOS_ID) & (cat0 != PAD_CAT)
        else:
            valid0 = m0 & (~last0) & (id0 != EOS_ID) & (tgt0 != EOS_ID)
        tl.store(TGT_OUT_PTR + p, tgt0, mask=m0)

        w0_raw = tl.load(W_LUT_PTR + cat0, mask=m0, other=0.0)
        w0 = tl.where(valid0, w0_raw, 0.0)
        tl.store(W_OUT_PTR + p, w0, mask=m0)

        is_args0 = (cat0 == 6) | (cat0 == 7)
        a0 = tl.where(valid0 & is_args0, 1.0, 0.0)
        tl.store(AMASK_OUT_PTR + p, a0, mask=m0)

        if DO_CONJ:
            phi0 = tl.load(PHI_LUT_PTR + tgt0, mask=m0, other=-1)
            c_ok0 = tl.load(CONJ_LUT_PTR + cat0, mask=m0, other=False).to(tl.int1)
            conj0 = tl.where(valid0 & c_ok0, phi0, -1)
            tl.store(CONJ_OUT_PTR + p, conj0, mask=m0)

        if DO_MTP2 or DO_MTP3:
            p1 = p + 1
            m1 = p < (N - 1)
            row1 = p1 // T
            col1 = p1 - row1 * T
            last1 = col1 == (T - 1)
            p1_next = tl.where(last1, p1 - col1, p1 + 1)
            id1 = tl.load(IDS_PTR + p1, mask=m1, other=EOS_ID)
            tgt1 = tl.load(IDS_PTR + p1_next, mask=m1, other=EOS_ID)
            cat1 = tl.load(CATS_PTR + p1_next, mask=m1, other=0).to(tl.int64)
            if PAD_CAT >= 0:
                valid1 = m1 & (~last1) & (id1 != EOS_ID) & (tgt1 != EOS_ID) & (cat1 != PAD_CAT)
            else:
                valid1 = m1 & (~last1) & (id1 != EOS_ID) & (tgt1 != EOS_ID)
            valid01 = valid0 & valid1

            if DO_MTP2:
                mtp1_raw = tl.load(MTP_LUT_PTR + cat1, mask=m1, other=0.0)
                w2 = tl.where(valid01, mtp1_raw, 0.0)
                tl.store(W2_OUT_PTR + p, w2, mask=m1)

            if DO_MTP3:
                p2 = p + 2
                m2 = p < (N - 2)
                row2 = p2 // T
                col2 = p2 - row2 * T
                last2 = col2 == (T - 1)
                p2_next = tl.where(last2, p2 - col2, p2 + 1)
                id2 = tl.load(IDS_PTR + p2, mask=m2, other=EOS_ID)
                tgt2 = tl.load(IDS_PTR + p2_next, mask=m2, other=EOS_ID)
                cat2 = tl.load(CATS_PTR + p2_next, mask=m2, other=0).to(tl.int64)
                if PAD_CAT >= 0:
                    valid2 = m2 & (~last2) & (id2 != EOS_ID) & (tgt2 != EOS_ID) & (cat2 != PAD_CAT)
                else:
                    valid2 = m2 & (~last2) & (id2 != EOS_ID) & (tgt2 != EOS_ID)
                valid012 = valid01 & valid2
                mtp2_raw = tl.load(MTP_LUT_PTR + cat2, mask=m2, other=0.0)
                w3 = tl.where(valid012, mtp2_raw, 0.0)
                tl.store(W3_OUT_PTR + p, w3, mask=m2)


_ORIG_BUILD_DOC_META = None


def build_doc_meta_triton(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
    """Single-kernel SM90 Triton implementation of `build_doc_meta` (`torch.inference_mode()` safe)."""
    N = int(n_tokens)
    device = cu_seqlens.device
    cu_c = cu_seqlens if (cu_seqlens.dtype == torch.int32 and cu_seqlens.is_contiguous()) else cu_seqlens.to(torch.int32).contiguous()
    k_segs = max(1, int(cu_c.numel()) - 1)

    doc_start = torch.empty((N,), device=device, dtype=torch.int32)
    doc_end = torch.empty((N,), device=device, dtype=torch.int32)
    log_scale = torch.empty((N,), device=device, dtype=torch.float32)
    same1 = torch.empty((max(0, N - 1), 1), device=device, dtype=torch.float32)
    same2 = torch.empty((max(0, N - 2), 1), device=device, dtype=torch.float32)
    same3 = torch.empty((max(0, N - 3), 1), device=device, dtype=torch.float32)

    BLOCK = 256
    grid = ((N + BLOCK - 1) // BLOCK,)
    _build_doc_meta_kernel[grid](
        cu_c,
        doc_start,
        doc_end,
        log_scale,
        same1,
        same2,
        same3,
        N,
        k_segs,
        float(n_floor),
        float(alpha),
        BLOCK=BLOCK,
        num_warps=4,
    )
    return doc_start, doc_end, log_scale, same1, same2, same3


def build_doc_meta_fast(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
    """Single-kernel SM90 Triton replacement for `M.build_doc_meta` (`torch.inference_mode()` safe)."""
    N = int(n_tokens)
    if N <= 0 or not _use_triton(cu_seqlens) or int(cu_seqlens.numel()) - 1 >= (1 << 20):
        return _ORIG_BUILD_DOC_META(cu_seqlens, n_tokens, n_floor, alpha)
    return build_doc_meta_triton(cu_seqlens, n_tokens, n_floor, alpha)


def patch(M):
    """Patch `M.build_doc_meta` with the single-kernel SM90 Triton implementation."""
    global _ORIG_BUILD_DOC_META
    if _ORIG_BUILD_DOC_META is None:
        _ORIG_BUILD_DOC_META = M.build_doc_meta
    M.build_doc_meta = build_doc_meta_fast
    return M


class StepPrepWorkspace:
    """Preallocated per-microbatch buffers for zero-alloc fused target/weight/mask/conjugate/MTP candidate prep."""

    def __init__(
        self,
        n_micro: int,
        micro: int,
        seq_len: int,
        device: torch.device,
        w_dead_lut: torch.Tensor,
        w_ctx_lut: torch.Tensor,
        w_src_lut: torch.Tensor,
        w_synth_lut: torch.Tensor,
        w_copy_lut: torch.Tensor,
        mtp_cat_lut: torch.Tensor,
        conj_cat_lut: torch.Tensor,
        phi_lut_gpu: torch.Tensor,
        w_hyg_lut: torch.Tensor | None = None,
        w_flat_lut: torch.Tensor | None = None,
    ):
        self.n_micro = int(n_micro)
        self.micro = int(micro)
        self.T = int(seq_len)
        self.N = self.micro * self.T
        self.device = device
        self.pin = (device.type == "cuda")

        self.w_dead_np = w_dead_lut.detach().cpu().numpy().astype(np.float32)
        self.w_ctx_np = w_ctx_lut.detach().cpu().numpy().astype(np.float32)
        self.w_src_np = w_src_lut.detach().cpu().numpy().astype(np.float32)
        self.w_synth_np = w_synth_lut.detach().cpu().numpy().astype(np.float32)
        self.w_copy_np = w_copy_lut.detach().cpu().numpy().astype(np.float32)
        self.w_hyg_np = (
            w_hyg_lut.detach().cpu().numpy().astype(np.float32)
            if w_hyg_lut is not None
            else np.zeros_like(self.w_dead_np)
        )
        self.w_flat_np = (
            w_flat_lut.detach().cpu().numpy().astype(np.float32)
            if w_flat_lut is not None
            else None
        )

        self.lut_len = int(w_dead_lut.numel())
        self.w_lut_cpu = torch.empty((self.lut_len,), dtype=torch.float32, pin_memory=self.pin)
        self.w_lut_gpu = torch.empty((self.lut_len,), dtype=torch.float32, device=device)

        self.mtp_cat_lut = mtp_cat_lut.contiguous()
        self.conj_cat_lut = conj_cat_lut.contiguous()
        self.phi_lut_gpu = phi_lut_gpu.contiguous()

        self.tgt_bufs = [torch.empty((self.N,), dtype=torch.long, device=device) for _ in range(self.n_micro)]
        self.w_bufs = [torch.empty((self.N,), dtype=torch.float32, device=device) for _ in range(self.n_micro)]
        self.amask_bufs = [torch.empty((self.N,), dtype=torch.float32, device=device) for _ in range(self.n_micro)]
        self.conj_bufs = [torch.empty((self.N,), dtype=torch.long, device=device) for _ in range(self.n_micro)]
        self.w2_bufs = [torch.empty((max(0, self.N - 1),), dtype=torch.float32, device=device) for _ in range(self.n_micro)]
        self.w3_bufs = [torch.empty((max(0, self.N - 2),), dtype=torch.float32, device=device) for _ in range(self.n_micro)]

    def update_w_lut(
        self,
        af_dead: float,
        af_cur: float,
        af_src: float,
        w6_cur: float,
        w7_cur: float,
        hyg_unmask: float = 0.0,
        flat_ce: bool = False,
    ) -> torch.Tensor:
        if flat_ce and self.w_flat_np is not None:
            arr = self.w_flat_np
        else:
            arr = (
                np.float32(af_dead) * (self.w_dead_np + np.float32(hyg_unmask) * self.w_hyg_np)
                + np.float32(af_cur) * self.w_ctx_np
                + np.float32(af_src) * self.w_src_np
                + np.float32(w6_cur) * self.w_synth_np
                + np.float32(w7_cur) * self.w_copy_np
            )
        self.w_lut_cpu.numpy()[:] = arr
        self.w_lut_gpu.copy_(self.w_lut_cpu, non_blocking=self.pin)
        return self.w_lut_gpu

    def prep_micro(
        self,
        m_i: int,
        ids_2d: torch.Tensor,
        cats_2d: torch.Tensor,
        eos_id: int,
        do_conj: bool,
        do_mtp2: bool,
        do_mtp3: bool,
        w_lut_override: torch.Tensor | None = None,
        pad_cat: int = -1,
    ):
        ids_c = ids_2d.contiguous()
        cats_c = cats_2d.contiguous()
        w_lut_use = w_lut_override.contiguous() if w_lut_override is not None else self.w_lut_gpu
        N = self.N
        T = self.T
        tgt_1d = self.tgt_bufs[m_i]
        w_m = self.w_bufs[m_i]
        a_mask_m = self.amask_bufs[m_i]
        conj_m = self.conj_bufs[m_i] if do_conj else None
        w2_cand = self.w2_bufs[m_i] if (do_mtp2 and N >= 2) else None
        w3_cand = self.w3_bufs[m_i] if (do_mtp3 and N >= 3) else None

        if _use_triton(ids_c) and N > 0:
            BLOCK = 256
            grid = ((N + BLOCK - 1) // BLOCK,)
            _prep_micro_targets_kernel[grid](
                ids_c,
                cats_c,
                w_lut_use,
                self.phi_lut_gpu,
                self.conj_cat_lut,
                self.mtp_cat_lut,
                tgt_1d,
                w_m,
                a_mask_m,
                self.conj_bufs[m_i],
                self.w2_bufs[m_i],
                self.w3_bufs[m_i],
                N,
                T,
                int(eos_id),
                DO_CONJ=bool(do_conj),
                DO_MTP2=bool(do_mtp2 and N >= 2),
                DO_MTP3=bool(do_mtp3 and N >= 3),
                PAD_CAT=int(pad_cat),
                BLOCK=BLOCK,
                num_warps=4,
            )
            return ids_c.reshape(-1), tgt_1d, w_m, a_mask_m, conj_m, w2_cand, w3_cand

        # Exact PyTorch fallback
        tgt_2d = torch.roll(ids_c, -1, dims=1)
        cat_tgt_2d = torch.roll(cats_c, -1, dims=1)
        boundary = (ids_c == eos_id) | (tgt_2d == eos_id)
        if pad_cat >= 0:
            boundary = boundary | (cat_tgt_2d == int(pad_cat))
        boundary[:, -1] = True
        valid = (~boundary).reshape(-1)
        vf = valid.to(torch.float32)

        ids_1d = ids_c.reshape(-1)
        tgt_1d.copy_(tgt_2d.reshape(-1))
        cat_idx = cat_tgt_2d.reshape(-1).long()
        w_m.copy_(w_lut_use.index_select(0, cat_idx) * vf)
        a_mask_m.copy_(((cat_idx == 6) | (cat_idx == 7)).to(torch.float32) * vf)
        if do_conj:
            raw_phi = self.phi_lut_gpu.index_select(0, tgt_1d)
            use_conj = self.conj_cat_lut.index_select(0, cat_idx) & valid
            conj_m.copy_(torch.where(use_conj, raw_phi, -1))
        if do_mtp2 and N >= 2:
            valid2 = valid[:-1] & valid[1:]
            w2_cand.copy_(self.mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32))
        if do_mtp3 and N >= 3:
            valid3 = valid[:-2] & valid[1:-1] & valid[2:]
            w3_cand.copy_(self.mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32))
        return ids_1d, tgt_1d, w_m, a_mask_m, conj_m, w2_cand, w3_cand


def _mtp_head2_fn(
    h_sel: torch.Tensor,
    e1: torch.Tensor,
    ln_h: torch.Tensor,
    w_gate: torch.Tensor,
    w_cand: torch.Tensor,
    w_proj: torch.Tensor,
    out_ln: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    dt = h_sel.dtype
    D = h_sel.shape[-1]
    p0 = F.rms_norm(h_sel.float(), (D,), weight=ln_h.float(), eps=eps).to(dt)
    p1 = F.rms_norm(e1.float(), (D,), eps=eps).to(dt)
    cat_in = torch.cat((p0, p1), dim=-1)
    gated = F.silu(F.linear(cat_in, w_gate.to(dt))) * F.linear(cat_in, w_cand.to(dt))
    out = h_sel + F.linear(gated, w_proj.to(dt))
    return F.rms_norm(out.float(), (D,), weight=out_ln.float(), eps=eps).to(dt)


def _mtp_head3_fn(
    h_sel: torch.Tensor,
    e1: torch.Tensor,
    e2: torch.Tensor,
    ln_h: torch.Tensor,
    w_gate: torch.Tensor,
    w_cand: torch.Tensor,
    w_proj: torch.Tensor,
    out_ln: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    dt = h_sel.dtype
    D = h_sel.shape[-1]
    p0 = F.rms_norm(h_sel.float(), (D,), weight=ln_h.float(), eps=eps).to(dt)
    p1 = F.rms_norm(e1.float(), (D,), eps=eps).to(dt)
    p2 = F.rms_norm(e2.float(), (D,), eps=eps).to(dt)
    cat_in = torch.cat((p0, p1, p2), dim=-1)
    gated = F.silu(F.linear(cat_in, w_gate.to(dt))) * F.linear(cat_in, w_cand.to(dt))
    out = h_sel + F.linear(gated, w_proj.to(dt))
    return F.rms_norm(out.float(), (D,), weight=out_ln.float(), eps=eps).to(dt)


def _embed_norm_and_smear_fn(
    x_emb: torch.Tensor,
    embed_norm: torch.Tensor,
    smear_proj: torch.Tensor,
    smear_bias: torch.Tensor,
    same1: torch.Tensor,
    eps: float,
    act_dt: torch.dtype,
) -> torch.Tensor:
    D = x_emb.shape[-1]
    h = F.rms_norm(x_emb.float(), (D,), weight=embed_norm.float(), eps=eps).to(act_dt)
    g_sm = 0.20 * torch.sigmoid(
        F.linear(h, smear_proj.unsqueeze(0).to(act_dt)).float() + smear_bias.float()
    )
    if h.shape[0] > 1:
        prev_h = F.pad(h[:-1].float() * same1, (0, 0, 1, 0))
    else:
        prev_h = torch.zeros_like(h, dtype=torch.float32)
    return ((1.0 - g_sm) * h.float() + g_sm * prev_h).to(act_dt)


_MTP_HEAD2 = _mtp_head2_fn
_MTP_HEAD3 = _mtp_head3_fn
_EMBED_SMEAR = _embed_norm_and_smear_fn


def compile_step_helpers(**kw):
    global _MTP_HEAD2, _MTP_HEAD3, _EMBED_SMEAR
    _MTP_HEAD2 = torch.compile(_mtp_head2_fn, **kw)
    _MTP_HEAD3 = torch.compile(_mtp_head3_fn, **kw)
    _EMBED_SMEAR = torch.compile(_embed_norm_and_smear_fn, **kw)


def run_embed_norm_and_smear(
    x_emb: torch.Tensor,
    embed_norm: torch.Tensor,
    smear_proj: torch.Tensor,
    smear_bias: torch.Tensor,
    same1: torch.Tensor,
    eps: float,
    act_dt: torch.dtype,
) -> torch.Tensor:
    fn = _EMBED_SMEAR if (torch.is_grad_enabled() and x_emb.is_cuda) else _embed_norm_and_smear_fn
    return fn(x_emb, embed_norm, smear_proj, smear_bias, same1, eps, act_dt)


def run_mtp_head2(head2_mod, h_sel: torch.Tensor, e1: torch.Tensor) -> torch.Tensor:
    return _MTP_HEAD2(
        h_sel, e1, head2_mod.ln_h, head2_mod.w_gate.weight, head2_mod.w_cand.weight,
        head2_mod.w_proj.weight, head2_mod.out_ln, head2_mod.eps,
    )


def run_mtp_head3(head3_mod, h_sel: torch.Tensor, e1: torch.Tensor, e2: torch.Tensor) -> torch.Tensor:
    return _MTP_HEAD3(
        h_sel, e1, e2, head3_mod.ln_h, head3_mod.w_gate.weight, head3_mod.w_cand.weight,
        head3_mod.w_proj.weight, head3_mod.out_ln, head3_mod.eps,
    )
