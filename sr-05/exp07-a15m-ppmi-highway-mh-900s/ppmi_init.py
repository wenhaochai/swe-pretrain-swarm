"""Train-time Shrinkage-Regularized Directed +1 PPMI Lexical Subspace Initializer (`sr-05 #55b991f`).

Replaces a `r = D // 4` slice `[col_start : col_start + r]` of `embed.weight` and `lm_head.weight`
(avoiding `ve_gate` `[:32]` and staying inside `[0 : D//2]` for zero collision with `SurfaceEmbedding`)
with asymmetric left/right singular factors `(U_in, V_out)` of the training-corpus Directed `+1`
Positive-PMI transition matrix (Levy & Goldberg, NeurIPS 2014; Halko et al., SIAM Review 2011;
crediting Group A prior art `sr-51 #dd28bc5 / #a2f760e`).

Strictly train-only, zero inference overhead, zero extra parameters, zero `/data/dev` access.
"""

from __future__ import annotations

import time
import warnings
import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore", message=".*Sparse CSR tensor support.*")


def sample_directed_pairs(
    flat_toks: np.ndarray,
    offs: np.ndarray,
    excluded_docs=(),
    pair_limit: int = 1 << 22,
    doc_chunk_cap: int = 8192,
    special_ids=(),
    seed: int = 1337,
):
    """Samples up to `pair_limit` strictly intra-document adjacent `(x_t, x_{t+1})` pairs from training docs."""
    n_docs = int(len(offs))
    if n_docs == 0 or pair_limit <= 0:
        z = np.zeros(0, dtype=np.int64)
        return z, z

    excl = set(int(d) for d in excluded_docs) if excluded_docs else set()
    spec = np.asarray(sorted({int(s) for s in special_ids if s is not None and int(s) >= 0}), dtype=np.int64)
    rng = np.random.default_rng((int(seed), 20261201))
    order = rng.permutation(n_docs)

    left_parts = []
    right_parts = []
    collected = 0
    limit = int(pair_limit)
    cap = max(16, int(doc_chunk_cap))

    for d_raw in order:
        d = int(d_raw)
        if d in excl:
            continue
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        length = hi - lo
        if length < 2:
            continue
        if length > cap:
            off0 = int(rng.integers(0, length - cap + 1))
            lo = lo + off0
            hi = lo + cap
        seg = np.asarray(flat_toks[lo:hi], dtype=np.int64)
        a = seg[:-1]
        b = seg[1:]
        if spec.size > 0:
            valid = (~np.isin(a, spec)) & (~np.isin(b, spec))
            if not np.any(valid):
                continue
            a = a[valid]
            b = b[valid]
        m = int(a.size)
        if m == 0:
            continue
        rem = limit - collected
        if m > rem:
            a = a[:rem]
            b = b[:rem]
            m = rem
        left_parts.append(a)
        right_parts.append(b)
        collected += m
        if collected >= limit:
            break

    if not left_parts:
        z = np.zeros(0, dtype=np.int64)
        return z, z
    return np.concatenate(left_parts), np.concatenate(right_parts)


@torch.no_grad()
def compute_ppmi_factors(
    left: np.ndarray,
    right: np.ndarray,
    vocab: int,
    rank: int,
    shrinkage: float = 4.0,
    oversample: int = 16,
    n_iter: int = 2,
    seed: int = 1337,
    device: torch.device | None = None,
):
    """Computes rank-`rank` `(U_in, V_out)` factors of shrinkage-regularized Directed `+1` Positive-PMI."""
    V = int(vocab)
    r_req = max(1, min(int(rank), V))
    svd_dev = torch.device("cpu") if device is None else device

    n_pairs = int(left.size)
    if n_pairs < 16:
        z = torch.zeros((V, r_req), dtype=torch.float32)
        return z, z.clone(), {"n_pairs": n_pairs, "nnz": 0, "s_top1": 0.0, "s_top8": 0.0}

    valid = (left >= 0) & (left < V) & (right >= 0) & (right < V)
    if not np.all(valid):
        left = left[valid]
        right = right[valid]
        n_pairs = int(left.size)
        if n_pairs < 16:
            z = torch.zeros((V, r_req), dtype=torch.float32)
            return z, z.clone(), {"n_pairs": n_pairs, "nnz": 0, "s_top1": 0.0, "s_top8": 0.0}

    keys = left.astype(np.int64) * V + right.astype(np.int64)
    uniq, counts = np.unique(keys, return_counts=True)
    rows = uniq // V
    cols = uniq % V

    c_left = np.bincount(left, minlength=V).astype(np.float64)
    c_right = np.bincount(right, minlength=V).astype(np.float64)
    cnt_f = counts.astype(np.float64)
    denom = np.maximum(1.0, c_left[rows] * c_right[cols])
    pmi = np.log(np.maximum(1e-30, (cnt_f * float(n_pairs)) / denom))
    shr = float(max(0.0, shrinkage))
    weights = (cnt_f / (shr + cnt_f)) * np.maximum(0.0, pmi)

    keep = weights > 1e-7
    if int(keep.sum()) < 8:
        z = torch.zeros((V, r_req), dtype=torch.float32)
        return z, z.clone(), {"n_pairs": n_pairs, "nnz": int(keep.sum()), "s_top1": 0.0, "s_top8": 0.0}

    rows_k = rows[keep]
    cols_k = cols[keep]
    vals_k = weights[keep].astype(np.float32)

    crow = np.zeros(V + 1, dtype=np.int64)
    np.add.at(crow[1:], rows_k, 1)
    np.cumsum(crow, out=crow)

    order_t = np.lexsort((rows_k, cols_k))
    cols_mt = rows_k[order_t].astype(np.int64, copy=False)
    vals_mt = vals_k[order_t]
    crow_mt = np.zeros(V + 1, dtype=np.int64)
    np.add.at(crow_mt[1:], cols_k[order_t], 1)
    np.cumsum(crow_mt, out=crow_mt)

    ell = min(V, r_req + max(4, int(oversample)))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 5151)
    omega_cpu = torch.randn((V, ell), generator=gen, dtype=torch.float32)

    def _ortho_cols(X: torch.Tensor) -> torch.Tensor:
        Xn = F.normalize(X, dim=0, eps=1e-12)
        k_c = Xn.shape[1]
        eye = torch.eye(k_c, dtype=torch.float64, device=Xn.device)
        try:
            L1 = torch.linalg.cholesky((Xn.t() @ Xn).double() + 1e-10 * eye)
            Q1 = Xn @ torch.linalg.solve_triangular(L1, eye, upper=False).t().float()
            L2 = torch.linalg.cholesky((Q1.t() @ Q1).double() + 1e-12 * eye)
            return Q1 @ torch.linalg.solve_triangular(L2, eye, upper=False).t().float()
        except RuntimeError:
            Q_fb, _ = torch.linalg.qr(X, mode="reduced")
            return Q_fb

    def _run_rsvd(dev: torch.device):
        M_csr = torch.sparse_csr_tensor(
            torch.from_numpy(crow).to(device=dev, dtype=torch.int64),
            torch.from_numpy(cols_k.astype(np.int64, copy=False)).to(device=dev, dtype=torch.int64),
            torch.from_numpy(vals_k).to(device=dev, dtype=torch.float32),
            size=(V, V),
            dtype=torch.float32,
            device=dev,
        )
        Mt_csr = torch.sparse_csr_tensor(
            torch.from_numpy(crow_mt).to(device=dev, dtype=torch.int64),
            torch.from_numpy(cols_mt).to(device=dev, dtype=torch.int64),
            torch.from_numpy(vals_mt).to(device=dev, dtype=torch.float32),
            size=(V, V),
            dtype=torch.float32,
            device=dev,
        )
        omega = omega_cpu.to(dev)
        Q = _ortho_cols(torch.matmul(M_csr, omega))
        for _ in range(max(0, int(n_iter))):
            Qz = _ortho_cols(torch.matmul(Mt_csr, Q))
            Q = _ortho_cols(torch.matmul(M_csr, Qz))
        Bt = torch.matmul(Mt_csr, Q)
        try:
            evals, evecs = torch.linalg.eigh((Bt.t() @ Bt).double())
            idx = torch.argsort(evals, descending=True)
            S = evals[idx].clamp_min(0.0).sqrt().float()
            U_b = evecs[:, idx].float()
            Vh_t = (Bt @ U_b) / S.clamp_min(1e-12).unsqueeze(0)
            return Q, U_b, S, Vh_t
        except RuntimeError:
            B = Bt.transpose(0, 1).contiguous()
            U_b, S, Vh = torch.linalg.svd(B, full_matrices=False)
            return Q, U_b, S, Vh.transpose(0, 1).contiguous()

    try:
        Q, U_b, S, V_cols = _run_rsvd(svd_dev)
    except RuntimeError:
        Q, U_b, S, V_cols = _run_rsvd(torch.device("cpu"))

    r_eff = min(r_req, int(S.numel()))
    rt = S[:r_eff].clamp_min(0.0).sqrt()
    U_in = (Q @ U_b[:, :r_eff]) * rt.unsqueeze(0)
    V_out = V_cols[:, :r_eff] * rt.unsqueeze(0)
    if r_eff < r_req:
        pad = r_req - r_eff
        U_in = F.pad(U_in, (0, pad))
        V_out = F.pad(V_out, (0, pad))

    s_cpu = S.detach().cpu()
    stats = {
        "n_pairs": int(n_pairs),
        "nnz": int(vals_k.size),
        "s_top1": round(float(s_cpu[0].item()) if s_cpu.numel() > 0 else 0.0, 4),
        "s_top8": round(float(s_cpu[min(7, s_cpu.numel() - 1)].item()) if s_cpu.numel() > 0 else 0.0, 4),
    }
    return U_in.detach(), V_out.detach(), stats


@torch.no_grad()
def install_ppmi_subspace(
    model,
    flat_toks: np.ndarray,
    offs: np.ndarray,
    excluded_docs=(),
    seed: int = 1337,
    rank_div: int = 4,
    col_offset_div: int = 4,
    pair_limit: int = 1 << 22,
    doc_chunk_cap: int = 8192,
    shrinkage: float = 4.0,
    blend: float = 1.0,
    svd_device: torch.device | None = None,
) -> dict:
    """Installs row-norm-preserving Directed `+1` PPMI factors into `[col_start : col_start + rank]`."""
    t0 = time.perf_counter()
    V, D = model.embed.weight.shape
    veg_dim = int(getattr(model.layers[0], "veg_dim", min(32, D))) if len(model.layers) > 0 else min(32, D)
    rank = max(8, min(D // max(1, int(rank_div)), max(8, D - veg_dim)))
    col_start = max(veg_dim, D // max(1, int(col_offset_div)))
    if col_start + rank > D:
        col_start = max(0, D - rank)
    col_end = col_start + rank

    special_ids = []
    for k in ("bos_id", "eos_id", "eot_id"):
        v_id = model.c.get(k, -1)
        if v_id is not None and int(v_id) >= 0:
            special_ids.append(int(v_id))

    left, right = sample_directed_pairs(
        flat_toks,
        offs,
        excluded_docs=excluded_docs,
        pair_limit=pair_limit,
        doc_chunk_cap=doc_chunk_cap,
        special_ids=special_ids,
        seed=seed,
    )
    eff_dev = model.embed.weight.device if svd_device is None else svd_device
    U_in, V_out, svd_stats = compute_ppmi_factors(
        left,
        right,
        vocab=V,
        rank=rank,
        shrinkage=shrinkage,
        seed=seed,
        device=eff_dev,
    )

    spec_mask = torch.zeros(V, dtype=torch.bool, device=model.embed.weight.device)
    for s_id in special_ids:
        if 0 <= s_id < V:
            spec_mask[s_id] = True

    b_alpha = float(max(0.0, min(1.0, blend)))
    n_in = _overwrite_slice_impl(model.embed.weight, U_in, spec_mask, col_start, col_end, b_alpha)
    n_out = _overwrite_slice_impl(model.lm_head.weight, V_out, spec_mask, col_start, col_end, b_alpha)
    model._ws_dirty = True

    elapsed = time.perf_counter() - t0
    return {
        **svd_stats,
        "rank": int(rank),
        "col_start": int(col_start),
        "col_end": int(col_end),
        "active_in": int(n_in),
        "active_out": int(n_out),
        "ppmi_s": round(elapsed, 3),
    }


@torch.no_grad()
def _overwrite_slice_impl(
    weight: torch.Tensor,
    factor: torch.Tensor,
    spec_mask: torch.Tensor,
    col_start: int,
    col_end: int,
    b_alpha: float,
) -> int:
    fac = factor.to(device=weight.device, dtype=torch.float32)
    f_norm = fac.norm(dim=-1)
    active = (~spec_mask) & (f_norm > 1e-8)
    n_act = int(active.sum().item())
    if n_act == 0 or b_alpha <= 0.0:
        return 0
    w_sl = weight.data[active, col_start:col_end].float()
    orig_norm = w_sl.norm(dim=-1, keepdim=True)
    u_dir = F.normalize(fac[active], dim=-1, eps=1e-12)
    if b_alpha >= 0.999999:
        new_sl = u_dir * orig_norm
    else:
        w_dir = F.normalize(w_sl, dim=-1, eps=1e-12)
        mix_dir = F.normalize((1.0 - b_alpha) * w_dir + b_alpha * u_dir, dim=-1, eps=1e-12)
        new_sl = mix_dir * orig_norm
    weight.data[active, col_start:col_end] = new_sl.to(weight.dtype)
    return n_act
