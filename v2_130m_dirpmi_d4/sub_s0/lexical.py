"""Compile-away 4-channel subword DualSurface vocabulary (`InSurface` + `SurfHead` + Composed MTP).

Splits `embed.weight` and `lm_head.weight` into four disjoint channel slices:
  - `[0 : D/2]`     : token-private representation (`50%`)
  - `[D/2 : 3D/4]`  : lowercase whitespace-trimmed canonical/stem owner (`25%`)
  - `[3D/4 : 7D/8]` : digit-masked 3-byte prefix owner (`12.5%`)
  - `[7D/8 : D]`    : digit-masked 3-byte suffix owner (`12.5%`)

Because `compose_vocab(W, rows)` is a linear projection `P(W)` of `W`:
  1. Zeroing dead non-owner slice entries (`i != rows[i, j]`) at initialization via
     `zero_non_owner_(W, rows)` preserves exact `embed <-> lm_head` alignment and keeps
     100% of `AdamH`'s Frobenius sphere norm `||W||_F^2` allocated to active coordinates.
  2. `scatter_surface_grad_(gW, rows, tmp)` applies the exact adjoint `P^T(gW)` in-place
     on `ws.gW_fp32` right before ZeRO-1 `reduce_scatter_tensor` (`0` extra collectives).
  3. It commutes linearly with Frobenius-Sphere SWA / Power-EMA and folds bit-exactly
     (`diff = 0.0`) into `embed.weight` and `lm_head.weight` at save time via
     `fold_surface_rows_`, adding zero inference parameters, memory, or FLOPs (`0.000 s` eval).
"""
import re
import time
import warnings
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

_ALNUM_RE = re.compile(rb"[a-z0-9_]+")
_DIGIT_RE = re.compile(rb"[0-9]")


def surface_rows(pieces, canonical, specials=()) -> torch.Tensor:
    """Build `[V, 3]` int64 lookup rows `(lemma_id, prefix3_id, suffix3_id)` from `pieces`."""
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{}, {}, {}]
    special = set(int(s) for s in specials)
    n_can = len(canonical) if canonical is not None else 0
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        c_idx = int(canonical[i]) if (canonical is not None and i < n_can) else i
        c = pieces[c_idx] if 0 <= c_idx < V else raw
        norm = c.strip(b" ").lower()
        if norm and _ALNUM_RE.fullmatch(norm):
            numerical = _DIGIT_RE.sub(b"#", norm)
            keys = ((0, norm), (1, numerical[:3]), (2, numerical[-3:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dictionaries)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def embed(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Gather 4-channel surface embedding `[..., D]` from `weight` (`[V, D]`) and `rows` (`[V, 3]`)."""
    d = weight.shape[1]
    s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
    r = rows.to(device=weight.device)
    flat_ids = ids.reshape(-1)
    priv = weight[:, :s1].index_select(0, flat_ids).view(*ids.shape, s1)
    idx = r.index_select(0, flat_ids)
    lem = weight[:, s1:s2].index_select(0, idx[:, 0]).view(*ids.shape, s2 - s1)
    pre = weight[:, s2:s3].index_select(0, idx[:, 1]).view(*ids.shape, s3 - s2)
    suf = weight[:, s3:].index_select(0, idx[:, 2]).view(*ids.shape, d - s3)
    return torch.cat((priv, lem, pre, suf), dim=-1)


def compose_vocab(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Compose `[V, D]` vocabulary matrix `P(weight)` once per step (`32,768` rows)."""
    d = weight.shape[1]
    s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
    r = rows.to(device=weight.device)
    return torch.cat(
        (
            weight[:, :s1],
            weight[:, s1:s2].index_select(0, r[:, 0]),
            weight[:, s2:s3].index_select(0, r[:, 1]),
            weight[:, s3:].index_select(0, r[:, 2]),
        ),
        dim=-1,
    )


@torch.no_grad()
def zero_non_owner_(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Zero dead non-owner slice entries (`i != rows[i, j]`) in-place on `weight` (`[V, D]`)."""
    d = weight.shape[1]
    s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
    r = rows.to(device=weight.device)
    idx = torch.arange(weight.shape[0], device=weight.device)
    weight[idx != r[:, 0], s1:s2] = 0.0
    weight[idx != r[:, 1], s2:s3] = 0.0
    weight[idx != r[:, 2], s3:] = 0.0
    return weight


@torch.no_grad()
def scatter_surface_grad_(gW: torch.Tensor, rows: torch.Tensor, tmp: torch.Tensor = None) -> torch.Tensor:
    """In-place adjoint `P^T(gW)` on `[V, D]` FP32 gradient buffer before `reduce_scatter_tensor`."""
    d = gW.shape[1]
    s1, s2, s3 = d // 2, (3 * d) // 4, (7 * d) // 8
    r = rows.to(device=gW.device)
    if tmp is None or tmp.shape[0] < gW.shape[0] or tmp.shape[1] < (s2 - s1):
        tmp = torch.empty((gW.shape[0], s2 - s1), dtype=gW.dtype, device=gW.device)
    for col, lo, hi in ((0, s1, s2), (1, s2, s3), (2, s3, d)):
        w = hi - lo
        buf = tmp[:, :w]
        buf.zero_()
        buf.index_add_(0, r[:, col], gW[:, lo:hi])
        gW[:, lo:hi].copy_(buf)
    return gW


@torch.no_grad()
def fold_surface_rows_(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Fold 4-channel surface slices in-place into `weight` (`[V, D]`) so standard lookup/matmul is bit-exact."""
    folded = compose_vocab(weight, rows)
    weight.copy_(folded)
    return weight


def _svd_from_matvec(matvec_a, matvec_at, V: int, r_svd: int, seed: int, power_iters: int, oversample: int):
    """Randomized range finder + exact small SVD using `float32` matvecs and `float64` QR/SVD on CPU."""
    l_sub = min(V, r_svd + int(oversample))
    gen = torch.Generator(device="cpu").manual_seed(8301 + int(seed))
    omega_cpu = torch.randn((V, l_sub), generator=gen, dtype=torch.float32)
    q_cpu = torch.linalg.qr(matvec_a(omega_cpu).to(dtype=torch.float64), mode="reduced").Q
    for _ in range(int(power_iters)):
        qz_cpu = torch.linalg.qr(matvec_at(q_cpu.to(dtype=torch.float32)).to(dtype=torch.float64), mode="reduced").Q
        q_cpu = torch.linalg.qr(matvec_a(qz_cpu.to(dtype=torch.float32)).to(dtype=torch.float64), mode="reduced").Q
    b_cpu = matvec_at(q_cpu.to(dtype=torch.float32)).to(dtype=torch.float64)
    v_cpu, s_cpu, ut_cpu = torch.linalg.svd(b_cpu, full_matrices=False)
    r_eff = min(r_svd, int(s_cpu.shape[0]))
    root = s_cpu[:r_eff].clamp_min(0.0).sqrt()
    di_cpu = ((q_cpu @ ut_cpu[:r_eff, :].T) * root).to(dtype=torch.float32).contiguous()
    do_cpu = (v_cpu[:, :r_eff] * root).to(dtype=torch.float32).contiguous()
    return di_cpu, do_cpu, r_eff


@torch.no_grad()
def _fit_dirpmi_dense_device(
    tok_arrays,
    V: int,
    eos_id: int,
    r_svd: int,
    seed: int,
    dev: torch.device,
    rank: int = 0,
    world: int = 1,
    use_ddp: bool = False,
    prior_k: float = 4.0,
    power_iters: int = 2,
    oversample: int = 16,
    chunk_pairs: int = 8_388_608,
):
    """Exact int64 pair counting across DDP ranks + tiled Empirical-Bayes PPMI + IEEE-FP32 SVD."""
    chunks = []
    for sk, arr in enumerate(tok_arrays):
        L = int(len(arr))
        if L < 2:
            continue
        n_adj = L - 1
        for p0 in range(0, n_adj, chunk_pairs):
            chunks.append((sk, p0, min(n_adj, p0 + chunk_pairs)))

    counts = torch.zeros((V * V,), dtype=torch.int64, device=dev)
    eos_i = int(eos_id)
    one_buf = None
    for sk, p0, p1 in chunks[rank::world]:
        seg = np.asarray(tok_arrays[sk][p0 : p1 + 1], dtype=np.int64)
        seg_t = torch.from_numpy(seg).to(device=dev, dtype=torch.int64)
        x = seg_t[:-1]
        y = seg_t[1:]
        ok = (x != eos_i) & (y != eos_i) & (x >= 0) & (x < V) & (y >= 0) & (y < V)
        idx = x[ok] * V + y[ok]
        m = int(idx.numel())
        if m > 0:
            if one_buf is None or one_buf.numel() < m:
                one_buf = torch.ones((m,), dtype=torch.int64, device=dev)
            counts.scatter_add_(0, idx, one_buf[:m])
        del seg_t, x, y, ok, idx
    del one_buf

    if use_ddp and world > 1:
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)

    if rank != 0:
        del counts
        return None

    counts_2d = counts.view(V, V)
    left = counts_2d.sum(dim=1, dtype=torch.float64)
    right = counts_2d.sum(dim=0, dtype=torch.float64)
    n_pairs = float(left.sum().item())
    if n_pairs <= 0.0:
        del counts_2d, counts, left, right
        return (0, 0.0, 0, 0, None, None, None, None)

    W = torch.empty((V, V), dtype=torch.float32, device=dev)
    act_l = torch.zeros((V,), dtype=torch.uint8, device=dev)
    act_r_bool = torch.zeros((V,), dtype=torch.bool, device=dev)
    nnz_ppmi = 0
    tile = 2048
    pk = float(prior_k)
    for r0 in range(0, V, tile):
        r1 = min(V, r0 + tile)
        g = counts_2d[r0:r1].to(dtype=torch.float64)
        shrink = g / (pk + g)
        g.mul_(n_pairs).div_((left[r0:r1, None] * right[None, :]).clamp_min(1.0)).clamp_min_(1.0).log_().mul_(shrink)
        w_tile = g.to(dtype=torch.float32)
        W[r0:r1].copy_(w_tile)
        pos = w_tile > 0.0
        act_l[r0:r1] = pos.any(dim=1).to(dtype=torch.uint8)
        act_r_bool |= pos.any(dim=0)
        nnz_ppmi += int(pos.sum().item())
        del g, shrink, w_tile, pos
    act_r = act_r_bool.to(dtype=torch.uint8)
    del counts_2d, counts, left, right, act_r_bool

    if nnz_ppmi <= 0:
        del W, act_l, act_r
        return (0, n_pairs, 0, 0, None, None, None, None)

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        di_cpu, do_cpu, r_eff = _svd_from_matvec(
            lambda x_cpu: (W @ x_cpu.to(device=dev)).cpu(),
            lambda x_cpu: (W.t() @ x_cpu.to(device=dev)).cpu(),
            V=V,
            r_svd=r_svd,
            seed=seed,
            power_iters=power_iters,
            oversample=oversample,
        )
    finally:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    del W
    return (1, n_pairs, nnz_ppmi, r_eff, di_cpu.to(device=dev), do_cpu.to(device=dev), act_l, act_r)


@torch.no_grad()
def _fit_dirpmi_sparse_cpu(
    tok_arrays,
    V: int,
    eos_id: int,
    r_svd: int,
    seed: int,
    prior_k: float = 4.0,
    power_iters: int = 2,
    oversample: int = 16,
    chunk_pairs: int = 8_388_608,
):
    """Low-memory exact sparse CSR Directed +1 PPMI SVD on CPU (for CPU preflight & parity tests)."""
    eos_i = int(eos_id)
    uniq_parts = []
    cnt_parts = []
    n_pairs = 0
    for arr in tok_arrays:
        L = int(len(arr))
        if L < 2:
            continue
        n_adj = L - 1
        for p0 in range(0, n_adj, chunk_pairs):
            p1 = min(n_adj, p0 + chunk_pairs)
            seg = np.asarray(arr[p0 : p1 + 1], dtype=np.int64)
            x = seg[:-1]
            y = seg[1:]
            ok = (x != eos_i) & (y != eos_i) & (x >= 0) & (x < V) & (y >= 0) & (y < V)
            pairs = x[ok] * V + y[ok]
            if len(pairs) > 0:
                n_pairs += int(len(pairs))
                u, c = np.unique(pairs, return_counts=True)
                uniq_parts.append(u)
                cnt_parts.append(c)
    if n_pairs <= 0:
        return (0, 0.0, 0, 0, None, None, None, None)

    if len(uniq_parts) == 1:
        uniq, g_i64 = uniq_parts[0], cnt_parts[0]
    else:
        all_u = np.concatenate(uniq_parts)
        all_c = np.concatenate(cnt_parts)
        order = np.argsort(all_u, kind="mergesort")
        all_u = all_u[order]
        all_c = all_c[order]
        change = np.empty(len(all_u), dtype=bool)
        change[0] = True
        change[1:] = all_u[1:] != all_u[:-1]
        starts = np.flatnonzero(change)
        uniq = all_u[starts]
        g_i64 = np.add.reduceat(all_c, starts)

    x, y = np.divmod(uniq, V)
    g = g_i64.astype(np.float64)
    left = np.bincount(x, weights=g, minlength=V)
    right = np.bincount(y, weights=g, minlength=V)
    denom = np.maximum(1.0, left[x] * right[y])
    weight = ((g / (float(prior_k) + g)) * np.log(np.maximum(1.0, (g * float(n_pairs)) / denom))).astype(np.float32)
    keep = weight > 0.0
    nnz_ppmi = int(keep.sum())
    if nnz_ppmi <= 0:
        return (0, float(n_pairs), 0, 0, None, None, None, None)

    xk, yk, wk = x[keep], y[keep], weight[keep]

    def _csr(ra, rb, rw):
        ptr = np.r_[0, np.bincount(ra, minlength=V).cumsum()]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return torch.sparse_csr_tensor(
                torch.as_tensor(ptr, dtype=torch.int64),
                torch.as_tensor(rb, dtype=torch.int64),
                torch.as_tensor(rw, dtype=torch.float32),
                size=(V, V),
            )

    A = _csr(xk, yk, wk)
    ix = np.lexsort((xk, yk))
    AT = _csr(yk[ix], xk[ix], wk[ix])
    di_cpu, do_cpu, r_eff = _svd_from_matvec(
        lambda x_cpu: A @ x_cpu,
        lambda x_cpu: AT @ x_cpu,
        V=V,
        r_svd=r_svd,
        seed=seed,
        power_iters=power_iters,
        oversample=oversample,
    )
    act_l = torch.as_tensor((np.bincount(xk, minlength=V) > 0).astype(np.uint8))
    act_r = torch.as_tensor((np.bincount(yk, minlength=V) > 0).astype(np.uint8))
    return (1, float(n_pairs), nnz_ppmi, r_eff, di_cpu, do_cpu, act_l, act_r)


@torch.no_grad()
def fit_and_install_stream_dirpmi_(
    emb_w: torch.Tensor,
    head_w: torch.Tensor,
    *,
    stream,
    vocab_size: int,
    eos_id: int,
    specials=(),
    seed: int = 0,
    rank: int = 0,
    world: int = 1,
    use_ddp: bool = False,
    priv_frac: float = 0.25,
    prior_k: float = 4.0,
    power_iters: int = 2,
    oversample: int = 16,
) -> dict:
    """Install Empirical-Bayes Directed +1 PPMI SVD into `[0 : r_svd]` of `emb_w` & `head_w` row-norm-preservingly."""
    t0 = time.perf_counter()
    dev = emb_w.device
    D = int(emb_w.shape[1])
    V = int(vocab_size)
    priv_dim = D // 2
    r_svd = min(priv_dim, int(round(D * float(priv_frac))), max(0, V - 1))
    if float(priv_frac) <= 0.0 or r_svd <= 0 or V < 2:
        return {"enabled": False, "r_svd": 0, "elapsed_s": 0.0}

    if dev.type == "cuda":
        res = _fit_dirpmi_dense_device(
            stream.toks,
            V=V,
            eos_id=eos_id,
            r_svd=r_svd,
            seed=seed,
            dev=dev,
            rank=rank,
            world=world,
            use_ddp=use_ddp,
            prior_k=prior_k,
            power_iters=power_iters,
            oversample=oversample,
        )
    else:
        res = (
            _fit_dirpmi_sparse_cpu(
                stream.toks,
                V=V,
                eos_id=eos_id,
                r_svd=r_svd,
                seed=seed,
                prior_k=prior_k,
                power_iters=power_iters,
                oversample=oversample,
            )
            if rank == 0
            else None
        )

    meta = torch.zeros((4,), dtype=torch.float64, device=dev)
    if rank == 0 and res is not None:
        meta[0] = float(res[0])
        meta[1] = float(res[1])
        meta[2] = float(res[2])
        meta[3] = float(res[3])
    if use_ddp and world > 1:
        dist.broadcast(meta, src=0)

    ok_flag = int(meta[0].item())
    n_pairs = int(round(meta[1].item()))
    nnz_ppmi = int(round(meta[2].item()))
    r_eff = int(round(meta[3].item()))
    if ok_flag == 0 or r_eff <= 0:
        return {
            "enabled": False,
            "r_svd": 0,
            "pairs": n_pairs,
            "nnz_ppmi": nnz_ppmi,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }

    factors = torch.empty((2, V, r_eff), dtype=torch.float32, device=dev)
    active = torch.empty((2, V), dtype=torch.uint8, device=dev)
    if rank == 0:
        assert res is not None
        factors[0].copy_(res[4])
        factors[1].copy_(res[5])
        active[0].copy_(res[6])
        active[1].copy_(res[7])
    del res
    if use_ddp and world > 1:
        dist.broadcast(factors, src=0)
        dist.broadcast(active, src=0)

    active_counts = []
    for w, d_mat, act_u8 in ((emb_w, factors[0], active[0]), (head_w, factors[1], active[1])):
        act = act_u8.to(dtype=torch.bool)
        for sid in specials:
            sid_i = int(sid)
            if 0 <= sid_i < V:
                act[sid_i] = False
        act &= d_mat.norm(dim=1) > 1e-8
        n_act = int(act.sum().item())
        active_counts.append(n_act)
        if n_act > 0:
            wpart = w[act, :r_eff]
            target_norm = wpart.float().norm(dim=1, keepdim=True)
            w[act, :r_eff] = (F.normalize(d_mat[act], dim=1) * target_norm).to(w.dtype)
    del factors, active

    return {
        "enabled": True,
        "priv_frac": float(priv_frac),
        "r_svd": int(r_eff),
        "priv_slack": int(priv_dim - r_eff),
        "pairs": n_pairs,
        "nnz_ppmi": nnz_ppmi,
        "active_in": active_counts[0],
        "active_out": active_counts[1],
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
