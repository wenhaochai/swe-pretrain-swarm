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
import os
import re
import time
import warnings
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

_ALNUM_RE = re.compile(rb"[a-z0-9_]+")
_DIGIT_RE = re.compile(rb"[0-9]")
_TRIM_PUNCT = b".,/:;!?()[]{}<>='\"+-*&|^~@$#`\r\n\t\\"
_PUNCTLEX_LEAD_DELIM_GE2_RE = re.compile(rb"^([._/:\-\"'`(\[{<@$=+#~,;!|\\&*?^%]+)([a-z0-9_]{2,})$")
_PUNCTLEX_HAS_ALPHA_RE = re.compile(rb"[a-z]")
_CHUNK_M = 64
_MAX_ROWS_CACHE = 16
_ROWS_META_CACHE = {}


def _use_triton(t: torch.Tensor) -> bool:
    if not _HAS_TRITON or torch.compiler.is_compiling():
        return False
    return bool(
        t.is_cuda
        or os.environ.get("NANOTB_TRITON_CPU_TEST") == "1"
        or os.environ.get("NANOTB_LEX_TRITON_CPU_TEST") == "1"
    )


def _can_triton_2d(weight: torch.Tensor, rows: torch.Tensor) -> bool:
    if weight.ndim != 2 or rows.ndim != 2:
        return False
    v, d = weight.shape
    if v <= 0 or d < 8 or (d & 7) != 0 or weight.stride(1) != 1:
        return False
    if rows.shape[0] < v or rows.shape[1] < 3:
        return False
    if weight.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return False
    return True


def _prep_rows(rows: torch.Tensor, device: torch.device) -> torch.Tensor:
    r = rows if rows.device == device else rows.to(device=device)
    if r.dtype not in (torch.int64, torch.int32):
        r = r.to(dtype=torch.int64)
    return r


def _oct_block_d(oct_w: int) -> int:
    b = 16
    while b < oct_w and b < 128:
        b <<= 1
    return b


if _HAS_TRITON:

    @triton.jit
    def _lex_embed_fwd_kernel(
        IDS_ptr,
        W_ptr,
        R_ptr,
        OUT_ptr,
        oct_w,
        stride_wv,
        stride_rv,
        stride_rc,
        stride_on,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = d_offs < oct_w

        tid = tl.load(IDS_ptr + pid_n).to(tl.int64)
        out_row = OUT_ptr + pid_n * stride_on
        w_priv = W_ptr + tid * stride_wv

        c0 = d_offs
        c1 = oct_w + d_offs
        c2 = 2 * oct_w + d_offs
        c3 = 3 * oct_w + d_offs
        tl.store(out_row + c0, tl.load(w_priv + c0, mask=mask_d), mask=mask_d)
        tl.store(out_row + c1, tl.load(w_priv + c1, mask=mask_d), mask=mask_d)
        tl.store(out_row + c2, tl.load(w_priv + c2, mask=mask_d), mask=mask_d)
        tl.store(out_row + c3, tl.load(w_priv + c3, mask=mask_d), mask=mask_d)

        r_base = R_ptr + tid * stride_rv
        r0 = tl.load(r_base).to(tl.int64)
        w_r0 = W_ptr + r0 * stride_wv
        c4 = 4 * oct_w + d_offs
        c5 = 5 * oct_w + d_offs
        tl.store(out_row + c4, tl.load(w_r0 + c4, mask=mask_d), mask=mask_d)
        tl.store(out_row + c5, tl.load(w_r0 + c5, mask=mask_d), mask=mask_d)

        r1 = tl.load(r_base + stride_rc).to(tl.int64)
        c6 = 6 * oct_w + d_offs
        tl.store(out_row + c6, tl.load(W_ptr + r1 * stride_wv + c6, mask=mask_d), mask=mask_d)

        r2 = tl.load(r_base + 2 * stride_rc).to(tl.int64)
        c7 = 7 * oct_w + d_offs
        tl.store(out_row + c7, tl.load(W_ptr + r2 * stride_wv + c7, mask=mask_d), mask=mask_d)

    @triton.jit
    def _lex_gather_mtp_kernel(
        TGT_ptr,
        POS_ptr,
        W_ptr,
        R_ptr,
        OUT_ptr,
        oct_w,
        stride_wv,
        stride_rv,
        stride_rc,
        stride_on,
        OFFSET: tl.constexpr,
        HAS_ROWS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = d_offs < oct_w

        pos = tl.load(POS_ptr + pid_n).to(tl.int64) + OFFSET
        tid = tl.load(TGT_ptr + pos).to(tl.int64)
        out_row = OUT_ptr + pid_n * stride_on
        w_priv = W_ptr + tid * stride_wv

        c0 = d_offs
        c1 = oct_w + d_offs
        c2 = 2 * oct_w + d_offs
        c3 = 3 * oct_w + d_offs
        tl.store(out_row + c0, tl.load(w_priv + c0, mask=mask_d), mask=mask_d)
        tl.store(out_row + c1, tl.load(w_priv + c1, mask=mask_d), mask=mask_d)
        tl.store(out_row + c2, tl.load(w_priv + c2, mask=mask_d), mask=mask_d)
        tl.store(out_row + c3, tl.load(w_priv + c3, mask=mask_d), mask=mask_d)

        c4 = 4 * oct_w + d_offs
        c5 = 5 * oct_w + d_offs
        c6 = 6 * oct_w + d_offs
        c7 = 7 * oct_w + d_offs
        if HAS_ROWS:
            r_base = R_ptr + tid * stride_rv
            r0 = tl.load(r_base).to(tl.int64)
            w_r0 = W_ptr + r0 * stride_wv
            tl.store(out_row + c4, tl.load(w_r0 + c4, mask=mask_d), mask=mask_d)
            tl.store(out_row + c5, tl.load(w_r0 + c5, mask=mask_d), mask=mask_d)
            r1 = tl.load(r_base + stride_rc).to(tl.int64)
            tl.store(out_row + c6, tl.load(W_ptr + r1 * stride_wv + c6, mask=mask_d), mask=mask_d)
            r2 = tl.load(r_base + 2 * stride_rc).to(tl.int64)
            tl.store(out_row + c7, tl.load(W_ptr + r2 * stride_wv + c7, mask=mask_d), mask=mask_d)
        else:
            tl.store(out_row + c4, tl.load(w_priv + c4, mask=mask_d), mask=mask_d)
            tl.store(out_row + c5, tl.load(w_priv + c5, mask=mask_d), mask=mask_d)
            tl.store(out_row + c6, tl.load(w_priv + c6, mask=mask_d), mask=mask_d)
            tl.store(out_row + c7, tl.load(w_priv + c7, mask=mask_d), mask=mask_d)

    @triton.jit
    def _lex_compose_vocab_kernel(
        W_ptr,
        R_ptr,
        OUT_ptr,
        oct_w,
        stride_wv,
        stride_rv,
        stride_rc,
        stride_ov,
        BLOCK_D: tl.constexpr,
    ):
        pid_v = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = d_offs < oct_w

        out_row = OUT_ptr + pid_v * stride_ov
        w_priv = W_ptr + pid_v * stride_wv

        c0 = d_offs
        c1 = oct_w + d_offs
        c2 = 2 * oct_w + d_offs
        c3 = 3 * oct_w + d_offs
        tl.store(out_row + c0, tl.load(w_priv + c0, mask=mask_d), mask=mask_d)
        tl.store(out_row + c1, tl.load(w_priv + c1, mask=mask_d), mask=mask_d)
        tl.store(out_row + c2, tl.load(w_priv + c2, mask=mask_d), mask=mask_d)
        tl.store(out_row + c3, tl.load(w_priv + c3, mask=mask_d), mask=mask_d)

        r_base = R_ptr + pid_v * stride_rv
        r0 = tl.load(r_base).to(tl.int64)
        w_r0 = W_ptr + r0 * stride_wv
        c4 = 4 * oct_w + d_offs
        c5 = 5 * oct_w + d_offs
        tl.store(out_row + c4, tl.load(w_r0 + c4, mask=mask_d), mask=mask_d)
        tl.store(out_row + c5, tl.load(w_r0 + c5, mask=mask_d), mask=mask_d)

        r1 = tl.load(r_base + stride_rc).to(tl.int64)
        c6 = 6 * oct_w + d_offs
        tl.store(out_row + c6, tl.load(W_ptr + r1 * stride_wv + c6, mask=mask_d), mask=mask_d)

        r2 = tl.load(r_base + 2 * stride_rc).to(tl.int64)
        c7 = 7 * oct_w + d_offs
        tl.store(out_row + c7, tl.load(W_ptr + r2 * stride_wv + c7, mask=mask_d), mask=mask_d)

    @triton.jit
    def _lex_fold_inplace_kernel(
        W_ptr,
        R_ptr,
        oct_w,
        stride_wv,
        stride_rv,
        stride_rc,
        BLOCK_D: tl.constexpr,
    ):
        pid_v = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = d_offs < oct_w

        w_dst = W_ptr + pid_v * stride_wv
        r_base = R_ptr + pid_v * stride_rv

        r0 = tl.load(r_base).to(tl.int64)
        if r0 != pid_v:
            w_r0 = W_ptr + r0 * stride_wv
            c4 = 4 * oct_w + d_offs
            c5 = 5 * oct_w + d_offs
            tl.store(w_dst + c4, tl.load(w_r0 + c4, mask=mask_d), mask=mask_d)
            tl.store(w_dst + c5, tl.load(w_r0 + c5, mask=mask_d), mask=mask_d)

        r1 = tl.load(r_base + stride_rc).to(tl.int64)
        if r1 != pid_v:
            c6 = 6 * oct_w + d_offs
            tl.store(w_dst + c6, tl.load(W_ptr + r1 * stride_wv + c6, mask=mask_d), mask=mask_d)

        r2 = tl.load(r_base + 2 * stride_rc).to(tl.int64)
        if r2 != pid_v:
            c7 = 7 * oct_w + d_offs
            tl.store(w_dst + c7, tl.load(W_ptr + r2 * stride_wv + c7, mask=mask_d), mask=mask_d)

    @triton.jit
    def _lex_csr_scatter_grad_kernel(
        GW_ptr,
        MEMBERS_ptr,
        CHK_OWNER_ptr,
        CHK_START_ptr,
        CHK_CNT_ptr,
        CHK_FLAGS_ptr,
        oct_w,
        stride_gv,
        BLOCK_D: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_d = tl.program_id(1)

        owner = tl.load(CHK_OWNER_ptr + pid_c).to(tl.int64)
        start = tl.load(CHK_START_ptr + pid_c)
        cnt = tl.load(CHK_CNT_ptr + pid_c)
        flags = tl.load(CHK_FLAGS_ptr + pid_c)
        oct_idx = flags & 7
        is_multi = flags >> 3

        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = d_offs < oct_w
        cols = oct_idx * oct_w + d_offs

        acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        k = 0
        while k < cnt:
            m = tl.load(MEMBERS_ptr + start + k).to(tl.int64)
            ptr_m = GW_ptr + m * stride_gv + cols
            val = tl.load(ptr_m, mask=mask_d, other=0.0)
            tl.store(ptr_m, 0.0, mask=mask_d)
            acc = acc + val
            k += 1

        ptr_u = GW_ptr + owner * stride_gv + cols
        if is_multi == 0:
            u_val = tl.load(ptr_u, mask=mask_d, other=0.0)
            tl.store(ptr_u, u_val + acc, mask=mask_d)
        else:
            tl.atomic_add(ptr_u, acc, mask=mask_d, sem="relaxed")

    @triton.jit
    def _lex_scatter_ids_bwd_kernel(
        DOUT_ptr,
        IDS_ptr,
        DW_ptr,
        N,
        D,
        stride_dn,
        stride_wv,
        GROUP_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_d = tl.program_id(1)
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = d_offs < D

        n0 = pid_n * GROUP_N
        if n0 >= N:
            return
        cur_tid = tl.load(IDS_ptr + n0).to(tl.int64)
        acc = tl.load(DOUT_ptr + n0 * stride_dn + d_offs, mask=mask_d, other=0.0).to(tl.float32)
        for k in range(1, GROUP_N):
            n = n0 + k
            if n < N:
                tid = tl.load(IDS_ptr + n).to(tl.int64)
                val = tl.load(DOUT_ptr + n * stride_dn + d_offs, mask=mask_d, other=0.0).to(tl.float32)
                if tid == cur_tid:
                    acc = acc + val
                else:
                    tl.atomic_add(DW_ptr + cur_tid * stride_wv + d_offs, acc, mask=mask_d, sem="relaxed")
                    cur_tid = tid
                    acc = val
        tl.atomic_add(DW_ptr + cur_tid * stride_wv + d_offs, acc, mask=mask_d, sem="relaxed")


class _RowsMeta:
    __slots__ = (
        "in_bounds",
        "is_idempotent",
        "is_identity",
        "num_chunks",
        "members",
        "chk_owner",
        "chk_start",
        "chk_cnt",
        "chk_flags",
    )

    def __init__(
        self,
        in_bounds: bool,
        is_idempotent: bool,
        is_identity: bool,
        num_chunks: int,
        members=None,
        chk_owner=None,
        chk_start=None,
        chk_cnt=None,
        chk_flags=None,
    ):
        self.in_bounds = in_bounds
        self.is_idempotent = is_idempotent
        self.is_identity = is_identity
        self.num_chunks = num_chunks
        self.members = members
        self.chk_owner = chk_owner
        self.chk_start = chk_start
        self.chk_cnt = chk_cnt
        self.chk_flags = chk_flags


def _get_rows_meta(r: torch.Tensor, v: int) -> _RowsMeta:
    ver = -1 if r.is_inference() else int(r._version)
    key = (
        int(r.data_ptr()),
        ver,
        int(v),
        int(r.shape[0]),
        int(r.shape[1]),
        int(r.stride(0)),
        int(r.stride(1)),
        str(r.device),
    )
    cached = _ROWS_META_CACHE.get(key)
    if cached is not None:
        return cached

    with torch.inference_mode(False), torch.no_grad():
        arr = r[:v, :3].to(device="cpu", dtype=torch.int64).numpy()
        if v == 0:
            meta = _RowsMeta(True, True, True, 0)
        elif int(arr.min()) < 0 or int(arr.max()) >= v:
            meta = _RowsMeta(False, False, False, 0)
        else:
            idx = np.arange(v, dtype=np.int64)
            id0 = np.array_equal(arr[:, 0], idx)
            id1 = np.array_equal(arr[:, 1], idx)
            id2 = np.array_equal(arr[:, 2], idx)
            if id0 and id1 and id2:
                meta = _RowsMeta(True, True, True, 0)
            else:
                idem = True
                for c in range(3):
                    col_vals = arr[:, c]
                    if not np.array_equal(col_vals[col_vals], col_vals):
                        idem = False
                        break
                if not idem:
                    meta = _RowsMeta(True, False, False, 0)
                else:
                    mem_parts = []
                    owners_l = []
                    starts_l = []
                    cnts_l = []
                    flags_l = []
                    mem_offset = 0
                    octs_per_col = ((4, 5), (6,), (7,))
                    for c in range(3):
                        col_vals = arr[:, c]
                        non_mask = col_vals != idx
                        if not np.any(non_mask):
                            continue
                        non_idx = idx[non_mask].astype(np.int32)
                        non_own = col_vals[non_mask].astype(np.int32)
                        order = np.argsort(non_own, kind="stable")
                        s_own = non_own[order]
                        s_mem = non_idx[order]
                        mem_parts.append(s_mem)

                        uniq_u, grp_start, grp_cnt = np.unique(
                            s_own, return_index=True, return_counts=True
                        )
                        oct_tuple = octs_per_col[c]
                        for u, gs, gc in zip(uniq_u.tolist(), grp_start.tolist(), grp_cnt.tolist()):
                            is_multi = 1 if gc > _CHUNK_M else 0
                            abs_gs = mem_offset + gs
                            for off in range(0, gc, _CHUNK_M):
                                clen = min(_CHUNK_M, gc - off)
                                for oct_idx in oct_tuple:
                                    owners_l.append(u)
                                    starts_l.append(abs_gs + off)
                                    cnts_l.append(clen)
                                    flags_l.append((is_multi << 3) | oct_idx)
                        mem_offset += int(s_mem.shape[0])

                    n_chk = len(owners_l)
                    if n_chk == 0:
                        meta = _RowsMeta(True, True, True, 0)
                    else:
                        dev = r.device
                        members_np = np.concatenate(mem_parts) if len(mem_parts) > 1 else mem_parts[0]
                        meta = _RowsMeta(
                            True,
                            True,
                            False,
                            n_chk,
                            members=torch.from_numpy(members_np).to(device=dev, dtype=torch.int32),
                            chk_owner=torch.tensor(owners_l, device=dev, dtype=torch.int32),
                            chk_start=torch.tensor(starts_l, device=dev, dtype=torch.int32),
                            chk_cnt=torch.tensor(cnts_l, device=dev, dtype=torch.int32),
                            chk_flags=torch.tensor(flags_l, device=dev, dtype=torch.int32),
                        )

    if len(_ROWS_META_CACHE) >= _MAX_ROWS_CACHE:
        _ROWS_META_CACHE.pop(next(iter(_ROWS_META_CACHE)))
    _ROWS_META_CACHE[key] = meta
    return meta


def surface_rows(
    pieces,
    canonical,
    specials=(),
    idcore: bool = False,
    punctlex: bool = False,
) -> torch.Tensor:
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
        elif punctlex:
            m = _PUNCTLEX_LEAD_DELIM_GE2_RE.match(norm) if norm else None
            if m is not None and _PUNCTLEX_HAS_ALPHA_RE.search(m.group(2)):
                stem = m.group(2)
                numerical = _DIGIT_RE.sub(b"#", stem)
                keys = ((0, stem), (1, numerical[:3]), (2, numerical[-3:]))
            elif idcore:
                core = norm.strip(_TRIM_PUNCT)
                if len(core) >= 2 and _ALNUM_RE.fullmatch(core) and len(core.strip(b"_")) >= 2:
                    numerical = _DIGIT_RE.sub(b"#", core)
                    keys = ((0, core), (1, numerical[:3]), (2, numerical[-3:]))
                elif norm and (b"\n" not in c and b"\r" not in c and b"\t" not in c):
                    keys = ((0, norm), (1, c), (2, c))
                else:
                    keys = ((0, c), (1, c), (2, c))
            elif norm and (b"\n" not in c and b"\r" not in c and b"\t" not in c):
                keys = ((0, norm), (1, c), (2, c))
            else:
                keys = ((0, c), (1, c), (2, c))
        elif idcore:
            core = norm.strip(_TRIM_PUNCT)
            if len(core) >= 2 and _ALNUM_RE.fullmatch(core) and len(core.strip(b"_")) >= 2:
                numerical = _DIGIT_RE.sub(b"#", core)
                keys = ((0, core), (1, numerical[:3]), (2, numerical[-3:]))
            else:
                keys = ((0, c), (1, c), (2, c))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dictionaries)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def _eager_embed(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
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


def _eager_compose_vocab(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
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
def _eager_scatter_surface_grad_(gW: torch.Tensor, rows: torch.Tensor, tmp: torch.Tensor = None) -> torch.Tensor:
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


def _embed_triton_fwd(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    d = weight.shape[1]
    oct_w = d >> 3
    block_d = _oct_block_d(oct_w)
    flat_ids = ids.reshape(-1) if ids.is_contiguous() else ids.contiguous().view(-1)
    if flat_ids.dtype not in (torch.int64, torch.int32):
        flat_ids = flat_ids.to(dtype=torch.int64)
    r = _prep_rows(rows, weight.device)
    n = flat_ids.numel()
    out = torch.empty((n, d), dtype=weight.dtype, device=weight.device)
    grid = (n, triton.cdiv(oct_w, block_d))
    _lex_embed_fwd_kernel[grid](
        flat_ids,
        weight,
        r,
        out,
        oct_w,
        weight.stride(0),
        r.stride(0),
        r.stride(1),
        out.stride(0),
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out.view(*ids.shape, d)


def _compose_triton_fwd(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    v, d = weight.shape
    oct_w = d >> 3
    block_d = _oct_block_d(oct_w)
    r = _prep_rows(rows, weight.device)
    out = torch.empty((v, d), dtype=weight.dtype, device=weight.device)
    grid = (v, triton.cdiv(oct_w, block_d))
    _lex_compose_vocab_kernel[grid](
        weight,
        r,
        out,
        oct_w,
        weight.stride(0),
        r.stride(0),
        r.stride(1),
        out.stride(0),
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


class _LexEmbedFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        if (not torch.is_inference_mode_enabled()) and weight.requires_grad:
            ctx.save_for_backward(ids, rows)
        ctx.vocab_size = weight.shape[0]
        ctx.weight_dtype = weight.dtype
        return _embed_triton_fwd(ids, weight, rows)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        ids, rows = ctx.saved_tensors
        v = ctx.vocab_size
        d = grad_out.shape[-1]
        dout = grad_out.reshape(-1, d) if grad_out.is_contiguous() else grad_out.contiguous().view(-1, d)
        flat_ids = ids.reshape(-1) if ids.is_contiguous() else ids.contiguous().view(-1)
        if flat_ids.dtype not in (torch.int64, torch.int32):
            flat_ids = flat_ids.to(dtype=torch.int64)
        n = flat_ids.numel()
        dweight = torch.zeros((v, d), dtype=torch.float32, device=dout.device)
        if n > 0:
            block_d = 16
            while block_d < d and block_d < 256:
                block_d <<= 1
            group_n = 8
            grid = (triton.cdiv(n, group_n), triton.cdiv(d, block_d))
            _lex_scatter_ids_bwd_kernel[grid](
                dout,
                flat_ids,
                dweight,
                n,
                d,
                dout.stride(0),
                dweight.stride(0),
                GROUP_N=group_n,
                BLOCK_D=block_d,
                num_warps=4,
            )
            scatter_surface_grad_(dweight, rows)
        if ctx.weight_dtype != torch.float32:
            dweight = dweight.to(dtype=ctx.weight_dtype)
        return None, dweight, None


class _LexComposeFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        if (not torch.is_inference_mode_enabled()) and weight.requires_grad:
            ctx.save_for_backward(rows)
        ctx.weight_dtype = weight.dtype
        return _compose_triton_fwd(weight, rows)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (rows,) = ctx.saved_tensors
        g = grad_out.detach().to(dtype=torch.float32).clone(memory_format=torch.contiguous_format)
        scatter_surface_grad_(g, rows)
        if ctx.weight_dtype != torch.float32:
            g = g.to(dtype=ctx.weight_dtype)
        return g, None


def embed(ids: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Gather 4-channel surface embedding `[..., D]` from `weight` (`[V, D]`) and `rows` (`[V, 3]`)."""
    if (
        not _use_triton(weight)
        or not _can_triton_2d(weight, rows)
        or ids.numel() == 0
        or ids.dtype not in (torch.int64, torch.int32)
    ):
        return _eager_embed(ids, weight, rows)
    r = _prep_rows(rows, weight.device)
    meta = _get_rows_meta(r, weight.shape[0])
    if not meta.in_bounds:
        return _eager_embed(ids, weight, rows)
    if not (torch.is_grad_enabled() and weight.requires_grad):
        return _embed_triton_fwd(ids, weight, r)
    return _LexEmbedFn.apply(ids, weight, r)


@torch.no_grad()
def gather_mtp(
    targets: torch.Tensor,
    positions: torch.Tensor,
    offset: int,
    weight: torch.Tensor,
    rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Detached selected-row MTP embedding gather `[K, D]` without full-vocab `compose_vocab`."""
    k = int(positions.numel())
    d = int(weight.shape[1])
    if k == 0:
        return weight.new_empty((0, d))
    has_rows = rows is not None and rows.numel() > 0
    off = int(offset)
    if (
        not _use_triton(weight)
        or weight.ndim != 2
        or not weight.is_contiguous()
        or (d & 7) != 0
        or d <= 0
        or targets.ndim != 1
        or positions.ndim != 1
        or targets.dtype not in (torch.int64, torch.int32)
        or positions.dtype not in (torch.int64, torch.int32)
    ):
        pos_off = positions + off if off != 0 else positions
        sel_ids = targets.index_select(0, pos_off)
        if has_rows:
            return _eager_embed(sel_ids, weight, rows)
        return weight.index_select(0, sel_ids)
    tgt_c = targets if targets.is_contiguous() else targets.contiguous()
    pos_c = positions if positions.is_contiguous() else positions.contiguous()
    if has_rows:
        if not _can_triton_2d(weight, rows):
            pos_off = pos_c + off if off != 0 else pos_c
            return _eager_embed(tgt_c.index_select(0, pos_off), weight, rows)
        r = _prep_rows(rows, weight.device)
        meta = _get_rows_meta(r, weight.shape[0])
        if not meta.in_bounds:
            pos_off = pos_c + off if off != 0 else pos_c
            return _eager_embed(tgt_c.index_select(0, pos_off), weight, rows)
        srv, src = r.stride(0), r.stride(1)
    else:
        r = tgt_c
        srv, src = 0, 0
    oct_w = d >> 3
    block_d = _oct_block_d(oct_w)
    out = torch.empty((k, d), dtype=weight.dtype, device=weight.device)
    grid = (k, triton.cdiv(oct_w, block_d))
    _lex_gather_mtp_kernel[grid](
        tgt_c,
        pos_c,
        weight,
        r,
        out,
        oct_w,
        weight.stride(0),
        srv,
        src,
        out.stride(0),
        OFFSET=off,
        HAS_ROWS=has_rows,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


def compose_vocab(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Compose `[V, D]` vocabulary matrix `P(weight)` once per step (`32,768` rows)."""
    if not _use_triton(weight) or not _can_triton_2d(weight, rows):
        return _eager_compose_vocab(weight, rows)
    r = _prep_rows(rows, weight.device)
    meta = _get_rows_meta(r, weight.shape[0])
    if not meta.in_bounds:
        return _eager_compose_vocab(weight, rows)
    if not (torch.is_grad_enabled() and weight.requires_grad):
        return _compose_triton_fwd(weight, r)
    return _LexComposeFn.apply(weight, r)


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
    if not _use_triton(gW) or gW.dtype != torch.float32 or not _can_triton_2d(gW, rows):
        return _eager_scatter_surface_grad_(gW, rows, tmp)
    r = _prep_rows(rows, gW.device)
    meta = _get_rows_meta(r, gW.shape[0])
    if not meta.in_bounds or not meta.is_idempotent:
        return _eager_scatter_surface_grad_(gW, rows, tmp)
    if meta.num_chunks == 0:
        return gW
    oct_w = gW.shape[1] >> 3
    block_d = _oct_block_d(oct_w)
    grid = (meta.num_chunks, triton.cdiv(oct_w, block_d))
    _lex_csr_scatter_grad_kernel[grid](
        gW,
        meta.members,
        meta.chk_owner,
        meta.chk_start,
        meta.chk_cnt,
        meta.chk_flags,
        oct_w,
        gW.stride(0),
        BLOCK_D=block_d,
        num_warps=4,
    )
    return gW


@torch.no_grad()
def fold_surface_rows_(weight: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Fold 4-channel surface slices in-place into `weight` (`[V, D]`) so standard lookup/matmul is bit-exact."""
    if not _use_triton(weight) or not _can_triton_2d(weight, rows):
        folded = _eager_compose_vocab(weight, rows)
        weight.copy_(folded)
        return weight
    r = _prep_rows(rows, weight.device)
    meta = _get_rows_meta(r, weight.shape[0])
    if not meta.in_bounds:
        folded = _eager_compose_vocab(weight, rows)
        weight.copy_(folded)
        return weight
    if meta.is_identity:
        return weight
    if not meta.is_idempotent:
        folded = _compose_triton_fwd(weight, r)
        weight.copy_(folded)
        return weight
    v, d = weight.shape
    oct_w = d >> 3
    block_d = _oct_block_d(oct_w)
    grid = (v, triton.cdiv(oct_w, block_d))
    _lex_fold_inplace_kernel[grid](
        weight,
        r,
        oct_w,
        weight.stride(0),
        r.stride(0),
        r.stride(1),
        BLOCK_D=block_d,
        num_warps=4,
    )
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
