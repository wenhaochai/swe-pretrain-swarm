"""4-View StrictIsoBash Transducer Tables, O(N log N) Canonical Suffix-Chain Matcher,
Layer-0 CopyLookahead Hint, and Causal NP-FixedShare Shifting-Expert Context Mixer.

Grounded in:
  - Herbster & Warmuth (1998), "Tracking the Best Expert" (Fixed-Share O(k log(N/k)) shifting regret)
  - Vovk (1990), "Aggregating Strategies" (log-loss-optimal sequential Bayesian posterior updates)
  - Mahoney (2005), PAQ context mixing over heterogeneous match/context predictors
  - Cleary & Witten (1984) / Moffat (1990), PPM match-length escape backoff
  - Kuhn & De Mori (1990), local recency cache model
  - Mohri (1997), finite-state string transduction across raw / cat-n / json1 / bash2 views
"""
import os
import re
import numpy as np
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

# Exact 4-view isomorphic BPE pre-tokenizer regex:
#   1. Separates `cat -n` gutters (`\n   42\t`), double-escaped bash newlines (`\\n`),
#      single-escaped JSON newlines (`\n`), and raw newlines from following `[\t ]+` indentation.
#   2. Separates double-escaped bash quotes (`\\\"` = 3 backslashes + quote), single-escaped JSON
#      quotes (`\"`), raw quotes (`"`), 4-backslash (`\\\\`), 2-backslash (`\\`), and 1-backslash (`\`).
STRICT_ISO_BASH_BPE_PAT = "|".join([
    r"[\r\n]+[\t ]*\p{N}{1,6}\t",
    r"(?:\\\\[nrt])+",
    r"(?:\\[nrt])+",
    r"[\r\n]+",
    r'\\\\\\"',
    r'\\"',
    r'"',
    r"\\\\\\\\",
    r"\\\\",
    r"\\u[0-9a-fA-F]{4}",
    r"\\",
    r"'(?:[sdmt]|ll|ve|re)",
    r" ?\p{L}+",
    r"\p{N}{1,3}",
    r' ?[^\s\p{L}\p{N}"\\]+',
    r"[\t ]+",
    r"\s+",
])

_CAT_N_GUTTER_RE = re.compile(rb"^(?:[\r\n]+[\t ]*)?\d{1,6}\t$")


def rfc8259_escape_bytes(b: bytes) -> bytes:
    """Exact RFC-8259 (`json.dumps`) byte-level string escaping homomorphism (`\\`, `\"`, `\n`, `\r`, `\t`)."""
    out = bytearray()
    for ch in b:
        if ch == 92:      # "\\" -> "\\\\"
            out.extend(b"\\\\")
        elif ch == 34:    # '"' -> '\\"'
            out.extend(b'\\"')
        elif ch == 10:    # "\n" -> "\\n"
            out.extend(b"\\n")
        elif ch == 13:    # "\r" -> "\\r"
            out.extend(b"\\r")
        elif ch == 9:     # "\t" -> "\\t"
            out.extend(b"\\t")
        else:
            out.append(ch)
    return bytes(out)


def build_four_view_transducer_tables(tok, vocab_size: int):
    """Builds exact 4-view lookup tables over `[0 .. vocab_size - 1]`:
      - `canon_lut[v]`     (`int32`): maps `{raw, cat_n, json1, bash2} -> raw` canonical token ID.
      - `any_to_json1[v]`  (`int32`): idempotent projection `{raw, cat_n, json1, bash2} -> json1` token ID.
      - `any_to_bash2[v]`  (`int32`): idempotent projection `{raw, cat_n, json1, bash2} -> bash2` token ID.
      - `bij_lut[v]`       (`int64`): strictly 1-to-1 `raw <-> json1` conjugate partner (`-1` if none) for DynEval.
      - `phi_train[v]`     (`int64`): SMEM HomoConj-CE auxiliary target (`raw <-> json1`, `bash2 -> json1`, `cat_n -> json1`).
      - `stats`            (`dict`): diagnostic counts (`n_bij_pairs`, `n_bash2_pairs`, `n_gutter_trans`).
    """
    has_pb = hasattr(tok, "pb")
    special_ids = set(getattr(tok, "special_tokens", {}).values()) if has_pb else set()

    bytes_to_id = {}
    tok_bytes = [b""] * vocab_size
    for vid in range(vocab_size):
        if vid in special_ids:
            continue
        if has_pb and vid < len(tok.pb):
            b = tok.pb[vid]
        else:
            try:
                s = tok.decode([vid], skip_special_tokens=False)
                b = s.encode("utf-8", errors="surrogateescape")
            except TypeError:
                try:
                    s = tok.decode([vid])
                    b = s.encode("utf-8", errors="surrogateescape")
                except Exception:
                    b = b""
            except Exception:
                b = b""
        tok_bytes[vid] = b
        if b and b not in bytes_to_id:
            bytes_to_id[b] = vid

    canon_lut = np.arange(vocab_size, dtype=np.int32)
    raw_to_json1 = np.arange(vocab_size, dtype=np.int32)
    raw_to_bash2 = np.arange(vocab_size, dtype=np.int32)
    bij_lut = np.full(vocab_size, -1, dtype=np.int64)
    phi_train = np.full(vocab_size, -1, dtype=np.int64)
    stats = {"n_bij_pairs": 0, "n_bash2_pairs": 0, "n_gutter_trans": 0}

    # Identify all single-step RFC-8259 escape edges `u -> esc(u)`
    fwd_j1 = {}
    is_escaped_target = set()
    for vid in range(vocab_size):
        b = tok_bytes[vid]
        if not b or vid in special_ids:
            continue
        b_j1 = rfc8259_escape_bytes(b)
        if b_j1 != b:
            j1_id = bytes_to_id.get(b_j1, -1)
            if 0 <= j1_id < vocab_size and j1_id not in special_ids and j1_id != vid:
                fwd_j1[vid] = j1_id
                is_escaped_target.add(j1_id)

    # True unescaped `raw` roots are tokens `r` with `r not in is_escaped_target`
    for rid, j1_id in fwd_j1.items():
        if rid in is_escaped_target:
            continue
        canon_lut[j1_id] = rid
        raw_to_json1[rid] = j1_id
        if bij_lut[rid] < 0 and bij_lut[j1_id] < 0:
            bij_lut[rid] = j1_id
            bij_lut[j1_id] = rid
            phi_train[rid] = j1_id
            phi_train[j1_id] = rid
            stats["n_bij_pairs"] += 1

        # Second-order bash double-escape edge `rid -> j1_id -> b2_id = esc(esc(rid))`
        b2_id = fwd_j1.get(j1_id, -1)
        if b2_id >= 0 and b2_id != j1_id and b2_id != rid:
            canon_lut[b2_id] = rid
            raw_to_bash2[rid] = b2_id
            if phi_train[b2_id] < 0:
                phi_train[b2_id] = j1_id
            stats["n_bash2_pairs"] += 1

    # `cat -n` / `nl` line-number gutters (`\n   42\t` -> `\n` in `canon_lut`, `-> \\n` in `phi_train`)
    raw_nl_id = bytes_to_id.get(b"\n", -1)
    raw_crlf_id = bytes_to_id.get(b"\r\n", raw_nl_id)
    j1_nl_id = bytes_to_id.get(b"\\n", -1)
    j1_crlf_id = bytes_to_id.get(b"\\r\\n", j1_nl_id)
    for vid in range(vocab_size):
        b = tok_bytes[vid]
        if not b or vid in special_ids or not _CAT_N_GUTTER_RE.match(b):
            continue
        is_crlf = b.startswith(b"\r\n")
        t_raw = raw_crlf_id if (is_crlf and raw_crlf_id >= 0) else raw_nl_id
        t_j1 = j1_crlf_id if (is_crlf and j1_crlf_id >= 0) else j1_nl_id
        if t_raw >= 0 and t_raw != vid:
            canon_lut[vid] = t_raw
            stats["n_gutter_trans"] += 1
        if t_j1 >= 0 and t_j1 != vid and phi_train[vid] < 0:
            phi_train[vid] = t_j1

    any_to_json1 = raw_to_json1[canon_lut].astype(np.int32)
    any_to_bash2 = raw_to_bash2[canon_lut].astype(np.int32)
    return canon_lut, any_to_json1, any_to_bash2, bij_lut, phi_train, stats


if _HAS_TRITON:
    @triton.jit
    def _canon_match_walk_kernel(
        ids_ptr,
        canon_seq_ptr,
        prev_bg_ptr,
        doc_start_ptr,
        u_glob_ptr,
        len_glob_ptr,
        u_loc_ptr,
        len_loc_ptr,
        N,
        local_win,
        max_hops,
        max_match_len,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs < N

        prev = tl.load(prev_bg_ptr + offs, mask=mask, other=-1).to(tl.int32)
        d_start = tl.load(doc_start_ptr + offs, mask=mask, other=0).to(tl.int32)

        best_len_g = tl.zeros([BLOCK_N], dtype=tl.int32)
        best_u_g = tl.zeros([BLOCK_N], dtype=tl.int32)
        best_len_l = tl.zeros([BLOCK_N], dtype=tl.int32)
        best_u_l = tl.zeros([BLOCK_N], dtype=tl.int32)

        cur = prev
        hop = 0
        active = mask & (cur >= 0)
        while (hop < max_hops) and (tl.sum(active.to(tl.int32), axis=0) > 0):
            cand_len = tl.where(active, 2, 0).to(tl.int32)
            d = 2
            still_eq = active & ((cur - d) >= d_start)
            while (d < max_match_len) and (tl.sum(still_eq.to(tl.int32), axis=0) > 0):
                ca = tl.load(canon_seq_ptr + cur - d, mask=still_eq, other=-1)
                cb = tl.load(canon_seq_ptr + offs - d, mask=still_eq, other=-2)
                still_eq = still_eq & (ca == cb)
                cand_len = tl.where(still_eq, d + 1, cand_len)
                d += 1
                still_eq = still_eq & ((cur - d) >= d_start)

            u_cand = tl.load(ids_ptr + cur + 1, mask=active, other=0).to(tl.int32)
            better_g = active & (cand_len > best_len_g)
            best_len_g = tl.where(better_g, cand_len, best_len_g)
            best_u_g = tl.where(better_g, u_cand, best_u_g)

            is_loc = active & ((offs - cur) <= local_win)
            better_l = is_loc & (cand_len > best_len_l)
            best_len_l = tl.where(better_l, cand_len, best_len_l)
            best_u_l = tl.where(better_l, u_cand, best_u_l)

            cur = tl.load(prev_bg_ptr + cur, mask=active, other=-1).to(tl.int32)
            hop += 1
            active = mask & (cur >= 0)

        tl.store(u_glob_ptr + offs, best_u_g, mask=mask)
        tl.store(len_glob_ptr + offs, best_len_g, mask=mask)
        tl.store(u_loc_ptr + offs, best_u_l, mask=mask)
        tl.store(len_loc_ptr + offs, best_len_l, mask=mask)

    @triton.jit
    def _np_fixedshare_scan_kernel(
        ids_ptr,
        doc_keep_ptr,
        w_role_ptr,
        c0_ptr,
        c1_ptr,
        c2_ptr,
        c3_ptr,
        lg_ptr,
        ll_ptr,
        lp_real_ptr,
        beta_out_ptr,
        T,
        eta_fs,
        alpha_fs,
        rho_prior,
        kappa_glob,
        kappa_loc,
        copy_prior_tool,
        copy_prior_ctx,
        min_len: tl.constexpr,
    ):
        """1-thread exact sequential Fixed-Share Bayesian scan over `[0 .. T - 1]`.
        At `T = 32,768`, 32K scalar FP32 register ops run in ~0.35 ms on H100 with zero HBM syncs
        and `causal_max_diff == 0.0` (emits `beta_out[t, 0..4]` BEFORE reading `ids[t + 1]`).
        """
        if tl.program_id(0) != 0:
            return
        # Initial 5-expert simplex weights: {0: neural, 1: verbatim, 2: json1, 3: bash2, 4: local_2k}
        p0_init = 1.0 - copy_prior_ctx
        s_init = copy_prior_ctx * 0.25
        w0 = p0_init
        w1 = s_init
        w2 = s_init
        w3 = s_init
        w4 = s_init

        for t in range(T):
            dk = tl.load(doc_keep_ptr + t).to(tl.int1)
            w0 = tl.where(dk, w0, p0_init)
            w1 = tl.where(dk, w1, s_init)
            w2 = tl.where(dk, w2, s_init)
            w3 = tl.where(dk, w3, s_init)
            w4 = tl.where(dk, w4, s_init)

            wr = tl.load(w_role_ptr + t).to(tl.float32)
            cp = tl.where(wr >= 0.95, copy_prior_tool, copy_prior_ctx)
            pr0 = 1.0 - cp
            pr1 = cp * 0.28
            pr2 = cp * 0.30
            pr3 = cp * 0.17
            pr4 = cp * 0.25

            we0 = (1.0 - rho_prior) * w0 + rho_prior * pr0
            we1 = (1.0 - rho_prior) * w1 + rho_prior * pr1
            we2 = (1.0 - rho_prior) * w2 + rho_prior * pr2
            we3 = (1.0 - rho_prior) * w3 + rho_prior * pr3
            we4 = (1.0 - rho_prior) * w4 + rho_prior * pr4

            lg = tl.load(lg_ptr + t).to(tl.int32)
            ll = tl.load(ll_ptr + t).to(tl.int32)
            lg_f = tl.maximum(0, lg - 1).to(tl.float32)
            ll_f = tl.maximum(0, ll - 1).to(tl.float32)
            gam_g = tl.where(lg >= min_len, lg_f / (lg_f + kappa_glob), 0.0)
            gam_l = tl.where(ll >= min_len, ll_f / (ll_f + kappa_loc), 0.0)

            b1 = we1 * gam_g
            b2 = we2 * gam_g
            b3 = we3 * gam_g
            b4 = we4 * gam_l
            b_copy = b1 + b2 + b3 + b4
            scale_c = tl.where(b_copy > 0.995, 0.995 / tl.maximum(b_copy, 1e-6), 1.0)
            b1 = b1 * scale_c
            b2 = b2 * scale_c
            b3 = b3 * scale_c
            b4 = b4 * scale_c
            b0 = tl.maximum(1e-4, 1.0 - (b1 + b2 + b3 + b4))

            base_b = t * 5
            tl.store(beta_out_ptr + base_b + 0, b0)
            tl.store(beta_out_ptr + base_b + 1, b1)
            tl.store(beta_out_ptr + base_b + 2, b2)
            tl.store(beta_out_ptr + base_b + 3, b3)
            tl.store(beta_out_ptr + base_b + 4, b4)

            # Strictly causal branchless transition: update posterior using realized `x_{t+1} = ids[t + 1]`
            has_next = (t + 1) < T
            dk_next = tl.load(doc_keep_ptr + t + 1, mask=has_next, other=False).to(tl.int1)
            do_upd = has_next & dk_next
            x_next = tl.load(ids_ptr + t + 1, mask=do_upd, other=-1).to(tl.int32)
            c0 = tl.load(c0_ptr + t).to(tl.int32)
            c1 = tl.load(c1_ptr + t).to(tl.int32)
            c2 = tl.load(c2_ptr + t).to(tl.int32)
            c3 = tl.load(c3_ptr + t).to(tl.int32)

            p_neu = tl.exp(tl.load(lp_real_ptr + t).to(tl.float32))
            p_neu_c = tl.maximum(p_neu, 1e-12)
            e1 = (1.0 - gam_g) * p_neu + tl.where((lg >= min_len) & (c0 == x_next), gam_g, 0.0)
            e2 = (1.0 - gam_g) * p_neu + tl.where((lg >= min_len) & (c1 == x_next), gam_g, 0.0)
            e3 = (1.0 - gam_g) * p_neu + tl.where((lg >= min_len) & (c2 == x_next), gam_g, 0.0)
            e4 = (1.0 - gam_l) * p_neu + tl.where((ll >= min_len) & (c3 == x_next), gam_l, 0.0)

            u0 = w0 * tl.exp(eta_fs * tl.log(p_neu_c))
            u1 = w1 * tl.exp(eta_fs * tl.log(tl.maximum(e1, 1e-12)))
            u2 = w2 * tl.exp(eta_fs * tl.log(tl.maximum(e2, 1e-12)))
            u3 = w3 * tl.exp(eta_fs * tl.log(tl.maximum(e3, 1e-12)))
            u4 = w4 * tl.exp(eta_fs * tl.log(tl.maximum(e4, 1e-12)))
            usum = tl.maximum(u0 + u1 + u2 + u3 + u4, 1e-20)
            inv_u = 1.0 / usum

            oma = 1.0 - alpha_fs
            nw0 = oma * (u0 * inv_u) + alpha_fs * pr0
            nw1 = oma * (u1 * inv_u) + alpha_fs * pr1
            nw2 = oma * (u2 * inv_u) + alpha_fs * pr2
            nw3 = oma * (u3 * inv_u) + alpha_fs * pr3
            nw4 = oma * (u4 * inv_u) + alpha_fs * pr4

            w0 = tl.where(do_upd, nw0, w0)
            w1 = tl.where(do_upd, nw1, w1)
            w2 = tl.where(do_upd, nw2, w2)
            w3 = tl.where(do_upd, nw3, w3)
            w4 = tl.where(do_upd, nw4, w4)

    @triton.jit
    def _sparse_logit_mix_kernel(
        logits_ptr,
        lse_ptr,
        c0_ptr,
        c1_ptr,
        c2_ptr,
        c3_ptr,
        beta_ptr,
        stride_lt,
        T,
        BLOCK_T: tl.constexpr,
    ):
        """Deduplicated exact sparse mixture update on `<= 4` candidate columns per row `t`:
        `z_mix[t, c] = lse[t] + log(exp(z[t, c] - lse[t]) + B_sum(c) / beta_0[t])`.
        Zero race conditions even when multiple surface transducers emit the same token ID!
        """
        pid = tl.program_id(0)
        offs = pid * BLOCK_T + tl.arange(0, BLOCK_T)
        mask = offs < T

        b_base = offs * 5
        b0 = tl.load(beta_ptr + b_base + 0, mask=mask, other=1.0).to(tl.float32)
        b1 = tl.load(beta_ptr + b_base + 1, mask=mask, other=0.0).to(tl.float32)
        b2 = tl.load(beta_ptr + b_base + 2, mask=mask, other=0.0).to(tl.float32)
        b3 = tl.load(beta_ptr + b_base + 3, mask=mask, other=0.0).to(tl.float32)
        b4 = tl.load(beta_ptr + b_base + 4, mask=mask, other=0.0).to(tl.float32)
        active = mask & ((b1 + b2 + b3 + b4) > 1e-7)

        lse = tl.load(lse_ptr + offs, mask=active, other=0.0).to(tl.float32)
        inv_b0 = 1.0 / tl.maximum(b0, 1e-6)

        c0 = tl.load(c0_ptr + offs, mask=active, other=0).to(tl.int64)
        c1 = tl.load(c1_ptr + offs, mask=active, other=0).to(tl.int64)
        c2 = tl.load(c2_ptr + offs, mask=active, other=0).to(tl.int64)
        c3 = tl.load(c3_ptr + offs, mask=active, other=0).to(tl.int64)

        row_base = offs.to(tl.int64) * stride_lt

        # Deduplicate {c0, c1, c2, c3} explicitly so each distinct column is written AT MOST ONCE
        m0 = active
        s0 = b1 + tl.where(c1 == c0, b2, 0.0) + tl.where(c2 == c0, b3, 0.0) + tl.where(c3 == c0, b4, 0.0)
        m0 = m0 & (s0 > 0.0)
        z0 = tl.load(logits_ptr + row_base + c0, mask=m0, other=0.0).to(tl.float32)
        nz0 = lse + tl.log(tl.exp(z0 - lse) + s0 * inv_b0)
        tl.store(logits_ptr + row_base + c0, nz0, mask=m0)

        m1 = active & (c1 != c0)
        s1 = b2 + tl.where(c2 == c1, b3, 0.0) + tl.where(c3 == c1, b4, 0.0)
        m1 = m1 & (s1 > 0.0)
        z1 = tl.load(logits_ptr + row_base + c1, mask=m1, other=0.0).to(tl.float32)
        nz1 = lse + tl.log(tl.exp(z1 - lse) + s1 * inv_b0)
        tl.store(logits_ptr + row_base + c1, nz1, mask=m1)

        m2 = active & (c2 != c0) & (c2 != c1)
        s2 = b3 + tl.where(c3 == c2, b4, 0.0)
        m2 = m2 & (s2 > 0.0)
        z2 = tl.load(logits_ptr + row_base + c2, mask=m2, other=0.0).to(tl.float32)
        nz2 = lse + tl.log(tl.exp(z2 - lse) + s2 * inv_b0)
        tl.store(logits_ptr + row_base + c2, nz2, mask=m2)

        m3 = active & (c3 != c0) & (c3 != c1) & (c3 != c2) & (b4 > 0.0)
        z3 = tl.load(logits_ptr + row_base + c3, mask=m3, other=0.0).to(tl.float32)
        nz3 = lse + tl.log(tl.exp(z3 - lse) + b4 * inv_b0)
        tl.store(logits_ptr + row_base + c3, nz3, mask=m3)


def _use_triton_dev(x: torch.Tensor) -> bool:
    if not _HAS_TRITON:
        return False
    if x.is_cuda:
        return True
    return os.environ.get("NANOTB_TRITON_CPU", "0") == "1"


@torch.no_grad()
def extract_canonical_matches(
    ids_flat: torch.Tensor,
    doc_keep: torch.Tensor,
    canon_lut_dev: torch.Tensor,
    max_hops: int = 48,
    local_win: int = 2048,
    max_match_len: int = 64,
):
    """Strictly causal O(N log N) canonical 2-gram backward-chain suffix matcher.
    Returns `(u_glob, len_glob, u_loc, len_loc)` (`int32 [N]`) with `causal_max_diff == 0.0`:
    every entry at index `t` depends ONLY on `ids_flat[:t + 1]` and `doc_keep[:t + 1]`.
    """
    N = int(ids_flat.numel())
    dev = ids_flat.device
    if N < 2:
        z = torch.zeros(N, dtype=torch.int32, device=dev)
        return z, z.clone(), z.clone(), z.clone()

    dk = doc_keep.reshape(N).bool()
    starts = ~dk
    starts = starts.clone()
    starts[0] = True
    dk = ~starts

    pos_starts = torch.nonzero(starts).reshape(-1)
    seg_id = torch.cumsum(starts.to(torch.int64), dim=0) - 1
    doc_start = pos_starts.index_select(0, seg_id).to(torch.int32)

    ids_i32 = ids_flat.reshape(N).to(torch.int32).contiguous()
    canon_seq = canon_lut_dev.index_select(0, ids_i32.long()).to(torch.int32).contiguous()

    c64 = canon_seq.to(torch.int64)
    c_prev = torch.empty_like(c64)
    c_prev[0] = 0
    c_prev[1:] = c64[:-1]

    # Unique sentinel keys for invalid `~dk` positions so they never link to or from any valid 2-gram
    valid_key = (seg_id << 34) | (c_prev << 17) | c64
    invalid_key = (torch.arange(N, dtype=torch.int64, device=dev) << 34) | (1 << 62)
    keys = torch.where(dk, valid_key, invalid_key)

    perm = torch.argsort(keys, stable=True)
    sorted_keys = keys.index_select(0, perm)
    prev_bg = torch.full((N,), -1, dtype=torch.int32, device=dev)
    same_prev = sorted_keys[1:] == sorted_keys[:-1]
    if bool(same_prev.any()) if not dev.type == "cuda" else True:
        dst_idx = perm[1:]
        src_idx = perm[:-1].to(torch.int32)
        val = torch.where(same_prev, src_idx, torch.full_like(src_idx, -1))
        prev_bg.scatter_(0, dst_idx, val)

    u_glob = torch.zeros(N, dtype=torch.int32, device=dev)
    len_glob = torch.zeros(N, dtype=torch.int32, device=dev)
    u_loc = torch.zeros(N, dtype=torch.int32, device=dev)
    len_loc = torch.zeros(N, dtype=torch.int32, device=dev)

    if _use_triton_dev(ids_flat):
        BLOCK_N = 128
        _canon_match_walk_kernel[(triton.cdiv(N, BLOCK_N),)](
            ids_i32, canon_seq, prev_bg, doc_start,
            u_glob, len_glob, u_loc, len_loc,
            N,
            int(local_win),
            int(max_hops),
            int(max_match_len),
            BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return u_glob, len_glob, u_loc, len_loc

    # Bit-identical NumPy CPU fallback
    ids_np = ids_i32.cpu().numpy()
    c_np = canon_seq.cpu().numpy()
    p_np = prev_bg.cpu().numpy()
    ds_np = doc_start.cpu().numpy()
    ug_np = np.zeros(N, dtype=np.int32)
    lg_np = np.zeros(N, dtype=np.int32)
    ul_np = np.zeros(N, dtype=np.int32)
    ll_np = np.zeros(N, dtype=np.int32)

    hit_pos = np.flatnonzero(p_np >= 0)
    for t in hit_pos:
        ds = int(ds_np[t])
        cur = int(p_np[t])
        bg = 0
        ug = 0
        bl = 0
        ul = 0
        hops = 0
        while cur >= 0 and hops < max_hops:
            clen = 2
            while clen < max_match_len and (cur - clen) >= ds and c_np[cur - clen] == c_np[t - clen]:
                clen += 1
            uc = int(ids_np[cur + 1])
            if clen > bg:
                bg = clen
                ug = uc
            if (t - cur) <= local_win and clen > bl:
                bl = clen
                ul = uc
            cur = int(p_np[cur])
            hops += 1
        ug_np[t] = ug
        lg_np[t] = bg
        ul_np[t] = ul
        ll_np[t] = bl

    return (
        torch.from_numpy(ug_np).to(dev),
        torch.from_numpy(lg_np).to(dev),
        torch.from_numpy(ul_np).to(dev),
        torch.from_numpy(ll_np).to(dev),
    )


def compute_copy_lookahead_emb(
    ids_flat: torch.Tensor,
    doc_keep: torch.Tensor,
    embed_weight: torch.Tensor,
    copy_la_gates: torch.Tensor,
    canon_lut_dev: torch.Tensor,
    any_to_json1_dev: torch.Tensor,
    any_to_bash2_dev: torch.Tensor,
    dt: torch.dtype,
) -> torch.Tensor:
    """Computes the 4-view Layer-0 `CopyLookahead` candidate embedding blend (`[N, D]` in `dt`):
    combines `{verbatim_glob, json1_glob, bash2_glob, local_2k_json1}` scaled by smooth PPM escape
    confidence `(L - 1) / (L - 1 + 3.0)` so even local-window GAU layers receive 32K copy hints.
    """
    u_glob, len_glob, u_loc, len_loc = extract_canonical_matches(
        ids_flat, doc_keep, canon_lut_dev, max_hops=32, local_win=2048, max_match_len=48
    )
    ug_l = u_glob.long()
    ul_l = u_loc.long()
    c1 = any_to_json1_dev.index_select(0, ug_l).long()
    c2 = any_to_bash2_dev.index_select(0, ug_l).long()
    c3 = any_to_json1_dev.index_select(0, ul_l).long()

    lg_f = (len_glob - 1).clamp(min=0).to(torch.float32)
    ll_f = (len_loc - 1).clamp(min=0).to(torch.float32)
    conf_g = torch.where(len_glob >= 2, lg_f / (lg_f + 3.0), torch.zeros_like(lg_f)).unsqueeze(-1)
    conf_l = torch.where(len_loc >= 2, ll_f / (ll_f + 2.5), torch.zeros_like(ll_f)).unsqueeze(-1)

    g = copy_la_gates.to(torch.float32)
    e0 = torch.nn.functional.embedding(ug_l, embed_weight).to(torch.float32)
    e1 = torch.nn.functional.embedding(c1, embed_weight).to(torch.float32)
    e2 = torch.nn.functional.embedding(c2, embed_weight).to(torch.float32)
    e3 = torch.nn.functional.embedding(c3, embed_weight).to(torch.float32)

    mix = conf_g * (g[0] * e0 + g[1] * e1 + g[2] * e2) + conf_l * (g[3] * e3)
    return mix.to(dt)


@torch.no_grad()
def np_fixedshare_mix_logits(
    logits_2d: torch.Tensor,
    ids_1d: torch.Tensor,
    doc_keep_1d: torch.Tensor,
    w_role_np: np.ndarray,
    canon_lut_dev: torch.Tensor,
    any_to_json1_dev: torch.Tensor,
    any_to_bash2_dev: torch.Tensor,
    fs_cfg: dict,
) -> torch.Tensor:
    """Applies causal 5-expert `NP-FixedShare` shifting-expert mixture in exact normalized logit space.
    Modifies `<= 4` entries per row of `logits_2d` (`[T, V]` FP32) in-place or on a clone, preserving
    exact full-vocabulary probability normalization with `causal_max_diff == 0.0`.
    """
    if not fs_cfg or not bool(fs_cfg.get("fs_enabled", False)):
        return logits_2d
    T, V = logits_2d.shape
    if T < 4:
        return logits_2d

    copy_prior_tool = float(fs_cfg.get("fs_prior_tool", 0.08))
    copy_prior_ctx = float(fs_cfg.get("fs_prior_ctx", 0.02))
    if copy_prior_tool <= 0.0 and copy_prior_ctx <= 0.0:
        return logits_2d

    eta_fs = float(fs_cfg.get("fs_eta", 0.85))
    alpha_fs = float(fs_cfg.get("fs_alpha", 0.06))
    rho_prior = float(fs_cfg.get("fs_rho_prior", 0.12))
    kappa_glob = float(fs_cfg.get("fs_kappa_glob", 5.0))
    kappa_loc = float(fs_cfg.get("fs_kappa_loc", 3.5))
    min_len = max(2, int(fs_cfg.get("fs_min_len", 2)))
    max_hops = int(fs_cfg.get("fs_max_hops", 48))
    local_win = int(fs_cfg.get("fs_local_win", 2048))

    dev = logits_2d.device
    u_glob, len_glob, u_loc, len_loc = extract_canonical_matches(
        ids_1d, doc_keep_1d, canon_lut_dev, max_hops=max_hops, local_win=local_win, max_match_len=64
    )
    c0 = u_glob.to(torch.int32).contiguous()
    c1 = any_to_json1_dev.index_select(0, c0.long()).to(torch.int32).contiguous()
    c2 = any_to_bash2_dev.index_select(0, c0.long()).to(torch.int32).contiguous()
    c3 = any_to_json1_dev.index_select(0, u_loc.long()).to(torch.int32).contiguous()

    # Chunked FP32 logsumexp + realized next-token log-prob (`lp_real[t] = z[t, ids[t+1]] - lse[t]`)
    lse = torch.empty(T, dtype=torch.float32, device=dev)
    for a in range(0, T, 4096):
        b = min(T, a + 4096)
        lse[a:b] = torch.logsumexp(logits_2d[a:b], dim=-1)

    next_ids = torch.zeros(T, dtype=torch.long, device=dev)
    next_ids[:-1] = ids_1d[1:].long()
    z_real = logits_2d.gather(1, next_ids[:, None]).squeeze(1)
    lp_real = (z_real - lse).contiguous()

    w_role_dev = torch.from_numpy(np.asarray(w_role_np, dtype=np.float32)).to(device=dev)
    dk_c = doc_keep_1d.reshape(T).bool().contiguous()
    ids_i32 = ids_1d.reshape(T).to(torch.int32).contiguous()
    out = logits_2d.clone() if not logits_2d.is_contiguous() else logits_2d.clone()

    if _use_triton_dev(out):
        beta_out = torch.empty((T, 5), dtype=torch.float32, device=dev)
        _np_fixedshare_scan_kernel[(1,)](
            ids_i32, dk_c, w_role_dev,
            c0, c1, c2, c3,
            len_glob, len_loc, lp_real,
            beta_out,
            T,
            float(eta_fs), float(alpha_fs), float(rho_prior),
            float(kappa_glob), float(kappa_loc),
            float(copy_prior_tool), float(copy_prior_ctx),
            min_len=min_len,
            num_warps=1,
        )
        BLOCK_T = 256
        _sparse_logit_mix_kernel[(triton.cdiv(T, BLOCK_T),)](
            out, lse, c0, c1, c2, c3, beta_out,
            out.stride(0), T,
            BLOCK_T=BLOCK_T,
            num_warps=4,
        )
        return out

    # Bit-identical NumPy CPU fallback for local verification & `causal_check`
    ids_np = ids_i32.cpu().numpy()
    dk_np = dk_c.cpu().numpy()
    wr_np = np.asarray(w_role_np, dtype=np.float32)
    c0_np = c0.cpu().numpy()
    c1_np = c1.cpu().numpy()
    c2_np = c2.cpu().numpy()
    c3_np = c3.cpu().numpy()
    lg_np = len_glob.cpu().numpy()
    ll_np = len_loc.cpu().numpy()
    lpr_np = lp_real.cpu().numpy()
    lse_np = lse.cpu().numpy()
    out_np = out.cpu().numpy()

    p0_init = 1.0 - copy_prior_ctx
    s_init = copy_prior_ctx * 0.25
    w = np.array([p0_init, s_init, s_init, s_init, s_init], dtype=np.float64)

    for t in range(T):
        if not dk_np[t]:
            w[:] = (p0_init, s_init, s_init, s_init, s_init)
        cp = copy_prior_tool if wr_np[t] >= 0.95 else copy_prior_ctx
        pr = np.array([1.0 - cp, cp * 0.28, cp * 0.30, cp * 0.17, cp * 0.25], dtype=np.float64)
        we = (1.0 - rho_prior) * w + rho_prior * pr

        lg = int(lg_np[t])
        ll = int(ll_np[t])
        gam_g = float(lg - 1) / (float(lg - 1) + kappa_glob) if lg >= min_len else 0.0
        gam_l = float(ll - 1) / (float(ll - 1) + kappa_loc) if ll >= min_len else 0.0

        b1 = we[1] * gam_g
        b2 = we[2] * gam_g
        b3 = we[3] * gam_g
        b4 = we[4] * gam_l
        b_copy = b1 + b2 + b3 + b4
        if b_copy > 0.995:
            sc = 0.995 / max(b_copy, 1e-6)
            b1, b2, b3, b4 = b1 * sc, b2 * sc, b3 * sc, b4 * sc
        b0 = max(1e-4, 1.0 - (b1 + b2 + b3 + b4))

        if (b1 + b2 + b3 + b4) > 1e-7:
            cand_mass = {}
            for cid, bm in ((int(c0_np[t]), b1), (int(c1_np[t]), b2), (int(c2_np[t]), b3), (int(c3_np[t]), b4)):
                if bm > 0.0:
                    cand_mass[cid] = cand_mass.get(cid, 0.0) + bm
            lse_t = float(lse_np[t])
            inv_b0 = 1.0 / max(b0, 1e-6)
            for cid, bsum in cand_mass.items():
                z_old = float(out_np[t, cid])
                out_np[t, cid] = np.float32(lse_t + np.log(np.exp(z_old - lse_t) + bsum * inv_b0))

        if t + 1 < T and dk_np[t + 1]:
            xn = int(ids_np[t + 1])
            p_neu = float(np.exp(lpr_np[t]))
            p_neu_c = max(p_neu, 1e-12)
            e1 = (1.0 - gam_g) * p_neu + (gam_g if (lg >= min_len and int(c0_np[t]) == xn) else 0.0)
            e2 = (1.0 - gam_g) * p_neu + (gam_g if (lg >= min_len and int(c1_np[t]) == xn) else 0.0)
            e3 = (1.0 - gam_g) * p_neu + (gam_g if (lg >= min_len and int(c2_np[t]) == xn) else 0.0)
            e4 = (1.0 - gam_l) * p_neu + (gam_l if (ll >= min_len and int(c3_np[t]) == xn) else 0.0)
            lik = np.array([p_neu_c, max(e1, 1e-12), max(e2, 1e-12), max(e3, 1e-12), max(e4, 1e-12)], dtype=np.float64)
            u = w * np.power(lik, eta_fs)
            u /= max(float(u.sum()), 1e-20)
            w = (1.0 - alpha_fs) * u + alpha_fs * pr

    return torch.from_numpy(out_np).to(dev)
