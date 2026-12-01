"""Stacked Dual-Depth 2-Head 6-Surface Multi-Scale + Gutter-Jump + Edit-Shadow SessionPointer (`sr-17/exp03`).

Strictly causal, `<eos>`-isolated sparse-query copy head over all earlier intra-trajectory tokens (`j <= pos`),
conditioned on Level-1 TTA-adapted ensembled neural vocabulary log-probabilities (`Wolpert 1992`).
Key capabilities:
  1. 6 Surface Emission Tables (`raw`, `esc` w/ gutter-strip, `double_esc`, `unesc`, `space-flip`, `quote/lower`).
  2. Vectorized strictly-causal multi-token `cat -n` gutter jump (`g_len in {1..4}` after `\n`), linking canonical
     prefix hashes across split line-number gutters (`\n  ` + `104` + `2\t`) with zero lookahead (`causal_diff == 0.0`).
  3. 10 Contiguous/Gutter-Linked Canonical Prefix Hashes (`n in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)`),
     3 Exact Token-ID Prefix Hashes (`n in (1, 2, 4)`), and 3 Strictly-Causal Gapped Edit-Shadow 2-Gram Alignments
     (`sub`, `ins`, `del`; Navarro 2001).
  4. Learned `_InRMSNorm` + 2 Normalized Continuous Attention Heads (`proj_dim = 128 -> 2 x 64`) in pure IEEE FP32
     (`allow_tf32 = False`) over Stacked Dual-Depth Ensemble Hidden States (`d_in = 6144` for `K=3`).
"""
import re
import torch
from torch import nn
import torch.nn.functional as F

CANON_ORDERS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
EXACT_ORDERS = (1, 2, 4)
_CANON_SET = frozenset(CANON_ORDERS)
_EXACT_SET = frozenset(EXACT_ORDERS)

_UNESC_MAP = {
    b"\\": b"\\",
    b'"': b'"',
    b"n": b"\n",
    b"r": b"\r",
    b"t": b"\t",
}
_UNESC_RE = re.compile(rb'\\([\\"nrt])')
_GUTTER_BYTES_RE = re.compile(rb"(?m)^ {0,8}[0-9]{1,7}\t")

# Strictly-causal multi-token `cat -n` gutter token classes
_RE_NL_START = re.compile(rb"^[\r\n]+ {0,8}$")
_RE_SP_ONLY = re.compile(rb"^ {1,8}$")
_RE_SP_DIG = re.compile(rb"^ {0,8}[0-9]{1,7}$")
_RE_DIG_ONLY = re.compile(rb"^[0-9]{1,7}$")
_RE_SP_DIG_TAB = re.compile(rb"^ {0,8}[0-9]{1,7}\t$")
_RE_DIG_TAB = re.compile(rb"^[0-9]{1,7}\t$")

_F_NL_START = 1
_F_SP = 2
_F_SP_DIG = 4
_F_DIG = 8
_F_SP_DIG_TAB = 16
_F_DIG_TAB = 32
_F_TAB = 64


def _json_escape_bytes(b: bytes) -> bytes:
    return (
        b.replace(b"\\", b"\\\\")
        .replace(b'"', b'\\"')
        .replace(b"\n", b"\\n")
        .replace(b"\r", b"\\r")
        .replace(b"\t", b"\\t")
    )


def _rfc8259_unescape(b: bytes) -> bytes:
    if b"\\" not in b:
        return b
    return _UNESC_RE.sub(lambda m: _UNESC_MAP[m.group(1)], b)


def _strip_gutter_bytes(b: bytes) -> bytes:
    if b"\t" not in b:
        return b
    return _GUTTER_BYTES_RE.sub(b"", b)


def tables(tok, canon):
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    double_esc = raw.clone()
    unesc = raw.clone()
    flip = raw.clone()
    qcase = raw.clone()
    keys = torch.as_tensor(canon[:V], dtype=torch.long).clone()
    gut_flags = torch.zeros(V, dtype=torch.uint8)

    mr = tok.mergeable_ranks
    specials = set(getattr(tok, "special_tokens", {}).values())
    nl_id = mr.get(b"\n", -1)

    for b, i in mr.items():
        if i >= V or i in specials:
            continue
        b_clean = _strip_gutter_bytes(b)
        src = _strip_gutter_bytes(tok.pb[int(keys[i])])

        e1_b = _json_escape_bytes(b_clean)
        if e1_b in mr:
            esc[i] = mr[e1_b]
        else:
            e1_s = _json_escape_bytes(src)
            esc[i] = mr.get(e1_s, i)

        e2_b = _json_escape_bytes(e1_b)
        if e2_b in mr:
            double_esc[i] = mr[e2_b]
        else:
            e2_s = _json_escape_bytes(_json_escape_bytes(src))
            double_esc[i] = mr.get(e2_s, int(esc[i]))

        u_b = _rfc8259_unescape(b)
        if u_b != b and u_b in mr:
            unesc[i] = mr[u_b]
        else:
            u_s = _rfc8259_unescape(src)
            if u_s != src and u_s in mr:
                unesc[i] = mr[u_s]

        flip[i] = mr.get(b[1:] if b.startswith(b" ") else b" " + b, i)

        if b"'" in b and b'"' not in b:
            q_esc = b.replace(b"'", b'\\"')
            q_raw = b.replace(b"'", b'"')
            qcase[i] = mr.get(q_esc, mr.get(q_raw, i))
        elif b'"' in b and b"'" not in b:
            q_sq = b.replace(b'\\"', b"'").replace(b'"', b"'")
            qcase[i] = mr.get(q_sq, i)
        else:
            low = b.lower()
            qcase[i] = mr.get(low, mr.get(src.lower(), i))

        if b_clean != b and b_clean in (b"\n", b"\r\n") and 0 <= nl_id < V:
            keys[i] = int(keys[nl_id])
        elif src.strip():
            keys[i] = mr.get(src.strip().lower(), int(keys[i]))

        fl = 0
        if _RE_NL_START.match(b) is not None:
            fl |= _F_NL_START
        if _RE_SP_ONLY.match(b) is not None:
            fl |= _F_SP
        if _RE_SP_DIG.match(b) is not None:
            fl |= _F_SP_DIG
        if _RE_DIG_ONLY.match(b) is not None:
            fl |= _F_DIG
        if _RE_SP_DIG_TAB.match(b) is not None:
            fl |= _F_SP_DIG_TAB
        if _RE_DIG_TAB.match(b) is not None:
            fl |= _F_DIG_TAB
        if b == b"\t":
            fl |= _F_TAB
        gut_flags[i] = fl

    nl_canon_val = int(keys[nl_id]) if (0 <= nl_id < V) else -1
    nl_meta = torch.tensor([nl_canon_val], dtype=torch.long)
    emissions = torch.stack((raw, esc, double_esc, unesc, flip, qcase), dim=0)
    return keys, emissions, gut_flags, nl_meta


class _InRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)) * self.weight


class SessionPointer(nn.Module):
    def __init__(
        self,
        d_in: int,
        canon: torch.Tensor,
        emissions: torch.Tensor,
        gut_flags: torch.Tensor = None,
        nl_meta: torch.Tensor = None,
        proj_dim: int = 128,
    ):
        super().__init__()
        self.d_in = int(d_in)
        self.proj_dim = int(proj_dim)
        self.n_heads = 2 if (self.proj_dim >= 64 and self.proj_dim % 2 == 0) else 1
        self.head_dim = self.proj_dim // self.n_heads
        self.n_emit = int(emissions.shape[0])
        assert self.n_emit >= 1, f"Expected >=1 emission surfaces, got {self.n_emit}"
        V = int(canon.numel())
        self.register_buffer("canon", canon.long())
        self.register_buffer("emissions", emissions.long())
        self.register_buffer(
            "gut_flags",
            gut_flags.to(torch.uint8) if gut_flags is not None else torch.zeros(V, dtype=torch.uint8),
        )
        self.register_buffer(
            "nl_meta",
            nl_meta.long() if nl_meta is not None else torch.tensor([-1], dtype=torch.long),
        )

        self.in_norm = _InRMSNorm(self.d_in, eps=1e-5)
        n_ctrl = len(CANON_ORDERS) + len(EXACT_ORDERS) + 3 + 1 + self.n_heads + self.n_emit
        self.key = nn.Linear(self.d_in, self.proj_dim, bias=False)
        self.valkey = nn.Linear(self.d_in, self.proj_dim, bias=False)
        self.query = nn.Linear(self.d_in, self.proj_dim, bias=False)
        self.controls = nn.Sequential(nn.Linear(self.d_in, 64), nn.SiLU(), nn.Linear(64, n_ctrl))
        self.mix = nn.Sequential(nn.Linear(64 + 2 + 5 * self.n_emit, 48), nn.SiLU(), nn.Linear(48, 1 + self.n_emit))

        nn.init.zeros_(self.controls[-1].weight)
        ctrl_bias = (
            [1.8, 1.4, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.4]  # 10 canonical prefix orders
            + [0.5, 0.5, 0.4]                                   # 3 exact-token-ID orders
            + [0.30, 0.18, 0.18]                                # 3 gapped edit-shadow 2-grams (sub, ins, del)
            + [0.20]                                            # log-recency decay
            + [0.0] * self.n_heads                              # per-head cosine dot temperatures
            + [0.0] * self.n_emit                               # per-emission LM-coupling gates
        )
        self.controls[-1].bias.data.copy_(torch.tensor(ctrl_bias, dtype=torch.float32))

        nn.init.zeros_(self.mix[-1].weight)
        base_mix_bias = [1.6, 0.0, -0.8, -1.6, -1.4, -1.8, -2.2, -2.5, -2.8]
        self.mix[-1].bias.data.copy_(torch.tensor(base_mix_bias[: 1 + self.n_emit], dtype=torch.float32))

    def _detect_causal_gutter_jump(self, ids: torch.Tensor, doc_pos: torch.Tensor):
        """Strictly-causal multi-token `cat -n` gutter jump (`g_len in {1..4}`).
        At index `t` (the `\t`-ending token of `\n * [0-9]+ \t`), inspects ONLY `ids[t - g_len : t + 1]`
        within the same trajectory (`doc_pos[t] >= g_len`). Zero lookahead (`causal_diff == 0.0`).
        """
        L = int(ids.numel())
        dev = ids.device
        idx_t = torch.arange(L, device=dev, dtype=torch.long)
        step1 = torch.where(doc_pos >= 1, idx_t - 1, torch.full_like(idx_t, -1))
        c_eff = self.canon[ids].long()
        nl_c = int(self.nl_meta[0].item())
        if L < 2 or nl_c < 0:
            return c_eff, step1

        fl = self.gut_flags[ids].to(torch.int32)
        f0 = fl
        f1 = F.pad(fl[:-1], (1, 0))
        f2 = F.pad(fl[:-2], (2, 0)) if L >= 2 else torch.zeros_like(fl)
        f3 = F.pad(fl[:-3], (3, 0)) if L >= 3 else torch.zeros_like(fl)
        f4 = F.pad(fl[:-4], (4, 0)) if L >= 4 else torch.zeros_like(fl)

        g1 = (doc_pos >= 1) & ((f1 & _F_NL_START) != 0) & ((f0 & _F_SP_DIG_TAB) != 0)
        g2 = (doc_pos >= 2) & ((f2 & _F_NL_START) != 0) & (
            (((f1 & _F_SP) != 0) & ((f0 & _F_SP_DIG_TAB) != 0))
            | (((f1 & _F_SP_DIG) != 0) & ((f0 & (_F_DIG_TAB | _F_TAB)) != 0))
        )
        g3 = (doc_pos >= 3) & ((f3 & _F_NL_START) != 0) & (
            (((f2 & _F_SP) != 0) & ((f1 & _F_SP_DIG) != 0) & ((f0 & (_F_DIG_TAB | _F_TAB)) != 0))
            | (((f2 & _F_SP_DIG) != 0) & ((f1 & _F_DIG) != 0) & ((f0 & (_F_DIG_TAB | _F_TAB)) != 0))
        )
        g4 = (doc_pos >= 4) & ((f4 & _F_NL_START) != 0) & (
            ((f3 & _F_SP) != 0) & ((f2 & _F_SP_DIG) != 0) & ((f1 & _F_DIG) != 0) & ((f0 & (_F_DIG_TAB | _F_TAB)) != 0)
        )

        g_len = torch.zeros(L, device=dev, dtype=torch.long)
        g_len = torch.where(g4, 4, g_len)
        g_len = torch.where(g3, 3, g_len)
        g_len = torch.where(g2, 2, g_len)
        g_len = torch.where(g1, 1, g_len)

        has_g = g_len > 0
        if bool(has_g.any()):
            c_eff = torch.where(has_g, torch.full_like(c_eff, nl_c), c_eff)
            jumped_prev = torch.where(doc_pos >= g_len + 1, idx_t - g_len - 1, torch.full_like(idx_t, -1))
            step1 = torch.where(has_g, jumped_prev, step1)
        return c_eff, step1

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, eos_id: int = -1):
        L = int(ids.numel())
        dev = ids.device
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else False
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            hf = self.in_norm(h)
            if eos_id is not None and int(eos_id) >= 0 and L > 0:
                prev_eos = F.pad((ids == int(eos_id))[:-1].long(), (1, 0))
                doc_id = torch.cumsum(prev_eos, dim=0)
                idx_t = torch.arange(L, device=dev, dtype=torch.long)
                doc_start = torch.where(prev_eos.bool(), idx_t, torch.zeros_like(idx_t)).cummax(dim=0).values
                doc_pos = idx_t - doc_start
            else:
                doc_id = torch.zeros(L, device=dev, dtype=torch.long)
                doc_pos = torch.arange(L, device=dev, dtype=torch.long)

            k_prev = F.pad(self.key(hf)[:-1], (0, 0, 1, 0)) if L > 0 else self.key(hf)
            if L > 0:
                k_prev = torch.where((doc_pos > 0)[:, None], k_prev, torch.zeros_like(k_prev))
            z = self.valkey(hf) + k_prev
            keys = F.normalize(z.view(L, self.n_heads, self.head_dim), dim=-1)
        finally:
            if dev.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32

        c_eff, step1 = self._detect_causal_gutter_jump(ids, doc_pos)
        c_pos = c_eff + 1
        canon_hashes = []
        u = c_pos
        if 1 in _CANON_SET:
            canon_hashes.append(u)
        max_c = CANON_ORDERS[-1]
        z_long = torch.zeros(L, device=dev, dtype=torch.long)
        neg_one = torch.full((L,), -1, device=dev, dtype=torch.long)
        cur_idx = step1
        eff_dp = torch.zeros(L, device=dev, dtype=torch.long)
        for lag in range(1, max_c):
            if L > 0:
                valid = cur_idx >= 0
                safe_idx = cur_idx.clamp_min(0)
                sh = torch.where(valid, c_pos.index_select(0, safe_idx), z_long)
                eff_dp = eff_dp + valid.long()
                cur_idx = torch.where(valid, step1.index_select(0, safe_idx), neg_one)
            else:
                sh = z_long
            u = u * 1000003 + sh
            if (lag + 1) in _CANON_SET:
                canon_hashes.append(u)

        ids_pos = ids.long() + 1
        exact_hashes = []
        ue = ids_pos
        if 1 in _EXACT_SET:
            exact_hashes.append(ue)
        max_e = EXACT_ORDERS[-1]
        for lag in range(1, max_e):
            if lag < L:
                sh = torch.where(doc_pos >= lag, F.pad(ids_pos[:-lag], (lag, 0)), z_long)
            else:
                sh = z_long
            ue = ue * 1000033 + sh
            if (lag + 1) in _EXACT_SET:
                exact_hashes.append(ue)

        return keys, canon_hashes, exact_hashes, self.emissions[:, ids], doc_id, doc_pos, eff_dp, step1

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, canon_hashes, exact_hashes, emissions, doc_id, doc_pos, eff_dp, step1 = state
        B = int(pos.numel())
        L = int(ids.numel())
        dev = ids.device

        prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else False
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            hq = self.in_norm(h[pos])
            u = self.controls[0](hq)
            f = self.controls[-1](F.silu(u))

            qp = F.normalize(self.query(hq).view(B, self.n_heads, self.head_dim), dim=-1)
            n_c = len(CANON_ORDERS)
            n_e = len(EXACT_ORDERS)
            off_gapped = n_c + n_e
            off_rec = off_gapped + 3
            off_temp = off_rec + 1
            off_emit = off_temp + self.n_heads

            s = None
            for hd in range(self.n_heads):
                temp_h = 12.0 + 8.0 * f[:, off_temp + hd : off_temp + hd + 1].tanh()
                sh = (qp[:, hd] @ keys[:, hd].T) * temp_h
                s = sh if s is None else (s + sh)
            if self.n_heads > 1:
                s = s * (1.0 / float(self.n_heads))

            j = torch.arange(L, device=dev, dtype=torch.long)
            lag = pos[:, None] - j[None, :]
            valid_doc = (doc_id[pos, None] == doc_id[None, :]) & (lag >= 0)
            q_dp = doc_pos[pos, None]
            j_dp = doc_pos[None, :]
            q_edp = eff_dp[pos, None]
            edp_p1 = F.pad(eff_dp[:-1], (1, 0)) if L >= 1 else eff_dp
            j_edp_p1 = edp_p1[None, :]

            for i, (n, hx) in enumerate(zip(CANON_ORDERS, canon_hashes)):
                hx_p1 = F.pad(hx[:-1], (1, 0)) if L >= 1 else hx
                same = (hx[pos, None] == hx_p1[None, :]) & valid_doc & (j_dp >= 1) & (j_edp_p1 >= n - 1) & (q_edp >= n - 1)
                s = s + f[:, i : i + 1] * same

            for i, (n, hxe) in enumerate(zip(EXACT_ORDERS, exact_hashes)):
                hxe_p1 = F.pad(hxe[:-1], (1, 0)) if L >= 1 else hxe
                same_e = (hxe[pos, None] == hxe_p1[None, :]) & valid_doc & (j_dp >= n) & (q_dp >= n - 1)
                s = s + f[:, n_c + i : n_c + i + 1] * same_e

            hx2 = canon_hashes[1]
            if L >= 3:
                hx2_p1 = F.pad(hx2[:-1], (1, 0))
                prev2_idx = torch.where(j >= 1, F.pad(step1[:-1], (1, 0)), torch.full_like(j, -1))
                valid_p2 = prev2_idx >= 0
                hx2_p2 = torch.where(valid_p2, hx2.index_select(0, prev2_idx.clamp_min(0)), torch.zeros_like(hx2))
                edp_p2 = torch.where(valid_p2, eff_dp.index_select(0, prev2_idx.clamp_min(0)), torch.zeros_like(eff_dp))
                q_prev = step1.index_select(0, pos)
                valid_qp1 = q_prev >= 0
                hx2_q_p1 = torch.where(valid_qp1, hx2.index_select(0, q_prev.clamp_min(0)), torch.zeros_like(pos))
                edp_q_p1 = torch.where(valid_qp1, eff_dp.index_select(0, q_prev.clamp_min(0)), torch.zeros_like(pos))

                same_sub = (
                    (hx2_q_p1[:, None] == hx2_p2[None, :])
                    & valid_doc
                    & valid_qp1[:, None]
                    & valid_p2[None, :]
                    & (edp_p2[None, :] >= 1)
                    & (edp_q_p1[:, None] >= 1)
                )
                same_ins = (
                    (hx2_q_p1[:, None] == hx2_p1[None, :])
                    & valid_doc
                    & valid_qp1[:, None]
                    & (j_dp >= 1)
                    & (j_edp_p1 >= 1)
                    & (edp_q_p1[:, None] >= 1)
                )
                same_del = (
                    (hx2[pos, None] == hx2_p2[None, :])
                    & valid_doc
                    & valid_p2[None, :]
                    & (edp_p2[None, :] >= 1)
                    & (q_edp >= 1)
                )
                s = (
                    s
                    + f[:, off_gapped : off_gapped + 1] * same_sub
                    + f[:, off_gapped + 1 : off_gapped + 2] * same_ins
                    + f[:, off_gapped + 2 : off_gapped + 3] * same_del
                )

            s = s - F.softplus(f[:, off_rec : off_rec + 1]) * 0.4 * torch.log1p(lag.clamp_min(0).float())

            lm_lp = F.log_softmax(lm.float(), dim=-1)
            lm_top = lm_lp.amax(1, keepdim=True)
            lm_ent = -(lm_lp.exp() * lm_lp).sum(1, keepdim=True)
            features = [F.silu(u), lm_top, lm_ent]
            experts = []
            inv_mask = ~valid_doc
            for i in range(self.n_emit):
                emit = emissions[i]
                lm_emit = lm_lp[:, emit]
                sim = s + torch.sigmoid(f[:, off_emit + i : off_emit + i + 1]) * lm_emit
                sim = sim.masked_fill(inv_mask, -1e5)
                w = sim.softmax(-1)
                peak = sim.amax(1, keepdim=True)
                peak_log = peak - sim.logsumexp(1, keepdim=True)
                votes_full = torch.zeros_like(lm_lp).scatter_add(1, emit.expand(B, -1), w)
                modal_p = votes_full.amax(1, keepdim=True)
                agree = (modal_p - peak_log.exp()).clamp_min(0.0)
                features.extend(
                    [
                        peak_log,
                        peak * 0.1,
                        (w * lm_emit).sum(1, keepdim=True),
                        modal_p.clamp_min(1e-12).log(),
                        agree,
                    ]
                )
                if target is None:
                    votes = votes_full
                else:
                    votes = votes_full.gather(1, target[:, None])[:, 0]
                experts.append(votes)

            gates = self.mix(torch.cat(features, dim=1)).softmax(1)
            if target is None:
                c = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
                return torch.logaddexp(lm_lp + gates[:, :1].clamp_min(1e-15).log(), c.clamp_min(1e-38).log())
            base = lm_lp.gather(1, target[:, None])[:, 0]
            c_tgt = sum(gates[:, i + 1] * v for i, v in enumerate(experts))
            lp_mix = torch.logaddexp(base + gates[:, 0].clamp_min(1e-15).log(), c_tgt.clamp_min(1e-38).log())
            return -lp_mix, -base
        finally:
            if dev.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int, eos: int = -1) -> torch.Tensor:
    if enter is None or enter < 0 or ids.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end_mask = (ids == leave) if (leave is not None and leave >= 0) else torch.zeros_like(ids, dtype=torch.bool)
    if eot is not None and eot >= 0:
        end_mask = end_mask | (ids == eot)
    if eos is not None and eos >= 0:
        end_mask = end_mask | (ids == eos)
    end = torch.where(end_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end, as_tuple=False).flatten()
