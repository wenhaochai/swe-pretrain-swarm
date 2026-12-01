"""Multi-Scale Dual-Depth SessionPointer (`MultiScaleSessionPointer`):
Sparse-query intra-document copy head conditioned on U-Net midpoint lexical states (`h_mid`)
and final predictive states (`h_final`) (single trunk or multi-member ensemble), combining:
  - Vectorized 0-lookahead GPU split-gutter compaction inside `<tool_response>` (`L_g in {2,3,4,5}`)
  - 7 canonicalized prefix orders (1, 2, 3, 4, 6, 10, 16) + 2 gapped 1-skip canonical orders + 3 exact orders (1, 2, 4)
  - 6 deterministic transduction channels (`raw`, `esc_exact`, `esc_canon`, `unesc`, `flip`, `double_esc`)
  - Strict document-boundary isolation (`eos_id`) & exact prefix causality (`max_diff == 0.0`).
"""
import re
import torch
from torch import nn
import torch.nn.functional as F

CANON_ORDERS = (1, 2, 3, 4, 6, 10, 16)
SKIP_ORDERS = ((0, 2), (0, 1, 3))
EXACT_ORDERS = (1, 2, 4)
MAX_CHAIN_DEPTH = 16

_RE_GUT_OPEN_PURE = re.compile(rb"^[\r\n]+$")
_RE_GUT_OPEN_SP = re.compile(rb"^[\r\n]+ +$")
_RE_GUT_OPEN_DG = re.compile(rb"^[\r\n]+ *[0-9]+$")
_RE_LEAD_NL = re.compile(rb"^[\r\n]+")
_RE_GUT_MID_SP = re.compile(rb"^ +$")
_RE_GUT_MID_SP_DG = re.compile(rb"^ +[0-9]+$")
_RE_GUT_MID_DG = re.compile(rb"^[0-9]+$")
_RE_GUT_CLOSE_SP_DG = re.compile(rb"^ +[0-9]+\t$")
_RE_GUT_CLOSE_DG = re.compile(rb"^[0-9]+\t$")


def _json_escape_bytes(src: bytes) -> bytes:
    return (
        src.replace(b"\\", b"\\\\")
        .replace(b'"', b'\\"')
        .replace(b"\n", b"\\n")
        .replace(b"\r", b"\\r")
        .replace(b"\t", b"\\t")
    )


_UNESC = dict(zip(b'\\"nrt', b'\\"\n\r\t'))


def _json_unescape_bytes(src: bytes) -> bytes:
    if b"\\" not in src:
        return src
    out = bytearray()
    i = 0
    n = len(src)
    while i < n:
        b = src[i]
        if b == 92 and i + 1 < n:
            c = src[i + 1]
            if c in _UNESC:
                out.append(_UNESC[c])
                i += 2
                continue
        out.append(b)
        i += 1
    return bytes(out)


def tables(tok, canon=None):
    V = int(getattr(tok, "vocab_size", 0) or tok.get_vocab_size())
    raw = torch.arange(V, dtype=torch.long)
    esc_exact = raw.clone()
    esc_canon = raw.clone()
    unesc = raw.clone()
    flip = raw.clone()
    double_esc = raw.clone()
    if canon is not None:
        keys = torch.as_tensor(canon, dtype=torch.long).clone()
    else:
        keys = raw.clone()

    mr = getattr(tok, "mergeable_ranks", None)
    pb = getattr(tok, "pb", None)
    specials_set = set(getattr(tok, "special_tokens", {}).values())
    if mr is not None and pb is not None:
        for b, i in mr.items():
            if i < 0 or i >= V or i in specials_set or not b:
                continue
            e_raw = _json_escape_bytes(b)
            esc_exact[i] = mr.get(e_raw, i)
            ee_raw = _json_escape_bytes(e_raw)
            double_esc[i] = mr.get(ee_raw, esc_exact[i].item())

            c_id = int(keys[i]) if i < len(keys) else i
            src_c = pb[c_id] if 0 <= c_id < len(pb) else b
            e_can = _json_escape_bytes(src_c)
            esc_canon[i] = mr.get(e_can, esc_exact[i].item())
            ee_can = _json_escape_bytes(e_can)
            if ee_can != e_can and ee_can in mr:
                double_esc[i] = mr[ee_can]

            u_raw = _json_unescape_bytes(b)
            unesc[i] = mr.get(u_raw, i)

            fl = b[1:] if b.startswith(b" ") else (b" " + b)
            flip[i] = mr.get(fl, i)

            # Under PAT_TRUE_SYM, `[\r\n]+` + spaces/digits (`\n   `, `\n  14`) occur ONLY as the opening
            # sub-token `t_open` of split `cat -n` gutters (`[\r\n]+ *\p{N}{1,6}\t`): keep `keys[i] = i`
            # so interior gutter pieces never collide with `\n`, while emitting `\n` -> `\\n` / `\\\\n` at EOL!
            if _RE_GUT_OPEN_SP.match(b) is not None or _RE_GUT_OPEN_DG.match(b) is not None:
                keys[i] = i
                lead_nl = _RE_LEAD_NL.match(b).group(0)
                e_nl = _json_escape_bytes(lead_nl)
                ee_nl = _json_escape_bytes(e_nl)
                esc_canon[i] = mr.get(e_nl, mr.get(b"\\n", esc_exact[i].item()))
                double_esc[i] = mr.get(ee_nl, mr.get(b"\\\\n", esc_canon[i].item()))
            elif src_c.strip():
                keys[i] = mr.get(src_c.strip().lower(), c_id)

    emissions = torch.stack((raw, esc_exact, esc_canon, unesc, flip, double_esc), dim=0)
    return keys, emissions


def gutter_tables(tok):
    """Builds `[4, V]` vocab DFA lookup (`open_nl, open_kind, mid_kind, close_kind`) + `<tool_response>` IDs."""
    V = int(getattr(tok, "vocab_size", 0) or tok.get_vocab_size())
    gut_lut = torch.zeros((4, V), dtype=torch.long)
    gut_lut[0].fill_(-1)

    mr = getattr(tok, "mergeable_ranks", None)
    st = getattr(tok, "special_tokens", {}) or {}
    specials_set = set(st.values())
    if mr is not None:
        nl_default = int(mr.get(b"\n", -1))
        for b, i in mr.items():
            if i < 0 or i >= V or i in specials_set or not b:
                continue
            if _RE_GUT_OPEN_PURE.match(b) is not None:
                gut_lut[0, i] = int(mr.get(b, nl_default))
                gut_lut[1, i] = 1
            elif _RE_GUT_OPEN_SP.match(b) is not None:
                lead_nl = _RE_LEAD_NL.match(b).group(0)
                gut_lut[0, i] = int(mr.get(lead_nl, nl_default))
                gut_lut[1, i] = 2
            elif _RE_GUT_OPEN_DG.match(b) is not None:
                lead_nl = _RE_LEAD_NL.match(b).group(0)
                gut_lut[0, i] = int(mr.get(lead_nl, nl_default))
                gut_lut[1, i] = 3
            elif _RE_GUT_MID_SP.match(b) is not None:
                gut_lut[2, i] = 1
            elif _RE_GUT_MID_SP_DG.match(b) is not None:
                gut_lut[2, i] = 2
            elif _RE_GUT_MID_DG.match(b) is not None:
                gut_lut[2, i] = 3
            elif b == b"\t":
                gut_lut[3, i] = 1
            elif _RE_GUT_CLOSE_SP_DG.match(b) is not None:
                gut_lut[3, i] = 2
            elif _RE_GUT_CLOSE_DG.match(b) is not None:
                gut_lut[3, i] = 3

    resp_ids = torch.tensor(
        [
            int(st.get("<tool_response>", -2)),
            int(st.get("</tool_response>", -2)),
            int(st.get("<|eot_id|>", -2)),
        ],
        dtype=torch.long,
    )
    return gut_lut, resp_ids


def _in_span_mask(ids: torch.Tensor, enter: int, leave: int, eot: int, doc_start_pos: torch.Tensor) -> torch.Tensor:
    """Strictly causal `[T]` boolean mask for tokens inside `<tool_response> ... </tool_response>` within same doc."""
    T = int(ids.numel())
    if enter < 0 or T == 0:
        return torch.zeros(T, dtype=torch.bool, device=ids.device)
    idx = torch.arange(1, T + 1, device=ids.device, dtype=torch.long)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end_m = ids == leave if leave >= 0 else torch.zeros(T, dtype=torch.bool, device=ids.device)
    if eot >= 0:
        end_m = end_m | (ids == eot)
    # Also reset at document start (`doc_start_pos + 1` in 1-based indexing) so unclosed spans never cross `<eos>`.
    end = torch.maximum(torch.where(end_m, idx, 0).cummax(0).values, doc_start_pos)
    return start > end


def _compact_split_gutters(
    ids: torch.Tensor,
    base_canon: torch.Tensor,
    gut_lut: torch.Tensor,
    resp_ids: torch.Tensor,
    doc_start_pos: torch.Tensor,
    pos_in_seg: torch.Tensor,
):
    """Vectorized 0-lookahead GPU split-gutter compaction (`L_g in {2, 3, 4, 5}`).
    At the closing token `t` of any split `cat -n` gutter `[t-(L_g-1) .. t]` inside `<tool_response>`,
    sets `eff_canon[t] = nl_id` and `chain_prev[t] = t - L_g` using ONLY `ids[<= t]` (`0.0` causal diff).
    """
    T = int(ids.numel())
    dev = ids.device
    eff_canon = base_canon[ids]
    if T == 0:
        return eff_canon, torch.zeros(0, dtype=torch.long, device=dev)

    chain_prev = torch.arange(T, device=dev, dtype=torch.long) - 1
    r_enter = int(resp_ids[0].item())
    if T < 2 or r_enter < 0:
        return eff_canon, chain_prev

    in_resp = _in_span_mask(ids, r_enter, int(resp_ids[1].item()), int(resp_ids[2].item()), doc_start_pos)
    open_nl = gut_lut[0, ids]
    open_k = gut_lut[1, ids]
    mid_k = gut_lut[2, ids]
    close_k = gut_lut[3, ids]

    z_int = torch.zeros(1, dtype=torch.long, device=dev)
    one_int = torch.ones(1, dtype=torch.long, device=dev)
    two_int = torch.full((1,), 2, dtype=torch.long, device=dev)

    for L_g in (2, 3, 4, 5):
        if T < L_g:
            break
        span = T - (L_g - 1)
        o = open_k[:span]
        # DFA state: 0 = dead, 1 = seen newline/spaces (no digit yet), 2 = seen >=1 digit
        st = torch.where(o == 3, two_int, torch.where((o == 1) | (o == 2), one_int, z_int))
        for m in range(1, L_g - 1):
            mk = mid_k[m : m + span]
            to_1 = (st == 1) & (mk == 1)
            to_2 = ((st == 1) & ((mk == 2) | (mk == 3))) | ((st == 2) & (mk == 3))
            st = torch.where(to_1, one_int, torch.where(to_2, two_int, z_int))
        ck = close_k[L_g - 1 :]
        nl_tok = open_nl[:span]
        matched = (
            (((st == 1) & ((ck == 2) | (ck == 3))) | ((st == 2) & ((ck == 1) | (ck == 3))))
            & (nl_tok >= 0)
            & in_resp[L_g - 1 :]
            & (pos_in_seg[L_g - 1 :] >= (L_g - 1))
        )
        eff_canon_tail = torch.where(matched, nl_tok, eff_canon[L_g - 1 :])
        eff_canon = torch.cat((eff_canon[: L_g - 1], eff_canon_tail), dim=0)
        jump_prev = torch.arange(L_g - 1, T, device=dev, dtype=torch.long) - L_g
        chain_prev_tail = torch.where(matched, jump_prev, chain_prev[L_g - 1 :])
        chain_prev = torch.cat((chain_prev[: L_g - 1], chain_prev_tail), dim=0)

    return eff_canon, chain_prev


def _chained_canon_hashes(
    eff_canon: torch.Tensor,
    chain_prev: torch.Tensor,
    doc_start_pos: torch.Tensor,
    canon_orders=CANON_ORDERS,
    skip_orders=SKIP_ORDERS,
):
    """Computes strictly causal intra-doc rolling & skip-gram hashes along `chain_prev` (`0` cross-doc bleed)."""
    T = int(eff_canon.numel())
    dev = eff_canon.device
    if T == 0:
        z = torch.zeros(0, dtype=torch.int64, device=dev)
        return [z for _ in canon_orders], [z for _ in skip_orders], z

    cur = torch.arange(T, device=dev, dtype=torch.long)
    v0 = eff_canon.to(torch.int64) + 1
    z64 = torch.zeros_like(v0)
    v_steps = [v0]
    chain_len = torch.ones(T, dtype=torch.long, device=dev)
    alive = torch.ones(T, dtype=torch.bool, device=dev)

    for _ in range(1, MAX_CHAIN_DEPTH):
        prv = chain_prev[cur]
        alive = alive & (prv >= doc_start_pos)
        cur = prv.clamp_min(0)
        v_steps.append(torch.where(alive, eff_canon[cur].to(torch.int64) + 1, z64))
        chain_len = chain_len + alive.to(torch.long)

    # Rolling contiguous hashes u_1 .. u_16
    u = v_steps[0]
    rolling = {1: u}
    max_ord = max(canon_orders)
    for k in range(2, max_ord + 1):
        u = u * 1000003 + v_steps[k - 1]
        if k in canon_orders:
            rolling[k] = u
    c_hashes = [rolling[n] for n in canon_orders]

    s_hashes = []
    for tup in skip_orders:
        hs = v_steps[tup[0]]
        for step_idx in tup[1:]:
            hs = hs * 1000003 + v_steps[step_idx]
        s_hashes.append(hs)

    return c_hashes, s_hashes, chain_len


def _prefix_hashes(seq_ids: torch.Tensor, orders, pos_in_seg: torch.Tensor):
    """Strictly causal intra-segment rolling polynomial hashes (`0` wraparound, `0` cross-doc bleed)."""
    T = int(seq_ids.numel())
    c = seq_ids.to(torch.int64)
    out = []
    for n in orders:
        u = c + 1
        for lag in range(1, n):
            if lag < T:
                prev = F.pad(c[:-lag], (lag, 0))
                same_seg = pos_in_seg >= lag
                u = u * 1000003 + torch.where(same_seg, prev + 1, torch.zeros_like(u))
            else:
                u = u * 1000003
        out.append(u)
    return out


class MultiScaleSessionPointer(nn.Module):
    N_CHANNELS = 6

    def __init__(
        self,
        d,
        canon: torch.Tensor,
        emissions: torch.Tensor,
        d_ptr: int = 128,
        dropout: float = 0.10,
        gut_lut: torch.Tensor = None,
        resp_ids: torch.Tensor = None,
    ):
        super().__init__()
        if isinstance(d, (tuple, list)):
            self.member_dims = tuple(int(x) for x in d)
        else:
            self.member_dims = (int(d),)
        self.d = int(self.member_dims[0])
        self.in_dim = 2 * sum(self.member_dims)
        self.d_ptr = int(d_ptr)
        self.drop_p = float(dropout)

        V = int(canon.numel())
        if emissions.shape[0] < self.N_CHANNELS:
            pad_rows = emissions[1:2].expand(self.N_CHANNELS - int(emissions.shape[0]), -1)
            emissions = torch.cat((emissions, pad_rows), dim=0)
        self.register_buffer("canon", canon.to(torch.long))
        self.register_buffer("emissions", emissions[: self.N_CHANNELS].to(torch.long))

        if gut_lut is None:
            gut_lut = torch.zeros((4, V), dtype=torch.long)
            gut_lut[0].fill_(-1)
        if resp_ids is None:
            resp_ids = torch.full((3,), -2, dtype=torch.long)
        self.register_buffer("gut_lut", gut_lut.to(torch.long))
        self.register_buffer("resp_ids", resp_ids.to(torch.long))

        self.key = nn.Linear(self.in_dim, self.d_ptr, bias=False)
        self.valkey = nn.Linear(self.in_dim, self.d_ptr, bias=False)
        self.query = nn.Linear(self.in_dim, self.d_ptr, bias=False)

        n_c = len(CANON_ORDERS)
        n_s = len(SKIP_ORDERS)
        n_e = len(EXACT_ORDERS)
        self._idx_recency = n_c + n_s + n_e          # 12
        self._idx_temp = self._idx_recency + 1       # 13
        self._idx_ch0 = self._idx_temp + 1           # 14
        n_ctrl = self._idx_ch0 + self.N_CHANNELS     # 20

        self.controls = nn.Sequential(
            nn.Linear(self.in_dim, self.d_ptr),
            nn.SiLU(),
            nn.Linear(self.d_ptr, n_ctrl),
        )
        n_feat = self.d_ptr + 2 + self.N_CHANNELS + 3
        self.mix = nn.Sequential(
            nn.Linear(n_feat, 64),
            nn.SiLU(),
            nn.Linear(64, 1 + self.N_CHANNELS),
        )

        nn.init.zeros_(self.controls[-1].weight)
        ctrl_bias = torch.tensor(
            [1.8, 1.4, 1.0, 1.0, 1.0, 1.0, 1.2,      # 7 canonical prefix orders (1,2,3,4,6,10,16)
             0.35, 0.35,                             # 2 gapped 1-skip canonical orders ((0,2), (0,1,3))
             0.5, 0.5, 0.6,                          # 3 exact prefix orders (1,2,4)
             0.2,                                    # log-lag recency slope
             0.0,                                    # semantic cosine temperature
             0.0, 0.0, 0.0, 0.0, 0.0, 0.0],          # 6 channel LM-prior gates
            dtype=torch.float32,
        )
        self.controls[-1].bias.data.copy_(ctrl_bias)

        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(
            torch.tensor([2.2, 0.0, -0.8, -0.8, -1.8, -2.0, -2.4], dtype=torch.float32)
        )

    def fuse_member_states(self, h_final, h_mid=None) -> torch.Tensor:
        """Per-member RMSNorm + concat (`[hf_0, hm_0, hf_1, hm_1, ...]`), or pass-through if pre-fused."""
        if torch.is_tensor(h_final) and h_mid is None and h_final.shape[-1] == self.in_dim:
            return h_final.float()
        if len(self.member_dims) == 1:
            hf_list = h_final if isinstance(h_final, (tuple, list)) else (h_final,)
            hm_list = h_mid if isinstance(h_mid, (tuple, list)) else ((h_mid,) if h_mid is not None else (None,))
        else:
            hf_list = h_final
            hm_list = h_mid if h_mid is not None else [None] * len(self.member_dims)
        parts = []
        for dm, hf_m, hm_m in zip(self.member_dims, hf_list, hm_list):
            nf = F.rms_norm(hf_m.float(), (dm,), eps=1e-5)
            nm = nf if hm_m is None else F.rms_norm(hm_m.float(), (dm,), eps=1e-5)
            parts.append(nf)
            parts.append(nm)
        return torch.cat(parts, dim=-1)

    def prepare(self, ids: torch.Tensor, h_final, h_mid=None, eos_id: int = -1):
        T = int(ids.numel())
        dev = ids.device
        h_cat = self.fuse_member_states(h_final, h_mid)
        out_dtype = h_final.dtype if torch.is_tensor(h_final) else h_final[0].dtype
        if self.training and self.drop_p > 0.0:
            h_cat = F.dropout(h_cat, p=self.drop_p, training=True)

        doc_start = torch.zeros(T, dtype=torch.bool, device=dev)
        if T > 0:
            doc_start[0] = True
        if T > 1 and eos_id >= 0:
            doc_start[1:] = ids[:-1] == int(eos_id)

        seg_id = torch.cumsum(doc_start.to(torch.long), dim=0) - 1 if T > 0 else torch.zeros(0, dtype=torch.long, device=dev)
        pos_starts = torch.nonzero(doc_start).reshape(-1)
        doc_start_pos = pos_starts[seg_id] if T > 0 else seg_id
        pos_in_seg = torch.arange(T, dtype=torch.long, device=dev) - doc_start_pos if T > 0 else seg_id

        prev_k = F.pad(self.key(h_cat)[:-1], (0, 0, 1, 0)) if T > 0 else self.key(h_cat)
        if T > 0:
            prev_k = torch.where(doc_start[:, None], torch.zeros_like(prev_k), prev_k)
        z = F.normalize(self.valkey(h_cat) + prev_k, dim=-1).to(out_dtype)

        eff_canon, chain_prev = _compact_split_gutters(
            ids, self.canon, self.gut_lut, self.resp_ids, doc_start_pos, pos_in_seg
        )
        c_hashes, s_hashes, chain_len = _chained_canon_hashes(eff_canon, chain_prev, doc_start_pos)
        prev_clen = torch.where(doc_start, torch.zeros_like(chain_len), F.pad(chain_len[:-1], (1, 0))) if T > 0 else chain_len
        e_hashes = _prefix_hashes(ids, EXACT_ORDERS, pos_in_seg)
        emit_seq = self.emissions[:, ids]
        return z, h_cat, c_hashes, s_hashes, e_hashes, emit_seq, seg_id, pos_in_seg, chain_len, prev_clen

    def forward(self, ids: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target: torch.Tensor = None):
        keys, h_cat, c_hashes, s_hashes, e_hashes, emissions, seg_id, pos_in_seg, chain_len, prev_clen = state
        T = int(ids.numel())
        hq = h_cat.index_select(0, pos)
        u_hid = F.silu(self.controls[0](hq))
        f = self.controls[-1](u_hid)

        qp = F.normalize(self.query(hq), dim=-1)
        i_temp = self._idx_temp
        temp = 14.0 + 8.0 * f[:, i_temp : i_temp + 1].tanh()
        s = (qp @ keys.float().t()) * temp

        j = torch.arange(T, device=ids.device, dtype=torch.long)
        lag = pos[:, None] - j[None, :]
        same_doc = seg_id.index_select(0, pos)[:, None] == seg_id[None, :]
        valid_mask = (lag >= 0) & same_doc

        clen_q = chain_len.index_select(0, pos)[:, None]
        clen_j = prev_clen[None, :]

        n_c = len(CANON_ORDERS)
        for idx_o, (n, hx) in enumerate(zip(CANON_ORDERS, c_hashes)):
            prev_hx = F.pad(hx[:-1], (1, 0)) if T > 0 else hx
            same = (hx.index_select(0, pos)[:, None] == prev_hx[None, :]) & (clen_j >= n) & (clen_q >= n) & same_doc
            s = s + f[:, idx_o : idx_o + 1] * same

        n_s = len(SKIP_ORDERS)
        for idx_s, (tup, hx) in enumerate(zip(SKIP_ORDERS, s_hashes)):
            c_idx = n_c + idx_s
            req_len = tup[-1] + 1
            prev_hx = F.pad(hx[:-1], (1, 0)) if T > 0 else hx
            same = (hx.index_select(0, pos)[:, None] == prev_hx[None, :]) & (clen_j >= req_len) & (clen_q >= req_len) & same_doc
            s = s + f[:, c_idx : c_idx + 1] * same

        pos_seg_q = pos_in_seg.index_select(0, pos)[:, None]
        pos_seg_j = pos_in_seg[None, :]
        for idx_e, (n, hx) in enumerate(zip(EXACT_ORDERS, e_hashes)):
            c_idx = n_c + n_s + idx_e
            prev_hx = F.pad(hx[:-1], (1, 0)) if T > 0 else hx
            same = (hx.index_select(0, pos)[:, None] == prev_hx[None, :]) & (pos_seg_j >= n) & (pos_seg_q >= n - 1) & same_doc
            s = s + f[:, c_idx : c_idx + 1] * same

        i_rec = self._idx_recency
        s = s - F.softplus(f[:, i_rec : i_rec + 1]) * 0.4 * torch.log1p(lag.clamp_min(0).float())

        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(dim=1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(dim=1, keepdim=True)
        features = [u_hid, lm_top, lm_ent]
        experts = []

        i_ch0 = self._idx_ch0
        for ch in range(self.N_CHANNELS):
            emit = emissions[ch]
            lm_emit = lm[:, emit]
            sim = s + torch.sigmoid(f[:, i_ch0 + ch : i_ch0 + ch + 1]) * lm_emit
            sim = sim.masked_fill(~valid_mask, -1e5)
            w = sim.softmax(dim=-1)
            peak = sim.amax(dim=1, keepdim=True)
            features.append(peak - sim.logsumexp(dim=1, keepdim=True))
            if ch == 0:
                features.append(peak * 0.1)
                features.append((w * lm_emit).sum(dim=1, keepdim=True))
            elif ch == 2:
                features.append((w * lm_emit).sum(dim=1, keepdim=True))

            if target is None:
                votes = torch.zeros_like(lm).scatter_add_(1, emit.expand(len(pos), -1), w)
            else:
                votes = (w * (target[:, None] == emit[None, :])).sum(dim=1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(dim=1)
        if target is None:
            c_prob = sum(gates[:, ch + 1 : ch + 2] * p for ch, p in enumerate(experts))
            return torch.logaddexp(lm + gates[:, :1].clamp_min(1e-15).log(), c_prob.clamp_min(1e-38).log())

        base = lm.gather(1, target[:, None])[:, 0]
        p_mix = gates[:, 0] * base.exp() + sum(gates[:, ch + 1] * v for ch, v in enumerate(experts))
        return -p_mix.clamp_min(1e-36).log(), -base


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int) -> torch.Tensor:
    if enter is None or enter < 0 or ids.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device, dtype=torch.long)
    start = torch.where(ids == int(enter), idx, 0).cummax(0).values
    end_mask = ids == int(leave) if (leave is not None and leave >= 0) else torch.zeros_like(ids, dtype=torch.bool)
    if eot is not None and eot >= 0:
        end_mask = end_mask | (ids == int(eot))
    end = torch.where(end_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
