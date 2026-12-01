"""5-Channel Gutter-Coalescing WFST SessionPointer (`sr-07/exp02`).

Builds-on:
  - `sr-45/scaled-pointer-stack@336b80fc` & `sr-46/synthesis-specialist@6127d3da` (`SessionPointer`)
  - `sr-23/exp01-lazyengram-32k-ugau@e1e4cfc3` (`cat -n` gutter+indent coalescing LUTs)
  - Literature `#d4f966b`: Mohri, Pereira & Riley (2002) WFST input/output transduction; Merity et al. (2017)
    Pointer Sentinel Mixture; Grave et al. (2017) Continuous Cache; Liu et al. (2024) Infini-gram.

Key upgrades over 3-channel `pointer.py`:
  1. Causal `[cat -n gutter, indent] -> '\n' + indent` predecessor-skipping contraction (`pred[j] = j - 2` when
     `coalesced[j]` else `j - 1`), fixing the multi-line rolling-hash & BPE merge boundary break where `<tool_response>`
     tokenizes newline+indent as 2 tokens (`[gutter, '    ']`) while `<tool_args>` JSON merges it into 1 token (`'\\n    '`).
  2. 5 output emission transducers:
       - ch 0: `raw_coal` (`nl_indent` when preceded by `cat -n` gutter, else surface token)
       - ch 1: `esc1_coal` (single RFC-8259 JSON escape, emitting merged `'\\n    '` directly from `[gutter, '    ']`)
       - ch 2: `esc2_coal` (double RFC-8259 bash-in-JSON escape `'\\\\n'`, `'\\\"'` for `execute_bash` `python -c` / CLI)
       - ch 3: `space_flip` (leading-space toggle `' foo' <-> 'foo'`)
       - ch 4: `canon_unesc` (unescaped canonical token when copying from earlier JSON `<tool_call>`s)
  3. 8 multi-scale canonical rolling suffix hashes `(1, 2, 3, 4, 6, 10, 18, 32)` entirely on GPU (`<0.3 ms` at 32K),
     replacing `sr-45`'s ~35s single-threaded Python `rendercopy.py` re-tokenization loop.
"""
import re
import torch
from torch import nn
import torch.nn.functional as F

_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")
WFST_ORDERS = (1, 2, 3, 4, 6, 10, 18, 32)
SR45_ORDERS = (1, 2, 3, 4, 6, 10)


def _rfc8259_escape(b: bytes) -> bytes:
    return (
        b.replace(b"\\", b"\\\\")
        .replace(b'"', b'\\"')
        .replace(b"\n", b"\\n")
        .replace(b"\r", b"\\r")
        .replace(b"\t", b"\\t")
    )


def tables(tok, canon, mode: str = "wfst5"):
    """Build canonical key, causal gutter-coalescing, and 5-channel (or 3-channel baseline) emission tables."""
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc1 = raw.clone()
    esc2 = raw.clone()
    flip = raw.clone()
    unesc = torch.as_tensor(canon, dtype=torch.long).clone()
    if unesc.numel() < V:
        pad = torch.arange(unesc.numel(), V, dtype=torch.long)
        unesc = torch.cat([unesc, pad], dim=0)
    else:
        unesc = unesc[:V].clone()
    keys = unesc.clone()

    gutter_mask = torch.zeros(V, dtype=torch.bool)
    nl_indent_raw = torch.full((V,), -1, dtype=torch.long)

    specials_set = set(getattr(tok, "special_tokens", {}).values())
    mr = getattr(tok, "mergeable_ranks", {})
    pb = getattr(tok, "pb", None)

    if mr and pb is not None:
        for b, i in mr.items():
            ti = int(i)
            if ti < 0 or ti >= V or ti in specials_set:
                continue
            c_id = int(unesc[ti])
            src = pb[c_id] if 0 <= c_id < len(pb) else b
            e1 = _rfc8259_escape(src)
            e1_id = int(mr.get(e1, ti))
            esc1[ti] = e1_id
            e2 = _rfc8259_escape(e1)
            esc2[ti] = int(mr.get(e2, e1_id))
            flip[ti] = int(mr.get(b[1:] if b.startswith(b" ") else (b" " + b), ti))
            if src.strip():
                keys[ti] = int(mr.get(src.strip().lower(), c_id))
            if b:
                if _RE_GUTTER_BYTES.match(b) is not None:
                    gutter_mask[ti] = True
                elif all(ch in (32, 9) for ch in b):
                    comb = mr.get(b"\n" + b, -1)
                    if 0 <= comb < V and comb not in specials_set:
                        nl_indent_raw[ti] = int(comb)

    if mode == "sr45_3ch":
        emissions = torch.stack((raw, esc1, flip), dim=0)
    else:
        emissions = torch.stack((raw, esc1, esc2, flip, unesc), dim=0)
    return keys, gutter_mask, nl_indent_raw, emissions


def build_static_seq_features(
    ids: torch.Tensor,
    eos_id: int,
    keys_lut: torch.Tensor,
    gutter_mask: torch.Tensor,
    nl_indent_raw: torch.Tensor,
    emissions_lut: torch.Tensor,
    coalesce_gutters: bool = True,
    orders=WFST_ORDERS,
):
    """Precompute strictly causal document-masked `(pred, doc_id, q_hashes, ctx_hashes, emissions_seq)` once per window.
    Zero gradient dependencies; safe to cache across multiple pointer sub-batches in `fit_pointer.py`.
    """
    T = int(ids.numel())
    dev = ids.device
    n_ch = int(emissions_lut.shape[0])
    if T == 0:
        empty_i64 = torch.zeros((0,), dtype=torch.long, device=dev)
        return empty_i64, empty_i64, [], torch.zeros((n_ch, 0), dtype=torch.long, device=dev)

    dk = torch.ones((T,), dtype=torch.bool, device=dev)
    dk[0] = False
    if T > 1 and eos_id >= 0:
        dk[1:] = ids[:-1] != int(eos_id)

    doc_id = (~dk).to(torch.long)
    doc_id[0] = 0
    if T > 1:
        doc_id = doc_id.cumsum(0)

    idx = torch.arange(T, dtype=torch.long, device=dev)
    if coalesce_gutters and T > 1:
        prev_is_gut = torch.zeros((T,), dtype=torch.bool, device=dev)
        prev_is_gut[1:] = dk[1:] & gutter_mask.index_select(0, ids[:-1])
        nl_ind = nl_indent_raw.index_select(0, ids)
        coalesced = prev_is_gut & (nl_ind >= 0)

        dk2 = torch.zeros((T,), dtype=torch.bool, device=dev)
        if T > 2:
            dk2[2:] = dk[2:] & dk[1:-1]
        pred = torch.where(
            coalesced,
            torch.where(dk2, idx - 2, -1),
            torch.where(dk, idx - 1, -1),
        )
        eff_tid = torch.where(coalesced, nl_ind, ids)
        emissions_seq = emissions_lut.index_select(1, eff_tid)
        # Keep channel 3 (`space_flip`) anchored to surface token when non-coalesced, or eff_tid
        if n_ch >= 4:
            emissions_seq[3] = emissions_lut[3].index_select(0, ids)
    else:
        pred = torch.where(dk, idx - 1, -1)
        eff_tid = ids
        emissions_seq = emissions_lut.index_select(1, ids)

    c = keys_lut.index_select(0, eff_tid)
    max_ord = max(orders)
    ord_set = set(orders)
    hash_map = {}

    u = c + 1
    ok_len = torch.ones((T,), dtype=torch.bool, device=dev)
    cur_p = pred
    pred_has = pred >= 0
    pred_safe = pred.clamp_min(0)

    if 1 in ord_set:
        ctx_u = torch.where(pred_has, u.index_select(0, pred_safe), torch.zeros_like(u))
        ctx_ok = pred_has & ok_len.index_select(0, pred_safe)
        hash_map[1] = (u, ctx_u, ok_len, ctx_ok)

    for step in range(2, max_ord + 1):
        step_ok = cur_p >= 0
        p_s = cur_p.clamp_min(0)
        c_prev = torch.where(step_ok, c.index_select(0, p_s) + 1, torch.zeros_like(c))
        u = u * 1000003 + c_prev
        ok_len = ok_len & step_ok
        if step in ord_set:
            ctx_u = torch.where(pred_has, u.index_select(0, pred_safe), torch.zeros_like(u))
            ctx_ok = pred_has & ok_len.index_select(0, pred_safe)
            hash_map[step] = (u, ctx_u, ok_len, ctx_ok)
        cur_p = torch.where(step_ok, pred.index_select(0, p_s), -1)

    hashes = [hash_map[n] for n in orders]
    return pred, doc_id, hashes, emissions_seq


class SessionPointer(nn.Module):
    """Sparse `<tool_call>` query copy head over all earlier session tokens, conditioned on adapted LM logits."""

    def __init__(self, d: int, keys_lut, gutter_mask, nl_indent_raw, emissions, mode: str = "wfst5", eos_id: int = -1):
        super().__init__()
        self.mode = str(mode)
        self.eos_id = int(eos_id)
        self.coalesce_gutters = (self.mode != "sr45_3ch")
        self.orders = SR45_ORDERS if self.mode == "sr45_3ch" else WFST_ORDERS
        self.n_orders = len(self.orders)
        self.n_ch = int(emissions.shape[0])

        self.register_buffer("keys_lut", keys_lut.to(torch.long))
        self.register_buffer("gutter_mask", gutter_mask.to(torch.bool))
        self.register_buffer("nl_indent_raw", nl_indent_raw.to(torch.long))
        self.register_buffer("emissions", emissions.to(torch.long))

        self.key = nn.Linear(d, 64, bias=False)
        self.valkey = nn.Linear(d, 64, bias=False)
        self.query = nn.Linear(d, 64, bias=False)

        # Controls layout:
        #   [0 .. n_orders-1]: per-order canonical hash match weights
        #   [n_orders]:        log-lag recency decay
        #   [n_orders + 1]:    dot-product temperature scale
        #   [n_orders + 2 .. n_orders + 1 + n_ch]: per-channel LM semantic prior gates
        n_ctrl = self.n_orders + 2 + self.n_ch
        self.controls = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, n_ctrl))

        # Mix features: 64 (`silu(u)`) + 2 (`lm_top, lm_ent`) + `n_ch` (peak-lse sharpness) + 2 (ch0 raw peak & expected lm)
        n_mix_in = 64 + 2 + self.n_ch + 2
        self.mix = nn.Sequential(nn.Linear(n_mix_in, 48), nn.SiLU(), nn.Linear(48, 1 + self.n_ch))

        nn.init.zeros_(self.controls[-1].weight)
        if self.mode == "sr45_3ch":
            ctrl_init = [2.0, 1.5, 1.0, 1.0, 1.0, 1.0, 0.2, 0.1, 0.0, 0.0, 0.0]
            mix_init = [2.0, 0.0, -1.0, -2.0]
        else:
            ctrl_init = [2.0, 1.5, 1.1, 1.0, 1.0, 1.0, 1.15, 1.25, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0]
            mix_init = [2.0, 0.0, -0.6, -1.8, -1.6, -2.0]
        self.controls[-1].bias.data.copy_(torch.tensor(ctrl_init, dtype=torch.float32))
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor(mix_init, dtype=torch.float32))

    def prepare_static(self, ids: torch.Tensor):
        return build_static_seq_features(
            ids,
            self.eos_id,
            self.keys_lut,
            self.gutter_mask,
            self.nl_indent_raw,
            self.emissions,
            coalesce_gutters=self.coalesce_gutters,
            orders=self.orders,
        )

    def prepare_keys(self, h: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
        orig_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            hf = h.float()
            vk = self.valkey(hf)
            if hf.shape[0] == 0:
                return vk
            kh = self.key(hf)
            has_p = (pred >= 0).unsqueeze(-1)
            p_safe = pred.clamp_min(0)
            z = vk + torch.where(has_p, kh.index_select(0, p_safe), torch.zeros_like(vk))
            return F.normalize(z, dim=-1)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = orig_tf32

    def prepare(self, ids: torch.Tensor, h: torch.Tensor):
        pred, doc_id, hashes, emissions_seq = self.prepare_static(ids)
        keys = self.prepare_keys(h, pred)
        return keys, doc_id, hashes, emissions_seq

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, doc_id, hashes, emissions_seq = state
        if pos.numel() == 0:
            return lm if target is None else (
                torch.zeros((0,), dtype=torch.float32, device=lm.device),
                torch.zeros((0,), dtype=torch.float32, device=lm.device),
            )
        orig_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            hq = h.index_select(0, pos).float()
            u = F.silu(self.controls[0](hq))
            f = self.controls[-1](u)

            L_k = int(pos.max().item()) + 1
            keys_k = keys[:L_k]
            doc_id_k = doc_id[:L_k]
            emissions_k = emissions_seq[:, :L_k]

            n_ord = self.n_orders
            qp = F.normalize(self.query(hq), dim=-1)
            temp = 12.0 + 8.0 * f[:, n_ord + 1 : n_ord + 2].tanh()
            s = (qp @ keys_k.float().T) * temp

            j = torch.arange(L_k, device=ids.device, dtype=torch.long)
            lag = pos[:, None] - j[None, :]
            same_doc = doc_id.index_select(0, pos)[:, None] == doc_id_k[None, :]
            causal_ok = (lag >= 0) & same_doc

            for i, (q_h, ctx_h, q_ok, ctx_ok) in enumerate(hashes):
                same = (
                    (q_h.index_select(0, pos)[:, None] == ctx_h[:L_k][None, :])
                    & q_ok.index_select(0, pos)[:, None]
                    & ctx_ok[:L_k][None, :]
                    & causal_ok
                )
                s = s + f[:, i : i + 1] * same

            s = s - F.softplus(f[:, n_ord : n_ord + 1]) * 0.4 * torch.log1p(lag.clamp_min(0).float())

            lm_logp = F.log_softmax(lm.float(), dim=-1)
            lm_top = lm_logp.amax(1, keepdim=True)
            lm_ent = -(lm_logp.exp() * lm_logp).sum(1, keepdim=True)

            features = [u, lm_top, lm_ent]
            experts = []
            prior_off = n_ord + 2
            for ch in range(self.n_ch):
                emit = emissions_k[ch]
                lm_emit = lm_logp[:, emit]
                sim = s + torch.sigmoid(f[:, prior_off + ch : prior_off + ch + 1]) * lm_emit
                sim = sim.masked_fill(~causal_ok, -1e5)
                w = sim.softmax(-1)
                w = torch.where(causal_ok, w, torch.zeros_like(w))
                peak = sim.amax(1, keepdim=True)
                features.append(peak - sim.logsumexp(1, keepdim=True))
                if ch == 0:
                    features.append(peak * 0.1)
                    features.append((w * lm_emit).sum(1, keepdim=True))
                if target is None:
                    votes = torch.zeros_like(lm_logp).scatter_add_(1, emit.expand(pos.numel(), -1), w)
                else:
                    votes = (w * (target[:, None] == emit[None, :])).sum(1)
                experts.append(votes)

            gates = self.mix(torch.cat(features, dim=1)).softmax(1)
            if target is None:
                copy_prob = sum(gates[:, ch + 1 : ch + 2] * p for ch, p in enumerate(experts))
                return torch.logaddexp(
                    lm_logp + gates[:, :1].clamp_min(1e-15).log(),
                    copy_prob.clamp_min(1e-38).log(),
                )
            base = lm_logp.gather(1, target[:, None])[:, 0]
            p_tot = gates[:, 0] * base.exp() + sum(gates[:, ch + 1] * v for ch, v in enumerate(experts))
            return -p_tot.clamp_min(1e-36).log(), -base
        finally:
            torch.backends.cuda.matmul.allow_tf32 = orig_tf32


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int, eos: int = -1) -> torch.Tensor:
    if enter < 0:
        return torch.zeros((0,), dtype=torch.long, device=ids.device)
    idx = torch.arange(1, ids.numel() + 1, device=ids.device, dtype=torch.long)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    close_mask = (ids == leave) | (ids == eot)
    if eos >= 0:
        close_mask = close_mask | (ids == eos)
    end = torch.where(close_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
