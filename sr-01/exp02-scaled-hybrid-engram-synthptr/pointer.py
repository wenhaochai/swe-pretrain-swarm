"""Coalesced multi-horizon 5-emission causal session pointer over unseen-repo hidden states."""
import json
import re
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

NH, HD, NE, Q_CHUNK = 3, 128, 5, 1024
_RE_GUTTER_BYTES = re.compile(rb"^\n {0,8}[0-9]{1,7}\t$")


def tables(tok, canon):
    """Builds transducer lookup tables strictly from `tok`'s vocabulary (`0` corpus fitting):
      - `canon_t` (`[V]` long): canonical token id
      - `em_t` (`[5, V]` long): (raw, single_esc, unesc, quote_flip, double_esc)
      - `gutter_t` (`[V]` bool): True iff token is a `cat -n` line-number gutter (`\n    43\t`)
      - `nl_indent_t` (`[V]` long): for pure space/tab indent `b_seq`, `id(b'\n' + b_seq)` else `-1`
    """
    v = len(canon)
    by = {}
    specials = set(tok.special_tokens.values()) if hasattr(tok, "special_tokens") else set()
    for i in range(v):
        if i not in specials and tok.pb[i]:
            by.setdefault(tok.pb[i], i)

    esc = list(range(v))
    unesc = list(range(v))
    flip = list(range(v))
    desc = list(range(v))
    gutter = np.zeros(v, dtype=bool)
    nl_indent = np.full(v, -1, dtype=np.int64)

    for i in range(v):
        if i in specials:
            continue
        raw = tok.pb[i]
        if not raw:
            continue
        if _RE_GUTTER_BYTES.match(raw) is not None:
            gutter[i] = True
        elif all(ch in (32, 9) for ch in raw):
            comb = by.get(b"\n" + raw, -1)
            if 0 <= comb < v and comb not in specials:
                nl_indent[i] = int(comb)
        try:
            s = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        e1_str = json.dumps(s, ensure_ascii=False)[1:-1]
        e1 = e1_str.encode("utf-8")
        j = by.get(e1)
        if j is not None and j != i:
            esc[i] = j
            if unesc[j] == j:
                unesc[j] = i
        e2 = json.dumps(e1_str, ensure_ascii=False)[1:-1].encode("utf-8")
        j2 = by.get(e2)
        if j2 is not None and j2 != i:
            desc[i] = j2
        f = raw.translate(bytes.maketrans(b"'\"", b"\"'"))
        if f in by:
            flip[i] = by[f]

    return (
        torch.as_tensor(canon, dtype=torch.long),
        torch.tensor([list(range(v)), esc, unesc, flip, desc], dtype=torch.long),
        torch.from_numpy(gutter),
        torch.from_numpy(nl_indent),
    )


def call_positions(ids, tok, eos_id: int = 32758):
    """Strictly causal `<tool_call>` query positions (`ids[q]` already observed; predicts `ids[q+1]`)."""
    open_id = tok.special_tokens["<tool_call>"]
    close_id = tok.special_tokens["</tool_call>"]
    out = []
    inside = False
    arr = ids.tolist() if hasattr(ids, "tolist") else list(ids)
    limit = max(0, len(arr) - 1)
    for i in range(limit):
        t = int(arr[i])
        if t == eos_id:
            inside = False
            continue
        if t == open_id:
            inside = True
        elif t == close_id:
            inside = False
        if inside:
            out.append(i)
    return out


class SessionPointer(nn.Module):
    """3-Head document-isolated session pointer with causal `[cat -n gutter, indent]` coalescing
    and 4-horizon delayed prefix keys `(1, 2, 8, 24)` (`O(Q_chunk * T)` bounded VRAM).
    """

    def __init__(self, hidden: int):
        super().__init__()
        self.hidden = int(hidden)
        self.norm = nn.RMSNorm(hidden)
        self.q_proj = nn.Linear(hidden, NH * HD, bias=False)
        self.k_proj = nn.Linear(4 * hidden, NH * HD, bias=False)
        self.scale = nn.Parameter(torch.full((NH,), 1.0 / (HD ** 0.5)))
        self.mix = nn.Sequential(
            nn.Linear(2 * NH + 2 + 2 * NH * NE, 48),
            nn.SiLU(),
            nn.Linear(48, 1 + NH * NE),
        )
        nn.init.zeros_(self.mix[-1].weight)
        with torch.no_grad():
            self.mix[-1].bias.fill_(-2.2)
            self.mix[-1].bias[0] = 2.0

    def forward(self, h: torch.Tensor, ids: torch.Tensor, lm: torch.Tensor, tbl, qp=None, eos_id: int = 32758):
        T = int(ids.numel())
        if T == 0:
            return lm
        if qp is None:
            qp = torch.arange(T, device=h.device, dtype=torch.long)
        elif not torch.is_tensor(qp):
            qp = torch.as_tensor(qp, dtype=torch.long, device=h.device)
        if qp.numel() == 0:
            return lm

        _, em, gutter_t, nl_indent_t = tbl
        dev = h.device
        idx = torch.arange(T, device=dev, dtype=torch.long)

        # Strictly causal document boundaries (`starts[t]` depends only on `ids[t - 1] == eos_id`)
        starts = torch.zeros(T, dtype=torch.bool, device=dev)
        starts[0] = True
        if T > 1:
            starts[1:] = ids[:-1] == int(eos_id)
        pos_starts = torch.nonzero(starts).reshape(-1)
        seg_id = torch.cumsum(starts.to(torch.long), dim=0) - 1
        seg_start = pos_starts.index_select(0, seg_id)
        doc_pos = idx - seg_start

        # Causal `[cat -n gutter, indent]` coalescing on source tokens `t <= qp`:
        # depends ONLY on `ids[t - 1]` and `ids[t]` within the same document (`0` lookahead!).
        prev1 = (idx - 1).clamp(min=0)
        coal = (doc_pos >= 1) & gutter_t.index_select(0, ids.index_select(0, prev1)) & (nl_indent_t.index_select(0, ids) >= 0)
        eff_ids = torch.where(coal, nl_indent_t.index_select(0, ids).clamp(min=0), ids)
        extra_shift = coal.to(torch.long)  # skip synthetic gutter token at t - 1 when coalesced

        x = self.norm(h.float())
        q_all = F.normalize(self.q_proj(x.index_select(0, qp)).view(-1, NH, HD), dim=-1)

        lag_feats = []
        for lag in (1, 2, 8, 24):
            eff_lag = lag + extra_shift
            src_idx = (idx - eff_lag).clamp(min=seg_start)
            valid_lag = (doc_pos >= eff_lag).to(x.dtype).unsqueeze(-1)
            lag_feats.append(x.index_select(0, src_idx) * valid_lag)
        k_all = F.normalize(self.k_proj(torch.cat(lag_feats, dim=-1)).view(T, NH, HD), dim=-1)

        cand = em[:, eff_ids]  # [NE, T]
        v_vocab = lm.size(-1)
        scale_h = self.scale[:, None, None] * 12.0

        # Chunk over `qp` (`Q_CHUNK = 2048`) so peak pointer buffer is < 800 MB even on 32K-long tool calls
        out = lm
        if out.requires_grad:
            out = out.clone()
        else:
            out = out.clone()

        for q0 in range(0, int(qp.numel()), Q_CHUNK):
            qp_c = qp[q0:q0 + Q_CHUNK]
            q_c = q_all[q0:q0 + Q_CHUNK]
            qc_len = int(qp_c.numel())

            att = torch.einsum("qhd,khd->hqk", q_c, k_all) * scale_h
            invalid = (idx[None, :] > qp_c[:, None]) | (seg_id[None, :] != seg_id.index_select(0, qp_c)[:, None])
            att = att.masked_fill(invalid.unsqueeze(0), -1e9)
            probs = att.softmax(dim=-1)  # [NH, qc_len, T]

            ptr_ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1).transpose(0, 1) / 8.0
            ptr_max = probs.amax(dim=-1).transpose(0, 1)

            base = F.log_softmax(lm.index_select(0, qp_c).float(), dim=-1)
            p_lm = base.exp()
            lm_ent = -(p_lm * base).sum(dim=-1, keepdim=True) / 8.0
            lm_top = p_lm.amax(dim=-1, keepdim=True)

            copy = probs.new_zeros((NH * NE, qc_len, v_vocab))
            for e in range(NE):
                idx_e = cand[e].view(1, 1, T).expand(NH, qc_len, T)
                copy[e * NH:(e + 1) * NH].scatter_add_(2, idx_e, probs)
            copy_qev = copy.permute(1, 0, 2)
            lm_pair = torch.stack([base.clamp(min=-20.0) * 0.125, p_lm], dim=-1)
            agree = torch.bmm(copy_qev.detach(), lm_pair).reshape(qc_len, 2 * NH * NE)

            gates = F.log_softmax(self.mix(torch.cat([ptr_ent, ptr_max, lm_ent, lm_top, agree], dim=-1)), dim=-1)
            dist_v = gates[:, :1] + base
            copy_lp = copy_qev.clamp_min(1e-12).log() + gates[:, 1:, None]
            out[qp_c] = torch.logsumexp(torch.cat([dist_v[:, None, :], copy_lp], dim=1), dim=1).to(out.dtype)

        return out
