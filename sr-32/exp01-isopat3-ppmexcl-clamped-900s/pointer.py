"""GPU Causal SessionPointer with 4-View Transducer Emissions & Smooth PPM Support Exclusion."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


SUFFIX_ORDERS = (1, 2, 3, 4, 6, 12)


class SessionPointer(nn.Module):
    """Strictly causal in-session neural+suffix copy head with Bell-Cleary-Witten smooth support exclusion.

    Emissions per candidate continuation position `j <= t` (`src = seq[j]`):
      0: `emit0[src]` — canonical raw token (collapses `cat -n` gutters -> `\\n` and JSON escapes -> raw)
      1: `emit1[src]` — RFC-8259 single-escaped JSON token (`\\n` / gutters -> `\\\\n`, `"` -> `\\"`)
      2: `emit2[src]` — RFC-8259 double-escaped bash-in-JSON token (`\\n` / gutters -> `\\\\\\\\n`, `"` -> `\\\\\\"`)
      3: `emit3[src]` — leading-space toggle (`" foo" <-> "foo"`)
    """

    def __init__(
        self,
        d_model: int,
        canon: torch.Tensor,
        emit0: torch.Tensor,
        emit1: torch.Tensor,
        emit2: torch.Tensor,
        emit3: torch.Tensor,
        d_proj: int = 96,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_proj = int(d_proj)
        self.query = nn.Linear(self.d_model, self.d_proj, bias=False)
        self.key = nn.Linear(self.d_model, self.d_proj, bias=False)
        self.valkey = nn.Linear(self.d_model, self.d_proj, bias=False)

        n_ord = len(SUFFIX_ORDERS)
        self.temp = nn.Parameter(torch.tensor(2.3))
        self.recency = nn.Parameter(torch.tensor(-0.08))
        self.suffix_bonus = nn.Parameter(torch.tensor([0.8, 1.6, 2.4, 3.2, 4.2, 5.4], dtype=torch.float32))
        self.gate = nn.Sequential(
            nn.Linear(self.d_model + 7, 64),
            nn.SiLU(),
            nn.Linear(64, 5),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, -2.5)
        with torch.no_grad():
            self.gate[-1].bias[0] = 2.2

        # Smooth PPM Support Exclusion parameters (alpha in (0, 0.95), kappa > 1e-4)
        self.excl_logit = nn.Parameter(torch.tensor(-0.2))
        self.excl_kappa = nn.Parameter(torch.tensor(-3.5))

        self.register_buffer("canon", canon.to(torch.long), persistent=False)
        self.register_buffer("emit0", emit0.to(torch.long), persistent=False)
        self.register_buffer("emit1", emit1.to(torch.long), persistent=False)
        self.register_buffer("emit2", emit2.to(torch.long), persistent=False)
        self.register_buffer("emit3", emit3.to(torch.long), persistent=False)
        self._orders = SUFFIX_ORDERS

    def _build_suffix_hashes(self, seq: torch.Tensor, doc_pos: torch.Tensor):
        """Builds strictly left-padded canonical rolling hashes `[n_ord, T]` with zero future wrap-around."""
        T = int(seq.numel())
        x = self.canon.index_select(0, seq)
        max_ord = SUFFIX_ORDERS[-1]
        h = x + 1
        q_hashes = []
        k_hashes = []
        q_valid = []
        k_valid = []
        ord_idx = 0
        for k in range(1, max_ord + 1):
            if k > 1:
                shifted = F.pad(x[: max(0, T - (k - 1))], (min(T, k - 1), 0), value=0)
                h = h * 1000003 + shifted + 1
            if k == SUFFIX_ORDERS[ord_idx]:
                q_hashes.append(h)
                k_hashes.append(F.pad(h[:-1], (1, 0), value=-1 - ord_idx))
                q_valid.append(doc_pos >= (k - 1))
                k_valid.append(doc_pos >= k)
                ord_idx += 1
        return q_hashes, k_hashes, q_valid, k_valid

    def forward(
        self,
        h: torch.Tensor,
        seq: torch.Tensor,
        base_logits: torch.Tensor,
        doc_pos: torch.Tensor = None,
        q_idx: torch.Tensor = None,
        q_chunk: int = 2048,
    ) -> torch.Tensor:
        """Mixes `base_logits` (`[T, V]` or `[M, V]` when `q_idx` is given) with causal 4-emission pointer copy.

        If `q_idx` is `None` and `base_logits` is on the same device with `requires_grad == False`,
        processes in `q_chunk`-row tiles and returns a `[T, V]` FP32 log-probability tensor.
        """
        T = int(seq.numel())
        V = int(base_logits.shape[-1])
        device = h.device
        if doc_pos is None:
            doc_pos = torch.arange(T, device=device, dtype=torch.long)
        else:
            doc_pos = doc_pos.to(device=device, dtype=torch.long)

        hf = F.rms_norm(h.float(), (self.d_model,))
        prev_key = F.pad(self.key(hf)[:-1], (0, 0, 1, 0)) * (doc_pos > 0).to(torch.float32)[:, None]
        z = F.normalize(self.valkey(hf) + prev_key, dim=-1)
        q_hashes, k_hashes, q_valid, k_valid = self._build_suffix_hashes(seq, doc_pos)

        cand_e0 = self.emit0.index_select(0, seq)
        cand_e1 = self.emit1.index_select(0, seq)
        cand_e2 = self.emit2.index_select(0, seq)
        cand_e3 = self.emit3.index_select(0, seq)

        loc_all = torch.arange(T, device=device, dtype=torch.long)
        temp_scale = self.temp.exp().clamp(max=40.0)
        rec_w = -F.softplus(self.recency)
        bonuses = F.softplus(self.suffix_bonus)
        alpha = 0.95 * torch.sigmoid(self.excl_logit)
        kappa = F.softplus(self.excl_kappa) + 1e-4

        if q_idx is None:
            M_tot = T
        else:
            q_idx = q_idx.to(device=device, dtype=torch.long)
            M_tot = int(q_idx.numel())
            if M_tot == 0:
                return base_logits.float()

        in_place_eval = (q_idx is None) and (not torch.is_grad_enabled()) and (base_logits.dtype == torch.float32)
        out = base_logits if in_place_eval else torch.empty((M_tot, V), device=device, dtype=torch.float32)
        out_parts = [] if not in_place_eval and torch.is_grad_enabled() else None

        for s0 in range(0, M_tot, q_chunk):
            s1 = min(M_tot, s0 + q_chunk)
            m = s1 - s0
            rows = loc_all[s0:s1] if q_idx is None else q_idx[s0:s1]
            hf_c = hf.index_select(0, rows)
            q_c = F.normalize(self.query(hf_c), dim=-1)

            # Strictly causal & strictly within-document mask: `0 <= rows - j <= doc_pos[rows]`
            lag_int = rows[:, None] - loc_all[None, :]
            dpos_q = doc_pos.index_select(0, rows)[:, None]
            valid_mask = (lag_int >= 0) & (lag_int <= dpos_q)
            lag_log = torch.log1p(lag_int.clamp_min(0).to(torch.float32))

            scores = (q_c @ z.t()) * temp_scale + rec_w * lag_log
            max_ord_mat = torch.zeros((m, T), device=device, dtype=torch.float32)
            for oi, ord_k in enumerate(SUFFIX_ORDERS):
                qh_c = q_hashes[oi].index_select(0, rows)[:, None]
                qv_c = q_valid[oi].index_select(0, rows)[:, None]
                kh_a = k_hashes[oi][None, :]
                kv_a = k_valid[oi][None, :]
                m_oi = valid_mask & qv_c & kv_a & (qh_c == kh_a)
                m_oi_f = m_oi.to(torch.float32)
                scores = scores + bonuses[oi] * m_oi_f
                max_ord_mat = torch.maximum(max_ord_mat, m_oi_f * float(ord_k))

            scores = scores.masked_fill(~valid_mask, float("-inf"))
            max_sc = scores.max(dim=-1, keepdim=True).values.clamp(min=-20.0, max=80.0)
            attn = torch.softmax(scores, dim=-1)

            top1 = attn.max(dim=-1, keepdim=True).values
            neg_ent = (attn * (attn.clamp_min(1e-12)).log()).sum(dim=-1, keepdim=True) * (1.0 / 5.0)
            p_ord1 = (attn * (max_ord_mat >= 1.0).to(torch.float32)).sum(dim=-1, keepdim=True)
            p_ord3 = (attn * (max_ord_mat >= 3.0).to(torch.float32)).sum(dim=-1, keepdim=True)
            p_ord6 = (attn * (max_ord_mat >= 6.0).to(torch.float32)).sum(dim=-1, keepdim=True)
            exp_ord = (attn * (max_ord_mat * (1.0 / 12.0))).sum(dim=-1, keepdim=True)

            g_feat = torch.cat([hf_c, max_sc * 0.05, top1, neg_ent, p_ord1, p_ord3, p_ord6, exp_ord], dim=-1)
            gate = torch.softmax(self.gate(g_feat), dim=-1)
            g_base = gate[:, :1]
            g_c0 = gate[:, 1:2]
            g_c1 = gate[:, 2:3]
            g_c2 = gate[:, 3:4]
            g_c3 = gate[:, 4:5]

            copy_dist = torch.zeros((m, V), device=device, dtype=torch.float32)
            copy_dist.scatter_add_(1, cand_e0[None, :].expand(m, T), attn * g_c0)
            copy_dist.scatter_add_(1, cand_e1[None, :].expand(m, T), attn * g_c1)
            copy_dist.scatter_add_(1, cand_e2[None, :].expand(m, T), attn * g_c2)
            copy_dist.scatter_add_(1, cand_e3[None, :].expand(m, T), attn * g_c3)

            base_prob = base_logits[s0:s1].float().softmax(dim=-1)
            ovlp = copy_dist / (copy_dist + kappa)
            z_ovlp = (base_prob * ovlp).sum(dim=-1, keepdim=True)
            denom = (1.0 - alpha * z_ovlp).clamp_min(1e-6)
            excl_base = base_prob * (1.0 - alpha * ovlp) / denom

            prob = g_base * excl_base + copy_dist
            log_prob = torch.log(prob.clamp_min(1e-12))

            if out_parts is not None:
                out_parts.append(log_prob)
            else:
                out[s0:s1] = log_prob

        if out_parts is not None:
            return torch.cat(out_parts, dim=0)
        return out
