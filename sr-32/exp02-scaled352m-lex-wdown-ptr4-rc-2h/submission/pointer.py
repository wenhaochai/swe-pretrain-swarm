"""Strictly Causal <tool_call>-Scoped 4-Emission LM-Guided SessionPointer."""
import torch
import torch.nn as nn
import torch.nn.functional as F


SUFFIX_ORDERS = (1, 2, 3, 4, 6, 10)


def call_positions(
    ids: torch.Tensor,
    enter: int,
    leave: int,
    eot: int,
    doc_pos: torch.Tensor = None,
) -> torch.Tensor:
    """Returns 1D `int64` positions `t` strictly inside an open `<tool_call> ... </tool_call>` span.

    Strictly causal (`t` depends only on `ids[:t+1]` and `doc_pos[:t+1]`):
      - `ids[t] == enter` opens `<tool_call>` for predicting `ids[t+1]`.
      - `ids[t] == leave` or `ids[t] == eot` closes `<tool_call>`.
      - Document boundaries (`doc_pos == 0`) also reset any unclosed `<tool_call>` from a prior document.
    """
    T = int(ids.numel())
    if T == 0 or enter < 0 or leave < 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, T + 1, device=ids.device, dtype=torch.long)
    start = torch.where(ids == int(enter), idx, 0).cummax(0).values
    close_mask = (ids == int(leave)) | (ids == int(eot) if eot >= 0 else torch.zeros_like(ids, dtype=torch.bool))
    if doc_pos is not None:
        close_mask = close_mask | ((doc_pos == 0) & (ids != int(enter)))
    end = torch.where(close_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end, as_tuple=False).flatten()


class SessionPointer(nn.Module):
    """Sparse-query causal in-session copy head conditioned on vocabulary LM log-probabilities.

    4 FST transducer emission experts per historical continuation token `src = ids[j]` (`j <= t`):
      0: `emit0[src]` — canonical raw token (strips `cat -n` gutters -> `\\n` and unescapes JSON -> raw)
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
        d_proj: int = 64,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_proj = int(d_proj)

        self.key = nn.Linear(self.d_model, self.d_proj, bias=False)
        self.valkey = nn.Linear(self.d_model, self.d_proj, bias=False)
        self.query = nn.Linear(self.d_model, self.d_proj, bias=False)

        # 6 suffix-order weights + 1 recency + 2 spare + 1 inv-temp + 4 per-expert LM-prior couplings = 14
        self.controls = nn.Sequential(
            nn.Linear(self.d_model, 64),
            nn.SiLU(),
            nn.Linear(64, 14),
        )
        # 64 query control hidden + lm_top(1) + lm_ent(1) + 4 expert margins + peak0(1) + lm_agree0(1) = 72 -> 5 gates
        self.mix = nn.Sequential(
            nn.Linear(64 + 8, 32),
            nn.SiLU(),
            nn.Linear(32, 5),
        )

        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor([2.0, 1.5, 1.0, 1.0, 1.0, 1.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.2, 0.0, -1.0, -2.0, -2.0]))

        self.register_buffer("canon", canon.to(torch.long), persistent=False)
        self.register_buffer("emit0", emit0.to(torch.long), persistent=False)
        self.register_buffer("emit1", emit1.to(torch.long), persistent=False)
        self.register_buffer("emit2", emit2.to(torch.long), persistent=False)
        self.register_buffer("emit3", emit3.to(torch.long), persistent=False)

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, doc_pos: torch.Tensor = None):
        """Precomputes causal document-isolated neural keys, prefix suffix hashes, and 4 emission arrays."""
        T = int(ids.numel())
        device = h.device
        if doc_pos is None:
            doc_pos = torch.arange(T, device=device, dtype=torch.long)
        else:
            doc_pos = doc_pos.to(device=device, dtype=torch.long)

        hf = h.float()
        prev_k = F.pad(self.key(hf)[:-1], (0, 0, 1, 0)) * (doc_pos > 0).to(torch.float32)[:, None]
        z = F.normalize(self.valkey(hf) + prev_k, dim=-1)

        x = self.canon.index_select(0, ids)
        max_ord = SUFFIX_ORDERS[-1]
        u = x + 1
        q_hashes = []
        k_hashes = []
        q_valid = []
        k_valid = []
        ord_idx = 0
        for k in range(1, max_ord + 1):
            if k > 1:
                shifted = F.pad(x[: max(0, T - (k - 1))], (min(T, k - 1), 0), value=0)
                u = u * 1000003 + shifted + 1
            if k == SUFFIX_ORDERS[ord_idx]:
                q_hashes.append(u)
                k_hashes.append(F.pad(u[:-1], (1, 0), value=-1 - ord_idx))
                q_valid.append(doc_pos >= (k - 1))
                k_valid.append(doc_pos >= k)
                ord_idx += 1

        emissions = (
            self.emit0.index_select(0, ids),
            self.emit1.index_select(0, ids),
            self.emit2.index_select(0, ids),
            self.emit3.index_select(0, ids),
        )
        return z, doc_pos, q_hashes, k_hashes, q_valid, k_valid, emissions

    def step_batch(
        self,
        ids: torch.Tensor,
        h: torch.Tensor,
        pos: torch.Tensor,
        lm_logits: torch.Tensor,
        state,
        target: torch.Tensor = None,
    ):
        """Scores `pos` (`[M]`) against causal history `0..pos[m]`.

        - If `target` (`[M]`) is provided: returns `(nll_ptr, nll_base)` in `O(M * T)` without `[M, V]` scatter.
        - If `target is None`: returns exact normalized `[M, V]` FP32 log-probabilities via `logaddexp`.
        """
        keys, doc_pos, q_hashes, k_hashes, q_valid, k_valid, emissions = state
        T = int(ids.numel())
        M = int(pos.numel())
        device = h.device

        hq = h.index_select(0, pos).float()
        u = self.controls[0](hq)
        u_act = F.silu(u)
        f = self.controls[-1](u_act)

        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.t()) * (12.0 + 8.0 * f[:, 9:10].tanh())

        j = torch.arange(T, device=device, dtype=torch.long)
        lag = pos[:, None] - j[None, :]
        dpos_q = doc_pos.index_select(0, pos)[:, None]
        valid = (lag >= 0) & (lag <= dpos_q)

        for oi in range(len(SUFFIX_ORDERS)):
            qh_c = q_hashes[oi].index_select(0, pos)[:, None]
            qv_c = q_valid[oi].index_select(0, pos)[:, None]
            kh_a = k_hashes[oi][None, :]
            kv_a = k_valid[oi][None, :]
            same = valid & qv_c & kv_a & (qh_c == kh_a)
            s = s + f[:, oi : oi + 1] * same.to(torch.float32)

        s = s - F.softplus(f[:, 6:7]) * 0.4 * torch.log1p(lag.clamp_min(0).to(torch.float32))

        lm = F.log_softmax(lm_logits.float(), dim=-1)
        lm_top = lm.amax(dim=1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(dim=1, keepdim=True)

        features = [u_act, lm_top, lm_ent]
        experts = []
        for i in range(4):
            emit = emissions[i]
            lm_emit = lm[:, emit]
            sim = s + torch.sigmoid(f[:, 10 + i : 11 + i]) * lm_emit
            sim = sim.masked_fill(~valid, -1e5)
            w = sim.softmax(dim=-1)
            peak = sim.amax(dim=1, keepdim=True)
            features.append(peak - sim.logsumexp(dim=1, keepdim=True))
            if i == 0:
                features.append(peak * 0.1)
                features.append((w * lm_emit).sum(dim=1, keepdim=True))
            if target is None:
                votes = torch.zeros_like(lm).scatter_add_(1, emit.expand(M, -1), w)
            else:
                votes = (w * (target[:, None] == emit[None, :]).to(torch.float32)).sum(dim=1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(dim=1)
        if target is None:
            c = (
                gates[:, 1:2] * experts[0]
                + gates[:, 2:3] * experts[1]
                + gates[:, 3:4] * experts[2]
                + gates[:, 4:5] * experts[3]
            )
            return torch.logaddexp(lm + gates[:, :1].clamp_min(1e-15).log(), c.clamp_min(1e-38).log())

        base_lp = lm.gather(1, target[:, None])[:, 0]
        p = (
            gates[:, 0] * base_lp.exp()
            + gates[:, 1] * experts[0]
            + gates[:, 2] * experts[1]
            + gates[:, 3] * experts[2]
            + gates[:, 4] * experts[3]
        )
        return -p.clamp_min(1e-36).log(), -base_lp

    def forward(
        self,
        h: torch.Tensor,
        seq: torch.Tensor,
        base_logits: torch.Tensor,
        doc_pos: torch.Tensor = None,
        tc_enter: int = -1,
        tc_leave: int = -1,
        eot_id: int = -1,
        q_chunk: int = 512,
    ) -> torch.Tensor:
        """Applies `<tool_call>`-scoped causal `SessionPointer` to `base_logits` (`[T, V]`).

        Outside `<tool_call> ... </tool_call>` spans (when `tc_enter >= 0` and `tc_leave >= 0`),
        `base_logits` is left completely untouched (`0` compute and `0` reply perturbation).
        """
        T = int(seq.numel())
        if T == 0:
            return base_logits
        device = h.device
        if doc_pos is None:
            doc_pos = torch.arange(T, device=device, dtype=torch.long)
        else:
            doc_pos = doc_pos.to(device=device, dtype=torch.long)

        if tc_enter >= 0 and tc_leave >= 0:
            pos = call_positions(seq, tc_enter, tc_leave, eot_id, doc_pos=doc_pos)
            if pos.numel() == 0:
                return base_logits
        else:
            pos = torch.arange(T, device=device, dtype=torch.long)

        state = self.prepare(seq, h, doc_pos=doc_pos)
        out = base_logits if (not torch.is_grad_enabled() and base_logits.dtype == torch.float32) else base_logits.float().clone()
        for s0 in range(0, int(pos.numel()), q_chunk):
            ps = pos[s0 : s0 + q_chunk]
            out[ps] = self.step_batch(seq, h, ps, base_logits.index_select(0, ps), state, target=None)
        return out
