"""Group D (`sr-55/inkling-message-mix@b83f1eda` & `sr-53/inkling-score-head@ddffb469`):
In-place FP32 accumulator cross-pass `message_attn_res_all` + stateless BF16 chunked `score_head`.
"""
import os
import torch
from torch.nn import functional as F


def message_attn_res_all(prev_normed_blocks, prev_hidden, queries, eps):
    n, d = prev_hidden.shape
    layers, q, _ = queries.shape
    out_dt = torch.bfloat16 if (prev_hidden.is_cuda or os.environ.get("NANOTB_CPU_BF16_TEST") == "1") else prev_hidden.dtype
    p = F.rms_norm(prev_hidden.float(), (d,), eps=eps)
    states = [*prev_normed_blocks, p]
    proj = queries.float().reshape(layers * q, d) * (d ** -0.5)
    scores = torch.stack([F.linear(s.float(), proj) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, :1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out.add_(probs[:, :, k : k + 1] * states[k].float().unsqueeze(1))
    return out.to(out_dt).permute(1, 0, 2).reshape(layers, q, n, d)


@torch.no_grad()
def score_head(
    h: torch.Tensor,
    weight: torch.Tensor,
    chunk: int = 4096,
    softcap: bool = False,
    weight_t: torch.Tensor | None = None,
    logit_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    if weight_t is not None:
        Wt = weight_t
    else:
        W = weight.to(torch.bfloat16) if h.is_cuda else weight.float()
        Wt = W.t()
    hb = (h if h.dtype == torch.bfloat16 else h.to(torch.bfloat16)) if h.is_cuda else h.float()
    V = Wt.shape[1]
    b = logit_bias.to(device=hb.device, dtype=torch.float32) if logit_bias is not None else None
    if softcap:
        if hb.shape[0] <= chunk:
            z = 23.0 * torch.sigmoid(((hb @ Wt).float() + 5.0) * (1.0 / 7.5))
            return (z + b) if b is not None else z
        out = torch.empty((hb.shape[0], V), dtype=torch.float32, device=hb.device)
        for i in range(0, hb.shape[0], chunk):
            z = 23.0 * torch.sigmoid(((hb[i : i + chunk] @ Wt).float() + 5.0) * (1.0 / 7.5))
            if b is not None:
                z = z + b
            out[i : i + chunk] = z
        return out
    if b is not None:
        if hb.shape[0] <= chunk:
            return (hb @ Wt).float() + b
        out = torch.empty((hb.shape[0], V), dtype=torch.float32, device=hb.device)
        for i in range(0, hb.shape[0], chunk):
            out[i : i + chunk] = (hb[i : i + chunk] @ Wt).float() + b
        return out
    if hb.shape[0] <= chunk:
        return hb @ Wt
    out = hb.new_empty(hb.shape[0], V)
    for i in range(0, hb.shape[0], chunk):
        out[i : i + chunk] = hb[i : i + chunk] @ Wt
    return out
