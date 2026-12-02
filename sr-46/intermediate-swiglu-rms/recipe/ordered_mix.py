"""Group D (`sr-55/inkling-message-mix@b83f1eda` & `sr-53/inkling-score-head@ddffb469`):
In-place FP32 accumulator cross-pass `message_attn_res_all` + stateless BF16 chunked `score_head`.
"""
import torch
from torch.nn import functional as F


def message_attn_res_all(prev_normed_blocks, prev_hidden, queries, eps):
    n, d = prev_hidden.shape
    layers, q, _ = queries.shape
    p = F.rms_norm(prev_hidden.float(), (d,), eps=eps)
    states = [*prev_normed_blocks, p]
    proj = queries.float().reshape(layers * q, d) * (d ** -0.5)
    scores = torch.stack([F.linear(s.float(), proj) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, :1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out.add_(probs[:, :, k : k + 1] * states[k].float().unsqueeze(1))
    return out.to(torch.bfloat16).permute(1, 0, 2).reshape(layers, q, n, d)


@torch.no_grad()
def score_head(h: torch.Tensor, weight: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    W = weight.to(torch.bfloat16)
    hb = h if h.dtype == torch.bfloat16 else h.to(torch.bfloat16)
    if hb.shape[0] <= chunk:
        return hb @ W.t()
    out = hb.new_empty(hb.shape[0], W.shape[0])
    for i in range(0, hb.shape[0], chunk):
        out[i : i + chunk] = hb[i : i + chunk] @ W.t()
    return out
