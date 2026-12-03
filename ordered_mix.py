"""Group D (`sr-55/inkling-message-mix@b83f1eda` & `sr-53/inkling-score-head@ddffb469`):
In-place FP32 accumulator cross-pass `message_attn_res_all` + stateless BF16->FP32 TensorCore `score_head`.
"""
import os
import torch
from torch.nn import functional as F

_MM_FP32_OUT_OK: bool | None = None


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


def _supports_mm_fp32_out(hb: torch.Tensor, Wt: torch.Tensor) -> bool:
    global _MM_FP32_OUT_OK
    if not (hb.is_cuda and hb.dtype == torch.bfloat16 and Wt.dtype == torch.bfloat16):
        return False
    if _MM_FP32_OUT_OK is None:
        try:
            tmp = torch.empty((1, Wt.shape[1]), dtype=torch.float32, device=hb.device)
            torch.mm(hb[:1], Wt, out=tmp, out_dtype=torch.float32)
            _MM_FP32_OUT_OK = True
        except Exception:
            _MM_FP32_OUT_OK = False
    return bool(_MM_FP32_OUT_OK)


@torch.no_grad()
def score_head(
    h: torch.Tensor,
    weight: torch.Tensor,
    chunk: int = 4096,
    softcap: bool = False,
    weight_t: torch.Tensor | None = None,
    logit_bias: torch.Tensor | None = None,
    softcap_prebias: bool = False,
    row_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    if weight_t is not None:
        Wt = weight_t
    else:
        W = weight.to(torch.bfloat16) if h.is_cuda else weight.float()
        Wt = W.t()
    hb = (h if h.dtype == torch.bfloat16 else h.to(torch.bfloat16)) if h.is_cuda else h.float()
    N = hb.shape[0]
    V = Wt.shape[1]
    if N == 0:
        return torch.empty((0, V), dtype=torch.float32, device=hb.device)
    b = logit_bias.to(device=hb.device, dtype=torch.float32) if logit_bias is not None else None
    rs = row_scale.to(device=hb.device, dtype=torch.float32).reshape(N, 1) if row_scale is not None else None
    mm_fp32 = _supports_mm_fp32_out(hb, Wt)
    out = torch.empty((N, V), dtype=torch.float32, device=hb.device)
    for i in range(0, N, chunk):
        j = min(N, i + chunk)
        sl = out[i:j]
        if mm_fp32:
            torch.mm(hb[i:j], Wt, out=sl, out_dtype=torch.float32)
        else:
            sl.copy_((hb[i:j] @ Wt).float())
        if rs is not None:
            sl.mul_(rs[i:j])
        if softcap:
            if softcap_prebias:
                if b is not None:
                    sl.add_(b)
                sl.add_(5.0).mul_(1.0 / 7.5).sigmoid_().mul_(23.0)
            else:
                sl.add_(5.0).mul_(1.0 / 7.5).sigmoid_().mul_(23.0)
                if b is not None:
                    sl.add_(b)
        elif b is not None:
            sl.add_(b)
    return out
