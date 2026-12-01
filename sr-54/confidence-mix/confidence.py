"""Causal inverse-temperature mixture; one invocation per contiguous tool call."""
import torch


@torch.no_grad()
def apply_call(logits, ids, start, stop, chunk=64):
    # [start, stop) contains predictions after the opening marker but not after
    # the closing marker. The final row need not have an observed next token.
    carry = logits.new_tensor([.125, .75, .125], dtype=torch.float64).log()
    scales = (.85, 1., 1.15)
    for a in range(start, stop, chunk):
        b = min(stop, a + chunk)
        rows = logits[a:b]
        n = min(b, len(ids)-1) - a
        target = ids[a+1:a+1+n, None]
        norm = torch.stack([torch.logsumexp(rows * s, dim=1) for s in scales], 1)
        obs = rows[:n].gather(1, target) * rows.new_tensor(scales) - norm[:n]
        prefix = torch.cat([carry[None], carry + obs.double().cumsum(0)], 0)
        logw = prefix[:b-a].log_softmax(1).to(rows.dtype) - norm
        merged = rows * scales[0] + logw[:, :1]
        for j in (1, 2):
            merged = torch.logaddexp(merged, rows * scales[j] + logw[:, j:j+1])
        rows.copy_(merged)
        carry = prefix[-1]
