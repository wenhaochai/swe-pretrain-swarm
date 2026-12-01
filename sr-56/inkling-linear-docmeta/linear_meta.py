"""Packed Inkling document bounds and lag masks; no persistent state."""
import torch


def build_doc_meta(cu_seqlens, n_tokens, n_floor, alpha):
    idx = torch.arange(n_tokens, device=cu_seqlens.device, dtype=torch.int32)
    if cu_seqlens.numel() == 2:
        # Triton indexes bounds as contiguous pointers, so do not expand a scalar.
        start, end = torch.zeros_like(idx), torch.full_like(idx, n_tokens)
        pos = idx
    else:
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).long()
        seg = torch.repeat_interleave(lengths, output_size=n_tokens)
        start, end = cu_seqlens[seg], cu_seqlens[seg + 1]
        pos = idx - start
    scale = 1.0 + alpha * torch.log(((pos + 1).float() / float(n_floor)).clamp(min=1.0))
    masks = tuple((pos[k:] >= k).float().unsqueeze(-1) for k in (1, 2, 3))
    return start, end, scale, *masks
