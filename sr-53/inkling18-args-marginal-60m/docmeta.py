"""Drop-in for Inkling's build_doc_meta. No state or host copy."""
import torch


def build_doc_meta(cu_seqlens, n_tokens, n_floor, alpha):
    lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    both = torch.stack((cu_seqlens[:-1], cu_seqlens[1:]), dim=-1)
    # One expansion for both bounds. output_size avoids synchronizing to infer N.
    bounds = torch.repeat_interleave(both, lengths, dim=0, output_size=n_tokens)
    start, end = (v.contiguous() for v in bounds.unbind(1))
    pos = torch.arange(n_tokens, dtype=torch.int32, device=start.device) - start
    scale = 1.0 + alpha * torch.log(((pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same = [(pos[k:] >= k).float().unsqueeze(-1) for k in (1, 2, 3)]
    return start, end, scale, *same
