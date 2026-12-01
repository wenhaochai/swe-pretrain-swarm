"""Drop-in _block_bounds for packed contiguous documents with exclusive ends."""
import torch


def block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN):
    first = torch.arange(0, N, BM, dtype=torch.long, device=doc_start.device)
    last = (torch.arange(0, N, BN, dtype=torch.long, device=doc_end.device) + BN - 1).clamp_max_(N - 1)
    lo = doc_start[::BM].long()
    hi = doc_end[last].long()
    if is_sliding:
        lo = torch.maximum(lo, first - (window - 1))
        hi = torch.minimum(hi, last + window)
    return (lo // BN * BN).int().contiguous(), hi.clamp_max(N).int().contiguous()
