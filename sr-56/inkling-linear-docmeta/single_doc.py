"""Wrap an existing Inkling metadata builder; multi-segment packs pass through."""
from linear_meta import build_doc_meta


def with_single_doc(fallback):
    def wrapped(cu_seqlens, n_tokens, n_floor, alpha):
        fn = build_doc_meta if cu_seqlens.numel() == 2 else fallback
        return fn(cu_seqlens, n_tokens, n_floor, alpha)
    return wrapped
