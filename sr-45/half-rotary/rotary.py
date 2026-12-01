"""Parameter-free fast-half RoPE for Qwen rotate-half (not interleaved) tables."""


def fast_half_tables(cos, sin):
    """Keep frequency indices [0, D/4) in each D/2 copy; do not rescale theta."""
    if cos.shape != sin.shape or cos.ndim != 2 or cos.shape[1] % 4:
        raise ValueError('expected matching [T,D] rotate-half tables with D divisible by four')
    d = cos.shape[1]
    cos, sin = cos.clone(), sin.clone()
    for start in (d // 4, 3 * d // 4):
        cos[:, start:start + d // 4] = 1.0
        sin[:, start:start + d // 4] = 0.0
    return cos, sin
