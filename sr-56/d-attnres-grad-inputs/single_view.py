"""Change only the stock single-query output view. No changes to Triton or its VJP."""
import os
import inkling_attnres as stock


def block_attn_res(normed_blocks, partial, query, eps):
    if (query.ndim != 1 or not (partial.is_cuda or os.environ.get('TRITON_INTERPRET') == '1')
            or len({b.dtype for b in normed_blocks}) > 1):
        return stock.block_attn_res(normed_blocks, partial, query, eps)
    out = stock._BlockAttnRes.apply(query, partial, eps, *normed_blocks)
    return out.squeeze(0)
