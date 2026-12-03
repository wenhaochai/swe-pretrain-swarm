"""Choose which dense path of a split-checkpointed Inkling block to replay."""

def kernel(model_module, mode, meter=None):
    m = model_module
    if mode not in ('pre', 'post', 'both', 'none'):
        raise ValueError(mode)

    def run(name, fn, *args):
        if mode not in (name, 'both'):
            return fn(*args)
        if meter is None:
            return m.grad_ckpt(fn, *args, use_reentrant=False)
        return m.grad_ckpt(fn, *args, use_reentrant=False, context_fn=meter)

    def split(blk, hidden_states, normed_blocks, messages, meta):
        ds, de, ls, s1, s2, s3, cu, bsl, bfl = meta
        qm, km, vm, mm = (None, None, None, None) if messages is None else messages
        qi, q, k, v, rel, sink = run('pre', m._block_pre, blk, hidden_states, normed_blocks,
                                     qm, km, vm, ls, s1, s2, s3)
        out = m._block_attn(blk, q, k, v, rel, sink, ds, de, cu, bsl, bfl)
        return run('post', m._block_post, blk, out, qi, hidden_states, normed_blocks, mm, s1, s2, s3)
    return split


def prefix_kernel(model_module, start, end, pre_depth, post_depth, meter=None):
    """Replay pre and post in independent prefixes of the eligible core (not attention)."""
    if not (0 <= pre_depth <= end - start and 0 <= post_depth <= end - start):
        raise ValueError((start, end, pre_depth, post_depth))
    routes = {(pre, post): kernel(model_module, mode, meter)
              for pre, post, mode in ((True, True, 'both'), (True, False, 'pre'),
                                      (False, True, 'post'), (False, False, 'none'))}

    def split(blk, *args):
        i = blk.layer_idx - start
        if not 0 <= i < end - start:
            raise ValueError(f'layer {blk.layer_idx} outside core [{start}, {end})')
        return routes[i < pre_depth, i < post_depth](blk, *args)
    return split
