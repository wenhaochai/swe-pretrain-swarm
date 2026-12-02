"""Optional Inkling CE for AVG-reduced gradients. Not installed in either timing arm."""
import torch
import torch.distributed as dist


def update_inverse(local_mass, group=None):
    """All ranks participate once; local_mass covers all microbatches in this update."""
    mass = local_mass.detach().to(dtype=torch.float32).clone()
    if mass.numel() != 1:
        raise ValueError('expected scalar sum of update weights')
    world = 1
    if dist.is_initialized():
        dist.all_reduce(mass, group=group)
        world = dist.get_world_size(group)
    # Exactly zero weight means zero contribution, including an all-empty update.
    return world / torch.where(mass > 0, mass, torch.ones_like(mass))


class PooledCE(torch.autograd.Function):
    """Backward returns both gradients, so accumulation and upstream loss scaling apply to both.

    Pass the trainer's existing compiled or eager _ce_chunk. Do not use the stock
    forward-time gW all-reduce: reduce the accumulated head gradient once instead.
    Call backward on each microbatch loss, without dividing again by microbatch count.
    """
    @staticmethod
    def forward(ctx, h, head, targets, weights, inverse, chunk, ce_chunk):
        W = head.to(torch.bfloat16)
        g = h.new_empty((len(h),len(W)),dtype=torch.bfloat16)
        loss = h.new_zeros((),dtype=torch.float32)
        for i in range(0,len(h),chunk):
            sl = slice(i,i+chunk)
            loss += ce_chunk(h[sl],W,targets[sl],weights[sl],inverse,g[sl])
        ctx.save_for_backward(g@W,(g.T@h).to(head.dtype))
        return loss*inverse

    @staticmethod
    def backward(ctx, go):
        gh,gw = ctx.saved_tensors
        return gh*go.to(gh.dtype),gw*go.to(gw.dtype),None,None,None,None,None


class StreamedPooledCE(PooledCE):
    """Opt-in row-chunked variant. Partial head GEMMs round to BF16 before FP32 addition."""
    @staticmethod
    def forward(ctx, h, head, targets, weights, inverse, chunk, ce_chunk):
        if chunk <= 0:
            raise ValueError('chunk must be positive')
        W = head.to(torch.bfloat16)
        g = h.new_empty((min(len(h),chunk),len(W)),dtype=torch.bfloat16)
        gh = torch.empty_like(h)
        gw = torch.zeros_like(head,dtype=torch.float32)
        loss = h.new_zeros((),dtype=torch.float32)
        for i in range(0,len(h),chunk):
            sl = slice(i,i+chunk)
            block = g[:len(h[sl])]
            loss += ce_chunk(h[sl],W,targets[sl],weights[sl],inverse,block)
            torch.mm(block,W,out=gh[sl])
            gw.add_(block.T@h[sl])
        ctx.save_for_backward(gh,gw.to(head.dtype))
        return loss*inverse
