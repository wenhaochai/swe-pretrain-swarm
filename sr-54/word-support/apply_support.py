import torch
import triton
import triton.language as tl


@triton.jit
def _penalize(logit, ids, table, vocab:tl.constexpr, stride:tl.constexpr, penalty:tl.constexpr, tile:tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)*tile + tl.arange(0, tile)
    left = tl.load(ids + row).to(tl.int64)
    code = tl.load(table + left*stride + (col >> 3), mask=col<vocab, other=0).to(tl.uint32)
    reject = ((code >> (col & 7)) & 1) != 0
    addr = logit + row.to(tl.int64)*vocab + col
    x = tl.load(addr, mask=col<vocab, other=0.)
    tl.store(addr, x-penalty*reject.to(tl.float32), mask=col<vocab)


def apply(logits, ids, packed):
    v = logits.shape[-1]
    flat = logits.reshape(-1, v)
    x = ids.reshape(-1).contiguous().to(logits.device)
    if logits.is_cuda:
        _penalize[(x.numel(), triton.cdiv(v,1024))](flat, x, packed, v, packed.stride(0), 10., 1024)
    else:
        c = torch.arange(v, device=logits.device)
        for i in range(0, x.numel(),256):
            mask = (packed[x[i:i+256,None], c[None,:]>>3] >> (c[None,:]&7)) & 1
            flat[i:i+256].sub_(mask.to(flat.dtype)*10.)
    return logits
