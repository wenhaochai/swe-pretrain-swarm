"""Group A trunk prototype; uses the supplied Qwen3 blocks, no copy or adaptation."""
import torch
import qwen_reference as Q


class Hourglass(Q.Qwen3):
    def hidden(self, ids, cos, sin, cu_seqlens, max_seqlen):
        x = self.embed(ids).to(torch.bfloat16)
        edge = max(1, len(self.layers)//4)
        assert len(self.layers) > 2*edge
        for blk in self.layers[:edge]:
            x = blk(x, cos, sin, cu_seqlens, max_seqlen)
        pos = torch.arange(len(ids), device=ids.device)
        start = torch.zeros_like(pos, dtype=torch.bool)
        start[cu_seqlens[:-1].long()] = True
        first = torch.where(start, pos, 0).cummax(0).values
        emit = (pos-first)%4 == 0
        ix = emit.nonzero().flatten()
        span = ix[:,None]-torch.arange(4,device=ids.device)
        valid = span >= first[ix,None]
        patch = (x[span.clamp_min(0)].float()*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True)
        slow = patch.to(x.dtype)
        slow_cu = torch.cat([start[ix].nonzero().flatten(), ix.new_tensor([len(ix)])]).int()
        for blk in self.layers[edge:-edge]:
            slow = blk(slow, cos[ix], sin[ix], slow_cu, (max_seqlen+3)//4)
        x = x + slow[emit.long().cumsum(0)-1]
        for blk in self.layers[-edge:]:
            x = blk(x, cos, sin, cu_seqlens, max_seqlen)
        return Q.rms_norm(x, self.norm, self.c['eps'])
