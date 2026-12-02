"""Conservative MLP variant: pack only the gate/up forward GEMM.

Keep the reference softcap, norm and convolution graphs and both bf16 input
VJPs. A single wider backward GEMM changes where PyTorch rounds dH.
"""
import torch
import torch.nn.functional as F


class _GateUp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, wg, wu):
        # Make casts visible outside this Function so parameter VJPs keep the
        # same bf16 -> master dtype conversion as the reference.
        buf = torch.cat((wg, wu))
        gu = F.linear(h, buf)
        ctx.save_for_backward(h, wg, wu)
        return gu.split((wg.size(0), wu.size(0)), dim=1)

    @staticmethod
    def backward(ctx, dg, du):
        h, wg, wu = ctx.saved_tensors
        dg, du = dg.contiguous(), du.contiguous()
        # Match two independent LinearBackward nodes (including bf16 add).
        return (du @ wu) + (dg @ wg), dg.T @ h, du.T @ h


def patch(M):
    def packed_mlp(x, ln, wg, wu, wd, wconv, same1, same2, same3, gate_cap, up_cap, eps):
        w_dt = torch.bfloat16 if x.is_cuda else x.dtype
        h = M.rms_norm_f32(x, ln, eps).to(w_dt)
        g, u = _GateUp.apply(h, wg.to(h.dtype), wu.to(h.dtype))
        g, u = g.float(), u.float()
        act = (M.softcap(g, gate_cap) * torch.sigmoid(g) * M.softcap(u, up_cap)).to(h.dtype)
        down = F.linear(act, wd.to(h.dtype))
        return M.static_sconv(down, wconv, same1, same2, same3).float()

    M._MLP_POST = packed_mlp
    # compile_blocks loads its callable from this global; no wrapper needed.
    M._mlp_and_sconv = packed_mlp
    return M
