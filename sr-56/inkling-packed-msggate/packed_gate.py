"""Drop-in _msg_gate_fn alternative; keeps all optimizer matrices separate."""
import torch
import torch.nn.functional as F


class _SplitAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g, wf, wm):
        ctx.save_for_backward(g, wf, wm)
        return F.linear(g, torch.cat((wf, wm))).chunk(2, dim=-1)

    @staticmethod
    def backward(ctx, df, dm):
        g, wf, wm = ctx.saved_tensors
        return (df @ wf + dm @ wm), (df.T @ g), (dm.T @ g)


def packed_message_gate(h, m, w_down, w_forget, w_msg, eps, split_adjoint=False):
    hf, mf = h.float(), m.float()
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(torch.bfloat16)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(torch.bfloat16)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(torch.bfloat16)).float()
    if split_adjoint:
        f, m_out = _SplitAdjoint.apply(g, w_forget.float(), w_msg.float())
        fg, mg = f.tanh(), m_out.tanh()
    else:
        weights = torch.cat((w_forget, w_msg)).float()
        fg, mg = F.linear(g, weights).tanh().chunk(2, dim=-1)
    return (1.0 - fg) * hf + mg * mf
