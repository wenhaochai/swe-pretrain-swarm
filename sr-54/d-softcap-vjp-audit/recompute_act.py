"""Research-only activation recomputation; no GEMM, norm or ShortConv changes."""
import torch
import torch.nn.functional as F


def terms(g, u, gc, uc):
    gf, uf = g.float(), u.float()
    return (gf / gc).tanh(), (uf / uc).tanh(), gf.sigmoid()


def stock_act(g, u, gc, uc):
    tg, tu, s = terms(g, u, gc, uc)
    return ((tg * gc * s) * (tu * uc)).bfloat16()


class RecomputeAct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g, u, gc, uc, ordered):
        ctx.save_for_backward(g, u)
        ctx.caps = gc, uc
        ctx.ordered = ordered
        return stock_act(g, u, gc, uc)

    @staticmethod
    def backward(ctx, incoming):
        g, u = ctx.saved_tensors
        gc, uc = ctx.caps
        tg, tu, s = terms(g, u, gc, uc)
        d = incoming.float()
        gt = tg * gc
        dgs, dup = d * (tu * uc), d * (gt * s)
        if ctx.ordered:
            cg = torch.addcmul(torch.ones_like(tg), tg, tg, value=-1)
            cu = torch.addcmul(torch.ones_like(tu), tu, tu, value=-1)
            dg = ((dgs * gt) * (1 - s)) * s + ((dgs * s) * gc * cg) / gc
            du = (dup * uc * cu) / uc
        else:
            dg = dgs * (s * ((1 - tg * tg) + gt * (1 - s)))
            du = dup * (1 - tu * tu)
        return dg.to(g.dtype), du.to(u.dtype), None, None, None


def patch(M, ordered):
    def mlp(x, ln, wg, wu, wd, wconv, same1, same2, same3, gc, uc, eps):
        h = M.rms_norm_f32(x, ln, eps).to(torch.bfloat16)
        g, u = F.linear(h, wg.to(h.dtype)), F.linear(h, wu.to(h.dtype))
        act = RecomputeAct.apply(g, u, gc, uc, ordered)
        down = F.linear(act, wd.to(h.dtype))
        return M.static_sconv(down, wconv, same1, same2, same3).float()
    M._MLP_POST = M._mlp_and_sconv = mlp
