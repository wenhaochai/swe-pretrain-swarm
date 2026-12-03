"""Forward-only packing ablation. Keep reference BF16 backward fan-in and optimizer geometry."""
import torch
import torch.nn.functional as F


class _LinearEdge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, y):
        ctx.save_for_backward(x, w)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        return dy @ w, dy.T @ x, None


def _packed(x, *ws):
    ws = [w.to(torch.bfloat16) for w in ws]
    with torch.no_grad():
        p = F.linear(x, torch.cat(ws))
    # Independent edges keep stock BF16 summation order, including dX from the gate
    # computed outside this stage. A single multi-output Function changes fan-in order.
    return tuple(_LinearEdge.apply(x, w, y) for w, y in zip(ws, p.split([w.shape[0] for w in ws], dim=-1)))


def patch(M, compile_stages=False, *, stride_safe_sconv=None):
    original = M._SLIDE_PRE

    def slide(x, k_in, v_in, wq, qs, wk, kw, wv, vw, ws, wr, rs, s1, s2, s3,
              H, KV, hd, dr, clip, rel_clip, eps):
        if x is not k_in or x is not v_in:
            return original(x, k_in, v_in, wq, qs, wk, kw, wv, vw, ws, wr, rs,
                            s1, s2, s3, H, KV, hd, dr, clip, rel_clip, eps)
        n = x.shape[0]
        q, k, v, sink, rel = _packed(x, wq, wk, wv, ws, wr)
        q = M.scaled_l2_clip(q.reshape(n, H, hd), qs.reshape(H, hd), clip)
        # Caller must supply the known stride-safe callable, not just a flag.
        # A later replacement of the convolution reverts to contiguous inputs.
        if M.static_sconv is not stride_safe_sconv:
            k, v = k.contiguous(), v.contiguous()
        k = M.static_sconv(k, kw, s1, s2, s3).reshape(n, KV, hd)
        v = M.static_sconv(v, vw, s1, s2, s3).reshape(n, KV, hd)
        rel = M.scaled_l2_clip(rel.reshape(n, H, dr), rs.reshape(H, dr), rel_clip)
        return q, M.l2_clip(k, clip), M.unweighted_rms_norm_f32(v, eps).to(x.dtype), rel, sink.float().contiguous()

    def mlp(x, ln, wg, wu, wd, sw, s1, s2, s3, gate_cap, up_cap, eps):
        h = M.rms_norm_f32(x, ln, eps).to(torch.bfloat16)
        g, u = _packed(h, wg, wu)
        # Cast once: sigmoid and softcap must sum dgate in FP32 before BF16 rounding.
        g, u = g.float(), u.float()
        act = (M.softcap(g, gate_cap) * torch.sigmoid(g) * M.softcap(u, up_cap)).to(h.dtype)
        return M.static_sconv(F.linear(act, wd.to(h.dtype)), sw, s1, s2, s3).float()

    M._SLIDE_PRE = torch.compile(slide) if compile_stages else slide
    M._MLP_POST = torch.compile(mlp) if compile_stages else mlp
    return M
