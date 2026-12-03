"""CPU post-grad GEMM inventory and FP64 VJP audit for packed v2 _sliding_attn_pre."""
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch._functorch.aot_autograd import aot_function, make_boxed_func
from torch._functorch.partitioners import min_cut_rematerialization_partition
from torch._guards import detect_fake_mode
from torch._inductor.decomposition import select_decomp_table
from torch._inductor.fx_passes.post_grad import post_grad_passes
from torch._inductor.virtualized import V
from torch._subclasses.fake_tensor import FakeTensorMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'kernel-v2-control/job'))
import inkling_static_sconv
import model as M

M.static_sconv = inkling_static_sconv.static_sconv


def packed_sliding_attn_pre(
    q_in, k_in, v_in,
    wq, q_scale, wk, k_sconv_w, wv, v_sconv_w, wsink, wrel, rel_scale,
    same1, same2, same3, H, KV, hd, d_rel, qk_clip, rel_clip, eps,
):
    if q_in is not k_in or q_in is not v_in:
        return M._sliding_attn_pre(
            q_in, k_in, v_in, wq, q_scale, wk, k_sconv_w, wv, v_sconv_w,
            wsink, wrel, rel_scale, same1, same2, same3, H, KV, hd, d_rel, qk_clip, rel_clip, eps,
        )
    n, dt = q_in.shape[0], q_in.dtype
    q_dim, kv_dim, rel_dim = H * hd, KV * hd, H * d_rel
    proj = F.linear(q_in, torch.cat((wq, wk, wv, wsink, wrel), dim=0).to(dt))
    q_raw, k_raw, v_raw, sink_raw, rel_raw = proj.split((q_dim, kv_dim, kv_dim, H, rel_dim), dim=-1)
    q = M.scaled_l2_clip(q_raw.view(n, H, hd), q_scale.view(H, hd), qk_clip)
    k = M.l2_clip(M.static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(n, KV, hd), qk_clip)
    v = M.unweighted_rms_norm_f32(M.static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(n, KV, hd), eps).to(dt)
    rel = M.scaled_l2_clip(rel_raw.view(n, H, d_rel), rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel, sink_raw.float()


def fp64_reference(q_in, ws, sm, H, KV, hd, d_rel, qk_clip, rel_clip, eps):
    n = q_in.shape[0]
    qd = q_in.to(torch.bfloat16).double().detach().requires_grad_(True)
    wd = [
        (w.to(torch.bfloat16) if w.ndim == 2 else w).double().detach().requires_grad_(True)
        for w in ws
    ]
    smd = [s.double() for s in sm]
    wq, qs, wk, ks, wv, vs, wsink, wrel, rs = wd
    q_raw = F.linear(qd, wq).view(n, H, hd)
    q = q_raw * torch.clamp_max(qk_clip / q_raw.norm(dim=-1, keepdim=True).clamp_min(1e-12), 1.0) * qs.view(H, hd)
    k_conv = M._static_sconv_ref(F.linear(qd, wk), ks, *smd).view(n, KV, hd)
    k = k_conv * torch.clamp_max(qk_clip / k_conv.norm(dim=-1, keepdim=True).clamp_min(1e-12), 1.0)
    v_conv = M._static_sconv_ref(F.linear(qd, wv), vs, *smd).view(n, KV, hd)
    v = v_conv * torch.rsqrt(v_conv.pow(2).mean(dim=-1, keepdim=True) + eps)
    sinks = F.linear(qd, wsink)
    rel_raw = F.linear(qd, wrel).view(n, H, d_rel)
    rel = rel_raw * torch.clamp_max(rel_clip / rel_raw.norm(dim=-1, keepdim=True).clamp_min(1e-12), 1.0) * rs.view(H, d_rel)
    return qd, wd, (q, k, v, rel, sinks)


def rel_l2(a, b):
    return float((a.detach().double() - b.detach().double()).norm() / (b.detach().double().norm() + 1e-30))


def trace_postgrad(label, fn):
    c = M.CONFIG
    n, d, h, kv, hd, dr = 32768, c['hidden'], c['heads'], c['kv_heads'], c['head_dim'], c['d_rel']

    def make_comp(phase):
        def comp(gm, xs):
            with V.set_fake_mode(detect_fake_mode(xs)):
                post_grad_passes(gm, is_inference=False)
            gemms = [
                (u.target.__name__, [tuple(a.meta['val'].shape) for a in u.args if hasattr(a, 'meta') and 'val' in a.meta])
                for u in gm.graph.nodes
                if u.op == 'call_function' and u.target in (torch.ops.aten.mm.default, torch.ops.aten.addmm.default, torch.ops.aten.cat.default)
            ]
            print(f'{label} {phase}: ops={len(gemms)} {gemms}')
            gm.recompile()
            return make_boxed_func(gm.forward)
        return comp

    def part(joint, args, **kw):
        fw, bw = min_cut_rematerialization_partition(joint, args, compiler='inductor', **kw)
        saved = next(v for v in fw.graph.nodes if v.op == 'output').args[0][kw['num_fwd_outputs']:]
        st = {v.meta['val'].untyped_storage()._cdata: v.meta['val'].untyped_storage().nbytes() for v in saved}
        print(f'{label} saved_MiB={sum(st.values()) / 2**20:.4f}')
        return fw, bw

    with FakeTensorMode():
        x = torch.empty((n, d), dtype=torch.bfloat16, requires_grad=True)
        ws = [
            torch.empty(s, dtype=torch.float32, requires_grad=True)
            for s in [(h * hd, d), (h * hd,), (kv * hd, d), (4, 1, kv * hd), (kv * hd, d), (4, 1, kv * hd), (h, d), (h * dr, d), (h * dr,)]
        ]
        sm = [torch.ones((n - k, 1), dtype=torch.float32) for k in (1, 2, 3)]
        compiled = aot_function(
            lambda q, *r: fn(q, q, q, *r, h, kv, hd, dr, c['qk_l2_clip_threshold'], c['rel_l2_clip_threshold'], c['eps']),
            fw_compiler=make_comp('fw'),
            bw_compiler=make_comp('bw'),
            partition_fn=part,
            decompositions=select_decomp_table(),
        )
        ys = compiled(x, *ws, *sm)
        torch.autograd.grad(sum(y.float().sum() for y in ys), [x, *ws])


if __name__ == '__main__':
    trace_postgrad('STOCK_SLIDE_PRE', M._sliding_attn_pre)
    trace_postgrad('PACKED_SLIDE_PRE', packed_sliding_attn_pre)
    for n, d, h, kv, hd, dr in [(97, 128, 4, 2, 32, 8), (65, 1024, 16, 4, 64, 16)]:
        torch.manual_seed(0)
        shapes = [(h * hd, d), (h * hd,), (kv * hd, d), (4, 1, kv * hd), (kv * hd, d), (4, 1, kv * hd), (h, d), (h * dr, d), (h * dr,)]
        x0 = torch.randn((n, d), dtype=torch.bfloat16, requires_grad=True)
        ws0 = [
            ((torch.randn(s) / math.sqrt(s[1])) if len(s) == 2 else (torch.randn(s) * 0.02 if len(s) == 3 else torch.ones(s))).requires_grad_(True)
            for s in shapes
        ]
        sm = [torch.randint(0, 2, (n - k, 1)).float() for k in (1, 2, 3)]
        ys_s = M._sliding_attn_pre(x0, x0, x0, *ws0, *sm, h, kv, hd, dr, 16.0, 8.0, 1e-6)
        gs = [torch.randn_like(y) for y in ys_s]
        gr_s = torch.autograd.grad(ys_s, [x0, *ws0], gs)
        x1 = x0.detach().clone().requires_grad_(True)
        ws1 = [w.detach().clone().requires_grad_(True) for w in ws0]
        ys_p = packed_sliding_attn_pre(x1, x1, x1, *ws1, *sm, h, kv, hd, dr, 16.0, 8.0, 1e-6)
        gr_p = torch.autograd.grad(ys_p, [x1, *ws1], gs)
        qd, wd, ys_64 = fp64_reference(x0, ws0, sm, h, kv, hd, dr, 16.0, 8.0, 1e-6)
        gr_64 = torch.autograd.grad(ys_64, [qd, *wd], [g.double() for g in gs])
        with torch.inference_mode():
            yi_s = M._sliding_attn_pre(x0.detach(), x0.detach(), x0.detach(), *[w.detach() for w in ws0], *sm, h, kv, hd, dr, 16.0, 8.0, 1e-6)
            yi_p = packed_sliding_attn_pre(x0.detach(), x0.detach(), x0.detach(), *[w.detach() for w in ws0], *sm, h, kv, hd, dr, 16.0, 8.0, 1e-6)
        print(
            f'CPU_PARITY N={n} D={d}: max_fwd={max(rel_l2(a, b) for a, b in zip(ys_p, ys_s)):.6f} '
            f'max_inf={max(rel_l2(a, b) for a, b in zip(yi_p, yi_s)):.6f} '
            f'max_dw={max(rel_l2(a, b) for a, b in zip(gr_p[1:], gr_s[1:])):.6f} '
            f'dx_packed_vs_stock={rel_l2(gr_p[0], gr_s[0]):.6f} '
            f'dx_stock_vs_fp64={rel_l2(gr_s[0], gr_64[0]):.6f} '
            f'dx_packed_vs_fp64={rel_l2(gr_p[0], gr_64[0]):.6f}'
        )
