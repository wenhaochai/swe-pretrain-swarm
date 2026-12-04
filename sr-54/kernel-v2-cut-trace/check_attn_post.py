"""CPU AOT partition trace and boxed-graph BF16 VJP/inference parity for v2 _ATTN_POST.

Note: CPU container has no g++ for Inductor C++ codegen; make_boxed_func evaluates
the exact min_cut_rematerialization_partition forward/backward FX graphs on CPU,
not Inductor/Triton GPU lowering.
"""
import sys
from pathlib import Path

import torch
from torch._functorch import config
from torch._functorch.aot_autograd import aot_function, make_boxed_func
from torch._functorch.partitioners import min_cut_rematerialization_partition
from torch._inductor.decomposition import select_decomp_table
from torch._subclasses.fake_tensor import FakeTensorMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'kernel-v2-control/job'))
import inkling_static_sconv
import model as M

M.static_sconv = inkling_static_sconv.static_sconv
COMPILER = lambda g, _: make_boxed_func(g.forward)


def trace_shape(n: int) -> None:
    c = M.CONFIG
    d, h, hd = c['hidden'], c['heads'], c['head_dim']
    for budget in (1.0, 0.75):
        def part(joint, args, **kw):
            fw, bw = min_cut_rematerialization_partition(joint, args, compiler='inductor', **kw)
            saved = next(v for v in fw.graph.nodes if v.op == 'output').args[0][kw['num_fwd_outputs']:]
            st = {v.meta['val'].untyped_storage()._cdata: v.meta['val'].untyped_storage().nbytes() for v in saved}
            mm = lambda g: [v for v in g.graph.nodes if v.target == torch.ops.aten.mm.default]
            fw_mm, bw_mm = mm(fw), mm(bw)
            assert len(fw_mm) == 2
            print(
                f'ATTN_POST N={n} budget={budget}: saved_MiB={sum(st.values()) / 2**20:.4f} '
                f'fw_mm={len(fw_mm)} bw_mm={len(bw_mm)} wo_input_saved={fw_mm[1].args[0] in saved}'
            )
            return fw, bw

        with FakeTensorMode(), config.patch(activation_memory_budget=budget):
            ao = torch.empty((n, h, hd), dtype=torch.bfloat16, requires_grad=True)
            qi = torch.empty((n, d), dtype=torch.bfloat16, requires_grad=True)
            ap = [torch.empty(s, dtype=torch.float32, requires_grad=True) for s in [(h * hd, d), (d, h * hd), (4, 1, d), (d,)]]
            sm = [torch.ones((n - k, 1), dtype=torch.float32) for k in (1, 2, 3)]
            fn = aot_function(
                M._attn_out_and_sconv,
                fw_compiler=COMPILER,
                bw_compiler=COMPILER,
                partition_fn=part,
                decompositions=select_decomp_table(),
            )
            y = fn(ao, qi, *ap[:3], *sm, ap[3])
            torch.autograd.grad(y.sum(), [ao, qi, *ap])


def check_boxed_cpu_parity() -> None:
    torch.manual_seed(54)
    nr, dr, hr, hdr = 97, 128, 4, 32
    ao0 = torch.randn((nr, hr, hdr), dtype=torch.bfloat16, requires_grad=True)
    qi0 = torch.randn((nr, dr), dtype=torch.bfloat16, requires_grad=True)
    ap0 = [torch.randn(s, dtype=torch.float32, requires_grad=True) for s in [(hr * hdr, dr), (dr, hr * hdr), (4, 1, dr), (dr,)]]
    seg = torch.arange(nr) // 13
    smr = [(seg[k:] == seg[:-k]).float()[:, None] for k in (1, 2, 3)]
    tang = torch.randn((nr, dr), dtype=torch.float32)

    def eval_fn(fn):
        xs = [t.detach().clone().requires_grad_(True) for t in [ao0, qi0, *ap0]]
        y = fn(xs[0], xs[1], xs[2], xs[3], xs[4], *smr, xs[5])
        grads = torch.autograd.grad(y, xs, tang)
        with torch.inference_mode():
            xi = [t.detach().clone() for t in [ao0, qi0, *ap0]]
            smi = [s.detach().clone() for s in smr]
            assert xi[0].is_inference()
            yi = fn(xi[0], xi[1], xi[2], xi[3], xi[4], *smi, xi[5])
        return (y.detach(), *grads, yi.detach().clone())

    eager_ref = eval_fn(M._attn_out_and_sconv)
    results = {}
    for budget in (1.0, 0.75):
        saved_bytes = []

        def part(joint, args, **kw):
            fw, bw = min_cut_rematerialization_partition(joint, args, compiler='inductor', **kw)
            saved = next(v for v in fw.graph.nodes if v.op == 'output').args[0][kw['num_fwd_outputs']:]
            st = {v.meta['val'].untyped_storage()._cdata: v.meta['val'].untyped_storage().nbytes() for v in saved}
            saved_bytes.append(sum(st.values()))
            return fw, bw

        with config.patch(activation_memory_budget=budget):
            fn = aot_function(
                M._attn_out_and_sconv,
                fw_compiler=COMPILER,
                bw_compiler=COMPILER,
                partition_fn=part,
                decompositions=select_decomp_table(),
            )
            results[budget] = eval_fn(fn)
        errs = [float((a.double() - b.double()).norm() / (b.double().norm() + 1e-30)) for a, b in zip(results[budget], eager_ref)]
        print(f'CPU_BOXED_PARITY N={nr} D={dr} budget={budget}: saved_bytes={saved_bytes} rel_l2_vs_eager={errs}')
        assert all(e <= 0.003 for e in errs), errs

    assert results[1.0] and results[0.75]
    errs_pair = [float((a.double() - b.double()).norm() / (b.double().norm() + 1e-30)) for a, b in zip(results[0.75], results[1.0])]
    print('CPU_BOXED_PARITY 0.75_vs_1.0 (fwd, d_ao, d_qi, d_wog, d_wo, d_sconv, d_scale, inf):', errs_pair)
    assert all(e <= 0.003 for e in errs_pair), errs_pair


if __name__ == '__main__':
    trace_shape(32768)
    trace_shape(65536)
    check_boxed_cpu_parity()
