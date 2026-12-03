"""CPU FakeTensor AOT trace for stock v2 sliding-attention pre-projection and attention post-projection."""
from collections import Counter
import sys
from pathlib import Path

import torch
from torch._functorch import config
from torch._functorch.aot_autograd import aot_function, make_boxed_func
from torch._functorch.partitioners import min_cut_rematerialization_partition
from torch._inductor.decomposition import select_decomp_table
from torch._subclasses.fake_tensor import FakeTensorMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'kernel-v2-control/job'))
import inkling_sconv
import inkling_static_sconv
import model as M

M.static_sconv = inkling_static_sconv.static_sconv
inkling_sconv.patch(M)
COMPILER = lambda graph, _: make_boxed_func(graph.forward)


def inspect_partition(label):
    def partition(joint, args, **kw):
        fw, bw = min_cut_rematerialization_partition(joint, args, compiler='inductor', **kw)
        outputs = next(v for v in fw.graph.nodes if v.op == 'output').args[0]
        saved_nodes = outputs[kw['num_fwd_outputs']:]
        storage = {v.meta['val'].untyped_storage()._cdata: v.meta['val'].untyped_storage().nbytes() for v in saved_nodes}
        mm = lambda g: [v for v in g.graph.nodes if v.target == torch.ops.aten.mm.default]
        fw_mm, bw_mm = mm(fw), mm(bw)
        fw_names, bw_names = {v.name for v in fw_mm}, {v.name for v in bw_mm}
        fw_ops = {v.name: v.target for v in fw.graph.nodes if v.op == 'call_function'}
        repeated = Counter(
            str(v.target) for v in bw.graph.nodes if v.op == 'call_function' and fw_ops.get(v.name) == v.target
        )
        extra = ''
        if label == 'ATTN_POST':
            assert len(fw_mm) == 2
            extra = f' wo_input_saved={fw_mm[1].args[0] in saved_nodes}'
        print(
            f'{label}: saved_MiB={sum(storage.values()) / 2**20:.4f} '
            f'fw_mm={len(fw_mm)} bw_mm={len(bw_mm)} replayed_mm={sorted(fw_names & bw_names)}{extra} '
            f'repeated={dict(sorted(repeated.items()))}'
        )
        return fw, bw
    return partition


if __name__ == '__main__':
    c = M.CONFIG
    n = 32768
    d, h, kv, hd, dr = c['hidden'], c['heads'], c['kv_heads'], c['head_dim'], c['d_rel']
    qk_clip, rel_clip, eps = c['qk_l2_clip_threshold'], c['rel_l2_clip_threshold'], c['eps']
    for budget in (1.0, 0.75):
        print(f'=== budget={budget} ===')
        with FakeTensorMode(), config.patch(activation_memory_budget=budget):
            x = torch.empty((n, d), dtype=torch.bfloat16, requires_grad=True)
            ws = [
                torch.empty(s, dtype=torch.float32, requires_grad=True)
                for s in [(h * hd, d), (h * hd,), (kv * hd, d), (4, 1, kv * hd), (kv * hd, d), (4, 1, kv * hd), (h, d), (h * dr, d), (h * dr,)]
            ]
            sm = [torch.ones((n - k, 1), dtype=torch.float32) for k in (1, 2, 3)]
            slide = aot_function(
                lambda q, *r: M._sliding_attn_pre(q, q, q, *r, h, kv, hd, dr, qk_clip, rel_clip, eps),
                fw_compiler=COMPILER,
                bw_compiler=COMPILER,
                partition_fn=inspect_partition('SLIDE_PRE'),
                decompositions=select_decomp_table(),
            )
            ys = slide(x, *ws, *sm)
            torch.autograd.grad(sum(y.float().sum() for y in ys), [x, *ws])

            q_in = torch.empty((n, d), dtype=torch.bfloat16, requires_grad=True)
            k_in = torch.empty((n, d), dtype=torch.bfloat16, requires_grad=True)
            v_in = torch.empty((n, d), dtype=torch.bfloat16, requires_grad=True)
            fws = [
                torch.empty(s, dtype=torch.float32, requires_grad=True)
                for s in [
                    (h * hd, d), (h * hd,),
                    (kv * hd, d), (4, 1, kv * hd), (kv * 4, d),
                    (kv * hd, d), (4, 1, kv * hd), (kv * 4, d),
                    (h, d), (h * dr, d), (h * dr,),
                ]
            ]
            ls = torch.ones((n,), dtype=torch.float32)
            full = aot_function(
                lambda *a: M._full_attn_pre(*a, h, kv, hd, dr, qk_clip, rel_clip, eps),
                fw_compiler=COMPILER,
                bw_compiler=COMPILER,
                partition_fn=inspect_partition('FULL_PRE'),
                decompositions=select_decomp_table(),
            )
            ys_f = full(q_in, k_in, v_in, *fws, ls, *sm)
            torch.autograd.grad(sum(y.float().sum() for y in ys_f), [q_in, k_in, v_in, *fws])

            ao = torch.empty((n, h, hd), dtype=torch.bfloat16, requires_grad=True)
            qi = torch.empty((n, d), dtype=torch.bfloat16, requires_grad=True)
            ap = [torch.empty(s, dtype=torch.float32, requires_grad=True) for s in [(h * hd, d), (d, h * hd), (4, 1, d), (d,)]]
            post = aot_function(
                M._attn_out_and_sconv,
                fw_compiler=COMPILER,
                bw_compiler=COMPILER,
                partition_fn=inspect_partition('ATTN_POST'),
                decompositions=select_decomp_table(),
            )
            y = post(ao, qi, *ap[:3], *sm, ap[3])
            torch.autograd.grad(y.sum(), [ao, qi, *ap])
