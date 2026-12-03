"""CPU FakeTensor inventory for the v2 normalized MLP with reference short convolution."""
import sys
from pathlib import Path

import torch
from torch._functorch import config
from torch._functorch.aot_autograd import aot_function, make_boxed_func
from torch._functorch.partitioners import min_cut_rematerialization_partition
from torch._inductor.decomposition import select_decomp_table
from torch._subclasses.fake_tensor import FakeTensorMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'kernel-v2-control/job'))
import model as M

M.static_sconv = M._static_sconv_ref


def region(h, g, u, w, c, s, a, b, e):
    return M._mlp_normed_and_sconv(h, g, u, w, c, a, b, e, 4., 25., s)


def partition(joint, args, **kw):
    fw, bw = min_cut_rematerialization_partition(joint, args, compiler='inductor', **kw)
    outputs = next(v for v in fw.graph.nodes if v.op == 'output').args[0]
    saved = [v.meta['val'].untyped_storage() for v in outputs[kw['num_fwd_outputs']:]]
    storage = {v._cdata: v.nbytes() for v in saved}
    def mm(graph):
        return {v.name for v in graph.graph.nodes if v.target == torch.ops.aten.mm.default}
    print('saved MiB', sum(storage.values()) / 2**20, 'forward/backward mm', len(mm(fw)), len(mm(bw)), 'replayed', sorted(mm(fw) & mm(bw)))
    if M.static_sconv is not M._static_sconv_ref:
        from collections import Counter
        fw_ops = {v.name:v.target for v in fw.graph.nodes if v.op == 'call_function'}
        repeated = Counter(str(v.target) for v in bw.graph.nodes if v.op == 'call_function' and fw_ops.get(v.name) == v.target)
        print('forward nodes repeated in backward:', dict(sorted(repeated.items())))
        projections = [v for v in fw.graph.nodes if v.target == torch.ops.aten.mm.default]
        assert len(projections) == 3
        activation = projections[2].args[0]
        print('down-projection input:', activation.name, 'saved:', activation in outputs[kw['num_fwd_outputs']:])
        print('projection inputs gate/up outputs saved:', [v in outputs[kw['num_fwd_outputs']:] for v in projections[:2]])
    return fw, bw


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--opaque', action='store_true')
    if parser.parse_args().opaque:
        import inkling_static_sconv
        M.static_sconv = inkling_static_sconv.static_sconv
    d, i = 1024, 3072
    for n in (32768, 65536):
        shapes = [(n,d),(i,d),(i,d),(d,i),(4,1,d),(d,)] + [(n-k,1) for k in (1,2,3)]
        for budget in (1., .75):
            print('N', n, 'budget', budget)
            with FakeTensorMode(), config.patch(activation_memory_budget=budget):
                xs = [torch.empty(shape, dtype=torch.bfloat16 if j == 0 else torch.float32, requires_grad=j < 6) for j, shape in enumerate(shapes)]
                compiler = lambda graph, _: make_boxed_func(graph.forward)
                f = aot_function(region, fw_compiler=compiler, bw_compiler=compiler, partition_fn=partition, decompositions=select_decomp_table())
                y = f(*xs)
                torch.autograd.grad(y, xs[:6], torch.empty_like(y))
