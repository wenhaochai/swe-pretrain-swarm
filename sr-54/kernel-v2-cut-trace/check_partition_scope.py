"""Does lazy Dynamo -> AOT actually reach the selected min-cut budget? CPU, FX execution only."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trace import M, torch, config, make_boxed_func, min_cut_rematerialization_partition, select_decomp_table
from torch._dynamo.backends.common import aot_autograd
from gate import check


def arm(budget, records, opaque=False):
    def partition(gm, args, *, num_fwd_outputs, **kw):
        actual = config.activation_memory_budget
        assert actual == budget, (actual, budget)
        fw, bw = min_cut_rematerialization_partition(gm, args, compiler='inductor', num_fwd_outputs=num_fwd_outputs, **kw)
        if opaque:
            for gm, op in ((fw, torch.ops.sr54.static_sconv.default),
                           (bw, torch.ops.sr54.static_sconv_bwd.default)):
                assert sum(n.target == op for n in gm.graph.nodes) == 1
        saved = next(n for n in fw.graph.nodes if n.op == 'output').args[0][num_fwd_outputs:]
        stores = [n.meta['val'].untyped_storage() for n in saved]
        records.append((actual, sum({s._cdata:s.nbytes() for s in stores}.values())))
        return fw, bw
    boxed = lambda gm, inputs: make_boxed_func(gm.forward)
    inner = aot_autograd(fw_compiler=boxed, bw_compiler=boxed, inference_compiler=boxed,
                         partition_fn=partition, decompositions=select_decomp_table())
    def backend(gm, inputs):
        with config.patch(activation_memory_budget=budget):
            return inner(gm, inputs)
    return torch.compile(M._mlp_normed_and_sconv, backend=backend, fullgraph=True, dynamic=False)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--opaque', action='store_true', help='use the stock custom convolution with its CPU implementation')
    opaque = parser.parse_args().opaque
    if opaque:
        import inkling_static_sconv
        M.static_sconv = inkling_static_sconv.static_sconv
    initial = config.activation_memory_budget
    records = [[], []]
    a, b = [arm(budget, r, opaque) for budget, r in zip((1., .75), records)]
    print('relative L2:', check(a, b, 'cpu'))
    print('partition (observed budget, bytes saved including inputs):', records)
    assert config.activation_memory_budget == initial
    assert all(len(r) == 1 for r in records)
