"""Reduced CPU BF16 parity for the normalized MLP partition, not CUDA lowering."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trace import torch, config, aot_function, make_boxed_func, min_cut_rematerialization_partition, select_decomp_table, region

n, d, i = 97, 32, 96
torch.manual_seed(54)
xs = [torch.randn(shape, dtype=torch.bfloat16 if j == 0 else torch.float32).requires_grad_()
      for j, shape in enumerate([(n,d), (i,d), (i,d), (d,i), (4,1,d), (d,)])]
seg = torch.arange(n) // 13
args = (*xs, *((seg[k:] == seg[:-k]).float()[:,None] for k in (1,2,3)))
tangent = torch.randn(n,d)
def evaluate(f):
    y = f(*args)
    return (y.detach(), *torch.autograd.grad(y, xs, tangent))

refs = evaluate(region)
compiler = lambda g, _: make_boxed_func(g.forward)
for budget in (1., .75):
    with config.patch(activation_memory_budget=budget):
        f = aot_function(region, fw_compiler=compiler, bw_compiler=compiler,
                         partition_fn=lambda g,a,**kw: min_cut_rematerialization_partition(g,a,compiler='inductor',**kw),
                         decompositions=select_decomp_table())
        vals = evaluate(f)
        errors = [(y.float()-r.float()).norm().item()/max(r.float().norm().item(),1e-12) for y,r in zip(vals,refs)]
        print(budget, 'relative L2 (output,h,gate,up,down,conv,scale):', errors)
        assert all(e <= .003 for e in errors)
