"""Does caching the compiled post-MLP's GEMMs actually remove backward work?

Run on CPU (--backend aot_eager) or a GPU (--device cuda --backend inductor).
Use --rows/--width for a larger shape. Profiler counts are not a speed estimate.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import torch
from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts


def main(args):
    spec = importlib.util.spec_from_file_location('m', args.source / 'model.py')
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    torch.manual_seed(55); torch.set_num_threads(1)
    dev = torch.device(args.device)
    n, d, i = args.rows, args.width, 3 * args.width
    weights = [torch.randn(s, device=dev).mul_(.1).requires_grad_() for s in
               [(n,d), (d,), (i,d), (i,d), (d,i), (4,1,d)]]
    seg = torch.arange(n, device=dev) // 17
    mask = [(seg[:-j] == seg[j:])[:,None] for j in (1,2,3)]
    target = torch.randn(n,d,device=dev)
    fn = torch.compile(m._mlp_and_sconv, backend=args.backend)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if dev.type == 'cuda':
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    def loss(keep):
        kw = dict(context_fn=lambda: create_selective_checkpoint_contexts([torch.ops.aten.mm.default])) if keep else {}
        return (checkpoint(fn,*weights,*mask,4.,25.,1e-6,use_reentrant=False,**kw) * target).sum()

    rows = []
    for keep in (False, True):
        for w in weights:
            w.grad = None
        loss(keep).backward()
        for w in weights:
            w.grad = None
        val = loss(keep)
        if dev.type == 'cuda':
            torch.cuda.synchronize(dev)
        print(f'TRACE_BEGIN selective={keep}', flush=True)
        with torch.profiler.profile(activities=activities) as p:
            val.backward()
            if dev.type == 'cuda':
                torch.cuda.synchronize(dev)
        print(f'TRACE_END selective={keep}', flush=True)
        # CPU events represent dispatcher ops. GPU events retain actual generated kernel names;
        # don't classify unknown fused kernels as GEMMs, or infer FLOPs from an op count.
        counts = {e.key:e.count for e in p.key_averages() if e.key.startswith(('aten::mm','aten::bmm','aten::addmm'))}
        from collections import Counter
        kernels = Counter(e.name for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA)
        state = [val.detach(), *(w.grad.detach().clone() for w in weights)]
        if not keep:
            ref = state
        delta = [float((a-b).abs().max()) for a,b in zip(state,ref)]
        rows.append(dict(selective=keep, backward_ops=counts, gpu_kernels=kernels, max_deltas=delta))
    print(json.dumps(dict(device=str(dev), backend=args.backend, rows=n, width=d, arms=rows), indent=2))
    if dev.type == 'cpu':
        assert not any(delta)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path); p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    p.add_argument('--backend', choices=['aot_eager','inductor'], default='inductor')
    p.add_argument('--rows',type=int,default=64); p.add_argument('--width',type=int,default=32)
    main(p.parse_args())
