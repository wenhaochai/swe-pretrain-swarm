"""Paired 8-rank MLP stage benchmark; not an end-to-end trainer or dev score.

Invoke under torchrun with local source path to the stock model. Fail closed on
any output/gradient mismatch before timing. Every arm consumes the same inputs.
"""
import argparse
from pathlib import Path
import os
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_train_equiv import load_mod


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', required=True, type=Path)
    ap.add_argument('--tokens', type=int, default=32768)
    ap.add_argument('--pairs', type=int, default=6)
    ap.add_argument('--eager', action='store_true')
    a = ap.parse_args()
    if a.tokens < 4 or a.pairs < 2:
        ap.error('need >=4 tokens and >=2 ABBA blocks')
    import torch
    import torch.distributed as dist
    import inkling_packed_mlp_control as C
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', device_id=device)
    try:
        if dist.get_world_size() != 8:
            raise RuntimeError('benchmark requires eight ranks')
        m = load_mod('model', a.model)
        f = m._MLP_POST
        C.patch(m)
        g = m._MLP_POST
        if not a.eager:
            f, g = (torch.compile(fn, fullgraph=True) for fn in (f,g))
        for d,i in ((512,672), (1024,3072)):
            torch.manual_seed(54 + dist.get_rank())
            def inp(shape, scale):
                return (torch.randn(shape,device=device) * scale).requires_grad_()
            n = a.tokens
            ps = [inp((n,d),1), inp((d,),1), inp((i,d),d**-.5), inp((i,d),d**-.5),
                  inp((d,i),i**-.5), inp((4,1,d),.2)]
            masks = m.build_doc_meta(torch.tensor([0,n//2,n],device=device), n, 8192, .1)[-3:]
            dy = torch.randn(n,d,device=device)
            def run(fn):
                y = fn(*ps,*masks,4.,25.,1e-6)
                return (y.detach(), *torch.autograd.grad(y, ps, dy))
            ref, cand = run(f), run(g)
            err = torch.stack([(x-y).abs().max() for x,y in zip(ref,cand,strict=True)])
            del ref, cand
            dist.all_reduce(err, op=dist.ReduceOp.MAX)
            if err.count_nonzero().item():
                raise RuntimeError(f'D={d} mismatch in out,x,ln,wg,wu,wd,conv: {err.tolist()}')
            # Rank rendezvous and reporting reductions are outside timed intervals.
            rows = []
            for _ in range(a.pairs):
                times = []
                for fn in (f,g,g,f):
                    dist.barrier(); torch.cuda.synchronize()
                    start = time.perf_counter()
                    run(fn)
                    torch.cuda.synchronize()
                    times.append(1e3*(time.perf_counter()-start))
                slowest = torch.tensor(times, device=device, dtype=torch.float64)
                dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
                rows.append(slowest.tolist())
            if dist.get_rank() == 0:
                diffs = [(r[0]+r[3]-r[1]-r[2])/2 for r in rows]
                print(dict(scope='MLP stage fwd+bwd only', D=d,I=i,N=n, ranks=8,
                           compile=not a.eager, abba_ms=rows,
                           median_paired_ms_saved=statistics.median(diffs)), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
