"""Inference-only synthetic raw-channel prototype. No archive changes. CPU timing only."""
import sys
import time
import statistics
from pathlib import Path

import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pointer import _agreement, _grouped_votes, _raw_groups


def direct(w, emit, V):
    out = w.new_zeros(len(w), V).scatter_add_(1, emit.expand(len(w), -1), w)
    gap = out.amax(1) - w.amax(1)
    # Nonnegative fp32 probabilities. A conservative roundoff margin for two
    # summations of at most T entries (plus subtractions), for T <= 32768.
    # GPU scatter is not deterministic: this margin protects the binary flag,
    # not exact per-vocabulary probabilities. Never use this as an audit pass.
    edge = (gap - .10).abs() <= (4*w.size(1)+4)*torch.finfo(w.dtype).eps
    flag = gap >= .10
    if edge.any():
        sub = w[edge]
        _, raw = _grouped_votes(sub, _raw_groups(emit))
        flag[edge] = _agreement(sub, raw)
    return out, flag, edge


@torch.inference_mode()
def run(T=32768, Q=128, V=32768):
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(51)
    emit = torch.randint(12,V,(T,),generator=g)
    emit[:3] = torch.tensor([4,4,5]); groups = _raw_groups(emit)
    for boundary_rows in (0, 4, 128):
        # Three modes: confident low, confident high, and just around threshold.
        w = torch.rand(Q,T,generator=g)*1e-10
        w[::2, :3] = torch.tensor([.4,.4,.2]); w[1::2, :3] = torch.tensor([.05,.05,.90])
        if boundary_rows:
            k = torch.arange(boundary_rows)%3-1
            w[:boundary_rows,0] = .45; w[:boundary_rows,1] = .10 + 1e-5*k
            w[:boundary_rows,2] = .45 - 1e-5*k
        w /= w.sum(1,keepdim=True)
        def grouped():
            tokens, raw = _grouped_votes(w, groups)
            return w.new_zeros(Q,V).index_copy_(1,tokens,raw), _agreement(w,raw)
        ref, flag = grouped(); out, candidate, edge = direct(w,emit,V)
        assert torch.equal(flag, candidate) and int(edge.sum()) == boundary_rows
        torch.testing.assert_close(out,ref,rtol=1e-5,atol=1e-7)
        a,b=[],[]
        for i in range(7):
            funcs=[(a,grouped),(b,lambda:direct(w,emit,V))]
            for times,fn in (funcs if i%2==0 else reversed(funcs)):
                start=time.perf_counter(); fn(); times.append((time.perf_counter()-start)*1e3)
        print(f'ambiguous={int(edge.sum())}/{Q} grouped_ms={statistics.median(a):.2f} guarded_scatter_ms={statistics.median(b):.2f}')


if __name__=='__main__':
    run()
