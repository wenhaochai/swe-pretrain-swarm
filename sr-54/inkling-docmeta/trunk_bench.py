"""Matched reduced CPU trunk; python -I trunk_bench.py reference_model_dir."""
import copy
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path[:0] = [sys.argv[1], str(Path(__file__).resolve().parent)]
import model as ref
from docmeta import build_doc_meta


def main():
    torch.set_num_threads(1)
    torch.manual_seed(5454)
    c = dict(ref.CONFIG, vocab=256, hidden=48, inter=96, heads=4, kv_heads=2,
             head_dim=12, layers=7, loop_start=2, loop_end=6, loop_num_passes=2,
             n_layers_per_attn_res_block=2, d_rel=8, rel_extent=32,
             sliding_window_size=32, log_scaling_n_floor=8, loop_gate_rank=8)
    a = ref.Inkling2Mini(c)
    a.init_weights(5454)
    models = [a, copy.deepcopy(a)]
    opts = [torch.optim.SGD(m.parameters(), lr=.01) for m in models]
    fns = [ref.build_doc_meta, build_doc_meta]
    cu = torch.tensor([0, 1, 9, 45, 64, 128], dtype=torch.int32)
    times = [[], []]
    losses = []
    for step in range(36):
        tokens = torch.randint(c['vocab'], (129,))
        pair = []
        for j in (step % 2, 1 - step % 2):
            m, opt = models[j], opts[j]
            ref.build_doc_meta = fns[j]
            start = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cpu', dtype=torch.bfloat16):
                h = m.hidden(tokens[:-1], cu)
                loss = F.cross_entropy(m.lm_head(h).float(), tokens[1:])
            loss.backward()
            opt.step()
            elapsed = time.perf_counter() - start
            if step >= 4:
                times[j].append(elapsed)
            pair.append(loss.item())
        assert pair[0] == pair[1] and torch.isfinite(loss), (step, pair)
        losses.append(pair[0])
    for p, q in zip(*[m.parameters() for m in models]):
        assert torch.equal(p, q)
    a, b = map(statistics.median, times)
    print(f'36 losses and all end weights exact; first/last CE={losses[0]:.8f}/{losses[-1]:.8f}')
    print(f'CPU median steps/s ref={1/a:.4f} expand={1/b:.4f} ratio={a/b:.4f}')
    print('paired median ms (ref-expand):', statistics.median((x-y)*1000 for x,y in zip(*times)))


if __name__ == '__main__':
    main()
