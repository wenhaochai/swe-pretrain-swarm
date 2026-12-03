"""Synthetic reference geometry. TRITON_INTERPRET=1 OMP_NUM_THREADS=1 python3 -I tests/full_shape.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import lexical
from mtp_gather import gather


torch.manual_seed(55)
v, d, n, k = 32768, 1024, 32768, 3072
rows = torch.randint(v, (v, 3))
targets = torch.randint(v, (n,))
# Keep exact edge cases in the offset path as well as random interior rows.
targets[:2] = torch.tensor([0, v-1])
targets[-3:] = torch.tensor([v-1, 0, v-1])
i2 = torch.topk(torch.rand(n-1), k, sorted=False).indices
i3 = torch.topk(torch.rand(n-2), k, sorted=False).indices
i2[:3] = torch.tensor([0, n-2, 0]); i3[:3] = torch.tensor([n-3, 0, n-3])
with torch.inference_mode():
    for dt in (torch.float32, torch.bfloat16):
        w = torch.randn((v, d), dtype=dt)
        dense = lexical.compose_vocab(w, rows)
        for ids, offset in ((i2, 0), (i3, 0), (i3, 1)):
            actual = gather(w, rows, targets, ids, offset)
            expected = dense.index_select(0, targets.index_select(0, ids + offset))
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        print(f'{dt} V={v} D={d} N={n}: all {3*k*d} selected elements byte-identical', flush=True)
        del w, dense
