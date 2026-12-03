"""TRITON_INTERPRET=1 python3 -I tests/selected.py; synthetic inputs only."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import lexical
from mtp_gather import gather


torch.manual_seed(55)
checks = 0
for d, v, k in [(7, 13, 0), (13, 17, 11), (128, 67, 15), (1024, 103, 19)]:
    for dt in (torch.float32, torch.bfloat16):
        w = torch.randn(d, v, dtype=dt).T
        rows = torch.randint(v // 2 + 1, (3, v)).T
        t = torch.randint(v, (31,))
        idx = torch.randint(29, (k,))
        for mode in (False, True):
            with torch.inference_mode(mode):
                dense = lexical.compose_vocab(w, rows)
                for off in (0, 1):
                    ref = dense[t[idx + off]]
                    val = gather(w, rows, t, idx, off)
                    assert torch.equal(ref.view(torch.uint8), val.view(torch.uint8))
                    checks += 1
print(f'{checks} selected embedding tensors byte-identical')
