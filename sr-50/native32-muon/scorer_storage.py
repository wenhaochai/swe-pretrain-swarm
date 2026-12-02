"""CPU check of a narrower output buffer for the native control only."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent / 'recipe'), '/task']
import model as M
import train as T
from nanotb import bpb


class Narrow(M._M):
    @torch.no_grad()
    def logits(self, ids):
        b, n = ids.shape
        cu, mx = M.doc_boundaries(ids)
        cos, sin = [x[:n].repeat(b, 1) for x in self._rope]
        h = self.model.hidden(ids.flatten(), cos, sin, cu, mx)
        w = self.model.lm_head.weight.bfloat16()
        out = torch.empty(b*n, len(w), dtype=h.dtype, device=h.device)
        for i in range(0, b*n, 4096):
            out[i:i+4096] = h[i:i+4096] @ w.T
        return out.view(b, n, -1)


def main(out):
    torch.set_num_threads(1)
    cfg = dict(M.CONFIG, hidden=16, heads=2, kv_heads=2, head_dim=8, layers=1, inter=32)
    net = M.Qwen3(cfg).eval(); net.init_weights(0)
    ref, small = [cls(net, None, torch.device('cpu'), 32768) for cls in (M._M, Narrow)]
    ids = T.load_tokens('/data/train')[:97].astype(np.int64).tolist()
    windows = bpb.plan(len(ids), 32, None, ids[0])
    for lo, hi, _, _ in windows:
        x = torch.tensor([ids[lo:hi]])
        a, b = ref.logits(x), small.logits(x)
        assert b.dtype == torch.bfloat16 and a.dtype == torch.float32 and torch.equal(a, b.float())
    old, new = [bpb.token_bits(s, ids, 'cpu', max_window=32) for s in (ref, small)]
    assert np.array_equal(old, new, equal_nan=True) and np.isfinite(old[1:]).all()
    count = 32768 * cfg['vocab']
    result = dict(device='cpu', windows=len(windows), scored_tokens=len(old)-1, logits_exact=True, bits_exact=True,
                  full_window_output_bytes_fp32=count*4, full_window_output_bytes_bf16=count*2)
    with out.open('x') as f: json.dump(result, f, indent=2); f.write('\n')
    print(result)


if __name__ == '__main__': main(Path(sys.argv[1]))
