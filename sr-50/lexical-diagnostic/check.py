"""CPU diagnostic only. Pass a train-only tokenizer JSON; no artifacts are written."""
import argparse
import base64
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'hybridlex-1h'))
from lexical import links


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tokenizer', type=Path)
    args = p.parse_args()
    tok = json.loads(args.tokenizer.read_bytes())
    pieces = [b''] * tok['vocab_size']
    for i, s in enumerate(tok['tokens_b64']):
        if s is not None:
            pieces[i] = base64.b64decode(s)
    for s, i in tok['special_tokens'].items():
        pieces[i] = s.encode()
    edges = links(pieces)
    if not edges:
        p.error('tokenizer has no linked rows')
    i, j, coeff = zip(*edges)
    ix = sorted(set(i))
    torch.set_num_threads(1)
    torch.manual_seed(1337)
    for width, dtype in [(1024, torch.float32), (64, torch.float64)]:
        a = torch.sparse_coo_tensor([i, j], torch.tensor(coeff, dtype=dtype), (len(pieces), len(pieces))).coalesce()
        z = torch.nn.init.trunc_normal_(torch.empty(len(pieces), width, dtype=dtype))
        w0 = z / width
        if width == 1024:
            ordinary = torch.sparse.addmm(w0, a, w0)
            cosine = torch.nn.functional.cosine_similarity(ordinary[ix], z[ix])
            print(f'{len(edges)} edges, {len(ix)} linked rows; mean/min cosine: {cosine.mean():.8f}/{cosine.min():.8f}')
            continue
        w = w0.clone().requires_grad_()
        effective = torch.sparse.addmm(w, a, w - w0)
        assert torch.equal(effective, w0)
        g = torch.randn_like(w)
        effective.backward(g)
        reference = torch.sparse.addmm(g, a.t(), g)
        torch.testing.assert_close(w.grad, reference, rtol=1e-14, atol=1e-14)
        print('centered init exact; max gradient error:', (w.grad - reference).abs().max().item())


if __name__ == '__main__':
    main()
