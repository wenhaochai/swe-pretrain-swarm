"""Isolate batch shape versus document content in the reduced-width CPU model."""
import os
import sys
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES='', NANOTB_TRITON_CPU='0', NANOTB_CPU_BF16_TEST='0')
sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
import torch
import model as M


def main():
    torch.set_num_threads(1)
    torch.manual_seed(45)
    c = dict(M.CONFIG, layers=20, hidden=32, heads=4, kv_heads=4, mlp_dim=64,
             vocab=265, bos_id=263, eos_id=264, eot_id=262, seq_len=128)
    net = M.MHGAU(c).eval()
    cos, sin = M.rope_tables(128, c['rope_dim'], c['rope_theta'], 'cpu')

    def run(ids):
        seq = torch.tensor([ids]); cu, mx, pos, dk = M.doc_boundaries_and_pos(seq, c['eos_id'])
        flat = seq.flatten()
        return net.hidden(flat, cos[pos], sin[pos], dk, cu, mx, log_pos=torch.log1p(pos.float()/16),
                          sink_local=(~dk)|(flat==c['eot_id']))

    doc = list(b'second ab ab')
    def compare():
        solo = run(doc); prior = shape = 0.
        for n in (4, 5, 6, 7):
            packed = run([97]*n + [264] + doc)[n+1:]
            edited = run([122]*n + [264] + doc)[n+1:]
            prior = max(prior, (packed-edited).abs().max().item())
            shape = max(shape, (packed-solo).abs().max().item())
        return prior, shape

    linear = torch.nn.functional.linear
    def row_linear(x, w, b=None):
        if x.ndim != 2 or x.size(0) <= 1:
            return linear(x, w, b)
        return torch.cat([linear(row[None], w, b) for row in x])

    with torch.no_grad():
        original = compare()
        try:
            torch.nn.functional.linear = row_linear
            rowwise = compare()
        finally:
            torch.nn.functional.linear = linear
    print('stock prior_edit,packed_vs_solo:', original, 'rowwise:', rowwise)
    assert original[0] == rowwise[0] == 0 and rowwise[1] < 2e-5

if __name__ == '__main__':
    main()
