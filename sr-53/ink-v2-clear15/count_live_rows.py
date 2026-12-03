"""Map synthetic 12-layer data_ref v2 backward coverage to full-width 8-rank gradient row sizes."""
from collections import Counter
from pathlib import Path
import sys

import torch
import torch.nn.functional as F


def matrices(m):
    return {name: p for name, p in m.named_parameters() if name.startswith('layers.') and p.ndim == 2}


def main(source):
    sys.path.insert(0, str(source))
    import model as M
    with torch.device('meta'):
        full = matrices(M.Inkling2Mini(M.CONFIG))
    shapes = {name: tuple(sorted(p.shape)) for name, p in full.items()}
    counts = Counter(shapes.values())
    tail = sum(((-n) % 8) * a * b * 4 for (a, b), n in counts.items())
    whole = sum((n + ((-n) % 8)) * a * b * 4 for (a, b), n in counts.items())
    torch.set_num_threads(1)
    cfg = dict(M.CONFIG, hidden=64, inter=192, heads=4, kv_heads=1, head_dim=16, vocab=128,
               bos_id=126, eos_id=127, d_rel=8, rel_extent=17, sliding_window_size=16, seq_len=32)
    m = M.Inkling2Mini(cfg)
    m.init_weights(53)
    small = matrices(m)
    assert shapes.keys() == small.keys()
    ids = torch.arange(32)
    ids[11] = 127
    cu = torch.tensor([0, 12, 32], dtype=torch.int32)
    for ckpt in (False, True):
        m.zero_grad(set_to_none=True)
        m.c['checkpoint_loop'] = ckpt
        h = m.hidden(ids, cu, 20)
        F.cross_entropy(F.linear(h.float(), m.lm_head.weight), ids.roll(-1)).backward()
        missing = [name for name, p in small.items() if p.grad is None]
        skipped = sum(a * b * 4 for name, (a, b) in shapes.items() if counts[a, b] % 8 and name not in missing)
        print(dict(checkpoint=ckpt, matrices=len(shapes), buckets=dict(sorted(counts.items())),
                   missing=missing, whole_clear_bytes=whole, tail_bytes=tail, avoided_clear_bytes=skipped))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
