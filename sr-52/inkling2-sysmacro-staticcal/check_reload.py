"""Compare the real padded calibration path with unpadded reloaded scorer logits."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

recipe = Path(__file__).resolve().parent / 'recipe'
sys.path.insert(0, str(recipe))
import train as T


def score_load(root):
    spec = importlib.util.spec_from_file_location('score_candidate', recipe / 'model.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert 'score_candidate' not in sys.modules
    return m.load(str(root), 'cpu')


@torch.no_grad()
def check(root):
    M = T.M
    spec = {s: 256+i for i,s in enumerate(T.CANONICAL_SPECIALS)}
    macro_id = 256 + len(spec)
    body = 'example system body'
    tok = M.CopyTikTok(M.COPY_BPE_PAT, {bytes([i]): i for i in range(256)}, spec,
                       macro_id+1, 256, 257, {body: macro_id})
    tok.save(str(root / 'custom_tok.json'))
    cfg = dict(M.CONFIG, vocab=tok.vocab_size, bos_id=256, eos_id=257, hidden=32, inter=64,
               heads=4, kv_heads=2, head_dim=8, d_rel=4, seq_len=192, layers=6, rel_extent=32,
               sliding_window_size=48, n_layers_per_attn_res_block=3, loop_start=3, loop_end=6,
               loop_num_passes=1)
    model = M.Inkling2Mini(cfg).eval()
    model.init_weights(5218)
    (root / 'config.json').write_text(json.dumps({'model': cfg}))
    torch.save(model.state_dict(), root / 'model.pt')
    raw = score_load(root)
    prefix = raw.tokenize(M.SYSTEM_HEADER + body + T.CANONICAL_SPECIALS[4])
    assert macro_id in prefix
    rng = np.random.default_rng(5218)
    docs, cats = [], []
    for n in [192, 155, 119, 83]:
        ids = rng.integers(0, 256, size=n, dtype=np.int64)
        ids[:len(prefix)] = prefix
        ids[-1] = tok.eos_id
        cat = np.resize([6, 7, 6, 2], n)
        cat[:len(prefix)] = 1
        # Deliberately mark the first token as a target: it must be skipped.
        cat[0] = 7
        docs.append(ids); cats.append(cat)
    offsets = np.cumsum([0] + list(map(len,docs)))
    stats = torch.zeros(len(T.CAL_SCALES)+1, dtype=torch.float64)
    T.eval_static_val_bpb(model, tok, np.concatenate(docs), np.concatenate(cats),
                          np.column_stack([offsets[:-1], offsets[1:]]), list(range(4)),
                          192, torch.device('cpu'), 0, 1, False, max_windows=1, cal_stats=stats)
    def selected(wrapper):
        logits, targets = [], []
        for ids, cat in zip(docs,cats):
            mask = np.isin(cat[1:], [6,7])
            logits.append(wrapper.logits(torch.from_numpy(ids[None]))[0,:-1][mask])
            targets.append(torch.from_numpy(ids[1:][mask]))
        return torch.cat(logits), torch.cat(targets)
    z, y = selected(raw)
    costs = torch.stack([F.cross_entropy(z.double()*s, y, reduction='sum') for s in T.CAL_SCALES])
    assert stats[-1] == len(y) >= 256
    torch.testing.assert_close(stats[:-1], costs, rtol=1e-6, atol=1e-4)
    scale = T.select_cal_scale(stats.numpy())
    assert scale == T.CAL_SCALES[costs.argmin()] and scale != 1
    model.lm_head.weight.mul_(scale)
    torch.save(model.state_dict(), root / 'model.pt')
    frozen = score_load(root)
    for k,v in raw.model.state_dict().items():
        torch.testing.assert_close(frozen.model.state_dict()[k], v*scale if k=='lm_head.weight' else v, rtol=0, atol=0)
    folded, y2 = selected(frozen)
    assert torch.equal(y,y2)
    torch.testing.assert_close(folded, z*scale, rtol=1e-5, atol=2e-6)
    print(f'docs=4 targets={len(y)} scale={scale} max_grid_nll_error={(stats[:-1]-costs).abs().max():.8f} max_fold_logit_error={(folded-z*scale).abs().max():.8f}')


if __name__ == '__main__':
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as root:
        check(Path(root))
