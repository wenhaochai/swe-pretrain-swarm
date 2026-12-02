"""Measure local step-zero value alignment on exactly the treatment's incoming activations."""
import inspect
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent / 'recipe'))
import model as M


def probe(lex, plain, layers, measurements):
    def wrapped(*args):
        fields = inspect.signature(lex).bind(*args).arguments
        result = lex(*args)
        ref = plain(**{k: fields[k] for k in inspect.signature(plain).parameters})
        assert all(torch.equal(result[i], ref[i]) for i in (0, 1, 3, 4))
        v, v0 = result[2].float(), ref[2].float()
        cos = F.cosine_similarity(v, v0, dim=-1).flatten()
        measurements.append((next(layers), float(cos.mean()), float(cos.quantile(.05))))
        return result
    return wrapped


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    c = dict(M.CONFIG, hidden=128, inter=384, vocab=512, heads=4, kv_heads=2, head_dim=32,
             seq_len=128, layers=12, loop_start=3, loop_end=9, loop_num_passes=1,
             n_layers_per_attn_res_block=3, loop_gate_rank=16, sliding_window_size=32,
             d_rel=16, rel_extent=64, qk_l2_clip_threshold=2*32**.5, rel_l2_clip_threshold=8.,
             lexmix_mode='boundary8', eos_id=511)
    ids = torch.randint(0, 500, (4, 128), generator=torch.Generator().manual_seed(17))
    ids[:, 59] = 511
    cu, mx = M.doc_boundaries(ids, eos_id=511)
    for seed in (47, 71):
        mdl = M.Inkling2Mini(c).eval(); mdl.init_weights(seed)
        layers = iter([i for i, block in enumerate(mdl.layers) if (i+1)%3 == 0]); obs = []
        M._SLIDE_PRE_LEX = probe(M._sliding_attn_pre_lex, M._sliding_attn_pre, layers, obs)
        M._FULL_PRE_LEX = probe(M._full_attn_pre_lex, M._full_attn_pre, layers, obs)
        mdl.hidden(ids.flatten(), cu, mx)
        assert len(obs) == 4
        print(seed, 'site, mean cosine, p05:', [(i, round(m,5), round(q,5)) for i,m,q in obs])


if __name__ == '__main__':
    main()
