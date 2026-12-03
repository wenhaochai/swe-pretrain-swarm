"""CPU-only synthetic initialization probe, no fitted objects or data reads."""
import hashlib
import math
import sys
from pathlib import Path
import torch

root = Path('/workspace/inkling2-hydra-preflightfix46')
for name, expected in {
    'model':'1c9ce67b824bb649a9a05e2a9e3075905c198358d0ddd2b4fcfc202ae1466456',
    'inkling_sconv':'85aae8ad15d032961ed3e50b52974ebe1cbe623331fd202e332c217d6d8d6c13',
    'inkling_attn_fused':'a2b4dfac45228ee62056b6f47f08f31e273bce0ac56dc58c1b60b86233abefa8',
    'inkling_attnres':'f91090c6adf28850ab3396275995d1fe7bb36477d205428e8647c40f41275f37'}.items():
    assert hashlib.sha256((root/(name+'.py')).read_bytes()).hexdigest() == expected
sys.path.insert(0,str(root))
import model


@torch.inference_mode(False)
@torch.no_grad()
def probe(width, seed, ids):
    # No train or parameter update. Row permutation is the only intervention.
    cfg = dict(vocab=2048, eos_id=2047, bos_id=2046, seq_len=64, hidden=width, inter=3*width,
               heads=width//16, kv_heads=1, head_dim=16, layers=6, rel_extent=32, d_rel=8,
               sliding_window_size=32, ngram_dim=160, ngram_rows=4096)
    m = model.Inkling2Mini(cfg); m.init_weights(seed); m.eval()
    read = model._M(m,None,'cpu',64).eval()
    w = m.lm_head.weight
    assert w.data_ptr()!=m.embed.weight.data_ptr()
    torch.testing.assert_close(w,m.embed.weight*math.sqrt(width),rtol=2e-7,atol=1e-7)
    zs = []
    for arm in ('aligned','rotated'):
        if arm=='rotated': w.copy_(w.roll(1,0))
        # CPU attention forms a dense square over flattened positions: call per row.
        z=torch.cat([read.logits(row[None]) for row in ids]);zs.append(z)
        if arm=='rotated': torch.testing.assert_close(z,zs[0].roll(1,-1),atol=1e-6,rtol=0)
        lp=z.double().log_softmax(-1); own=lp.gather(-1,ids.unsqueeze(-1)).squeeze(-1)
        # First 2046 classes form a permutation in each complete cycle of the input generator.
        # Ask whether it predicts the visible ID, not whether an actual next token repeats.
        print(width,seed,arm,'top1 visible %.5f  mean p(visible) %.8f  visible-target bits %.5f' % (
            (z.argmax(-1)==ids).double().mean(), own.exp().mean(), -own.mean()/math.log(2)))
    torch.testing.assert_close(read.logits(ids[:1,:32]),zs[-1][:1,:32],rtol=0,atol=2e-5)


if __name__=='__main__':
    torch.set_num_threads(1)
    # 2048 visible positions, excluding special tokens. Do not depend on a fitted tokenizer.
    ids=torch.cat([torch.randperm(2046,generator=torch.Generator().manual_seed(1024)),torch.tensor([17,23])]).view(32,64)
    for width in (32,128,512):
        for seed in (46211,46212): probe(width,seed,ids)
