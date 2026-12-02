"""Check gain-freeze intervention without corpus I/O or GPU hardware."""
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gain_plasticity as P


def test_freezing():
    R = P.R
    cfg = dict(R.M.CONFIG)
    cfg.update(P.BASE, vocab=64, hidden=32, inter=96, heads=2, kv_heads=1, head_dim=16,
               d_rel=4, rel_extent=8, sliding_window_size=8, seq_len=12, checkpoint_loop=False)
    ids = torch.arange(12); cu = torch.tensor([0, 12], dtype=torch.int32)
    ref = None
    for arm, names in P.ARMS:
        m = R.M.Inkling2Mini(cfg); m.init_weights(53)
        before = {k:v.clone() for k,v in m.state_dict().items()}
        P.fix_gains(m, names)
        assert before.keys() == m.state_dict().keys()
        for k, v in m.state_dict().items():
            assert torch.equal(v, before[k]), k
        o = R.O.ShardedInklingMuonH(m, rank=0, world=1)
        h = m.hidden(ids, cu, 12)
        if ref is None:
            ref = h.detach().clone()
        assert torch.equal(h, ref), arm
        opt_ids = {id(p) for p in o.adam_params}
        o.zero_grads(); h.square().sum().backward()
        for b in m.layers:
            for name in ('post_attn_scale','post_mlp_scale'):
                value = getattr(b, name)
                assert (id(value) in opt_ids) == (name not in names)
                assert (value.grad is None) == (name in names)
        o.step(.024,.008,torch.zeros_like(o.head_sh),[])
        for name,initial in [('post_attn_scale',2.),('post_mlp_scale',.5)]:
            moved = any((getattr(b,name) != initial).any().item() for b in m.layers)
            assert moved == (name not in names), (arm, name, moved)


if __name__ == '__main__':
    test_freezing()
    print('Four gain interventions: identical initial outputs, correct optimizer membership and first updates.')
