"""Validate sparse packing against all-layer VE with zero gates on omitted layers."""
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gain_plasticity import BASE, R


def test_placement():
    cfg = dict(R.M.CONFIG)
    cfg.update(BASE, vocab=64, hidden=32, inter=96, heads=2, kv_heads=1, head_dim=16,
               d_rel=4, rel_extent=8, sliding_window_size=8, seq_len=12, checkpoint_loop=False)
    ids = torch.arange(12); cu = torch.tensor([0, 12], dtype=torch.int32)
    def make(**kw):
        m = R.M.Inkling2Mini(dict(cfg, **kw)); m.init_weights(53); return m
    base = make(); h0 = base.hidden(ids, cu, 12).detach()
    assert base.ve_layers == ()
    for placement, indices in [('full', (5,11,17,23)), ('pre_full', (4,10,16,22))]:
        m = make(dense_ve=True, ve_placement=placement)
        ref = make(dense_ve=True)
        assert ref.ve_layers == tuple(range(24)) and m.ve_layers == indices
        assert torch.equal(m.hidden(ids, cu, 12), h0)
        assert torch.equal(ref.hidden(ids, cu, 12), h0)
        for i, blk in enumerate(m.layers):
            if i not in indices:
                assert blk.w_ve is None and blk.ve_gate_w is None
                continue
            assert blk.ve_slot == indices.index(i)
            with torch.no_grad():
                blk.ve_gate_b.fill_(0.125 * (blk.ve_slot+1))
                ref.layers[i].load_state_dict(blk.state_dict())
        # Construct the eight optimizer shards locally. This checks ownership and
        # padding, not collective communication or H100 performance.
        owned = []
        for rank in range(8):
            opt = R.O.ShardedInklingMuonH(m, rank=rank, world=8)
            for key, idx in opt.groups.items():
                per = len(opt.padded_idx[key]) // 8
                for j, valid in enumerate(opt.valid_mask_sh[key].flatten().tolist()):
                    pos = rank * per + j
                    assert bool(valid) == (pos < len(idx))
                    if valid:
                        owned.append(id(opt.muon_params[idx[pos]]))
        assert sorted(owned) == sorted(id(p) for p in opt.muon_params)
        assert all(id(m.layers[i].w_ve.weight) in owned for i in indices)
        out = m.hidden(ids, cu, 12); expected = ref.hidden(ids, cu, 12)
        assert not torch.equal(out, h0)
        torch.testing.assert_close(out, expected)
        probe = torch.linspace(-1, 1, out.numel()).reshape_as(out)
        (out * probe).sum().backward(); (expected * probe).sum().backward()
        for i in indices:
            for a,b in zip((m.layers[i].w_ve.weight, m.layers[i].ve_gate_w),
                           (ref.layers[i].w_ve.weight, ref.layers[i].ve_gate_w)):
                assert a.grad.abs().max() > 0
                torch.testing.assert_close(a.grad, b.grad)


if __name__ == '__main__':
    test_placement()
    print('Both sparse placements match masked all-layer outputs and selected gradients.')
