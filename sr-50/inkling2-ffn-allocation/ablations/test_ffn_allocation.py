"""Check paired initialization, width totals and gradients before timing CPU fits."""
from pathlib import Path
import math
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ffn_allocation import R, BASE, resize


def test_widths():
    c = dict(R.M.CONFIG); c.update(BASE, vocab=64, hidden=32, inter=96, heads=2, kv_heads=1, head_dim=16,
        d_rel=4, rel_extent=8, sliding_window_size=8, seq_len=12, checkpoint_loop=False)
    base = R.M.Inkling2Mini(c); base.init_weights(53)
    for arm, widths in [('late_wide',[72]*12+[120]*12),('early_wide',[120]*12+[72]*12)]:
        m = R.M.Inkling2Mini(c); m.init_weights(53)
        rng = torch.get_rng_state(); resize(m,arm,53); assert torch.equal(rng,torch.get_rng_state())
        assert widths == [b.gate_proj.out_features for b in m.layers]
        assert sum(p.numel() for p in base.parameters()) == sum(p.numel() for p in m.parameters())
        for k,v in m.state_dict().items():
            ref = base.state_dict()[k]
            if ref.shape == v.shape:
                assert torch.equal(v,ref), k
            elif '.down_proj.' in k:
                n = min(v.shape[1],ref.shape[1]); torch.testing.assert_close(v[:,:n], ref[:,:n]*math.sqrt(ref.shape[1]/v.shape[1]))
            else:
                n = min(v.shape[0],ref.shape[0]); assert torch.equal(v[:n],ref[:n]), k
        opt = R.O.ShardedInklingMuonH(m, rank=0, world=1)
        hidden = m.hidden(torch.arange(12), torch.tensor([0,12],dtype=torch.int32), 12)
        hidden[::2,::3].sum().backward()
        for b in m.layers:
            for proj in (b.gate_proj,b.up_proj,b.down_proj):
                assert torch.isfinite(proj.weight.grad).all() and proj.weight.grad.abs().max() > 0
        opt.step(.024,.008,torch.zeros_like(opt.head_sh),[])

if __name__ == '__main__':
    test_widths()
    print('Both allocations: paired base, equal counts, connected FFNs and optimizer step passed.')
