"""Synthetic check of placement, parameter ownership, initial function and gradients."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('boundary', Path(__file__).with_name('screen.py'))
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)
S, torch = B.S, B.torch
cfg = dict(S.M.CONFIG, vocab=2048, bos_id=2046, eos_id=2047, hidden=64, inter=160, layers=12,
           heads=4, kv_heads=2, head_dim=16, seq_len=96, sliding_window_size=24, d_rel=8,
           rel_extent=24, qk_l2_clip_threshold=8., rel_l2_clip_threshold=5.656854,
           loop_num_passes=1, loop_start=3, loop_end=9, loop_gate_rank=4, checkpoint_loop=False,
           split_checkpoint_loop=False, emb_drop=0.)
for seed in (42, 137):
    ids = torch.arange(1, 25).view(1, -1)
    models = []
    for mode in ('ctrl', 'tied', 'untied'):
        torch.manual_seed(seed)
        m = B.BoundaryModel(cfg, mode)
        m.init_weights(seed)
        models.append(m)
    ctrl, tied, untied = models
    assert ctrl.trunk_sha == tied.trunk_sha == untied.trunk_sha
    original = S.ScreenedNextTInkling(cfg, 'ctrl')
    original.init_weights(seed)
    assert torch.equal(original.hidden(ids), ctrl.hidden(ids))
    h1, h4 = tied.hidden(ids), untied.hidden(ids)
    assert torch.equal(h1, h4) and not torch.equal(h1, ctrl.hidden(ids))
    probe = torch.randn_like(h1)
    for m, n in [(tied, 1), (untied, 4)]:
        calls = []
        handles = []
        for blk in m.base.layers:
            if hasattr(blk, 'lex'):
                handles.append(blk.lex.register_forward_hook(lambda _, a, o: calls.append(a[2])))
        h = m.hidden(ids)
        assert len(calls) == 4 and all(x is calls[0] for x in calls)
        for hook in handles:
            hook.remove()
        assert torch.equal(calls[0], S.M.rms_norm_f32(m.base.embed(ids.flatten()), m.base.embed_norm, cfg['eps']))
        opt = S.ExtendedMuonHOptimizer(m).inner
        mu = [id(p) for p in opt.muon_params]
        adam = [id(p) for p in opt.adam_params]
        assert len(mu) == len(set(mu)) and len(adam) == len(set(adam))
        assert [b.layer_idx for b in m.base.layers if hasattr(b, 'lex')] == list(B.SITES[:n])
        assert sum(p.numel() for p in m.parameters()) == 873472 + n * 2114
        (h * probe).sum().backward()
        for b in m.base.layers:
            if hasattr(b, 'lex'):
                assert id(b.lex.weight) in mu and id(b.lex.gate) in adam and id(b.lex.bias) in adam
                assert all(p.grad.abs().sum() > 0 for p in b.lex.parameters())
    # Same function at initialization; shared parameters receive all four site gradients.
    for name in ('weight', 'gate', 'bias'):
        a = getattr(tied.base.layers[2].lex, name).grad
        b = sum(getattr(untied.base.layers[i].lex, name).grad for i in B.SITES)
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
    print(f'seed={seed} PASS identical trunk {ctrl.trunk_sha}, placement, sharing, routing, gradients')

# Independent per-head reference, including learned nonzero gate weights.
lex = tied.base.layers[2].lex
with torch.no_grad():
    lex.gate.copy_(torch.randn_like(lex.gate) * 0.1)
raw, v_in, x0 = torch.randn(7, 32), torch.randn(7, 64), torch.randn(7, 64)
parts = []
for head in range(2):
    sig = (v_in[:, :32] @ lex.gate[head*32:(head+1)*32] + lex.bias[head]).sigmoid()[:, None]
    cols = slice(head*16, (head+1)*16)
    parts.append(2*(1-sig)*raw[:, cols] + 2*sig*(x0 @ lex.weight[cols].T))
torch.testing.assert_close(lex(raw, v_in, x0), torch.cat(parts, dim=-1))
print('PASS complementary per-head donor formula')
