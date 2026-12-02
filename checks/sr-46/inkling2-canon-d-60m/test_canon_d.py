"""CPU checks. Set TRITON_INTERPRET=1 to also execute the production kernel tile logic on CPU."""
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import torch
import torch.nn.functional as F
import canon_d as K
import model as M


def screen(x, w, same):
    x, w = x.float(), w.squeeze(1).float()
    y = x * w[0]
    for k in range(1, 4):
        if len(x) > k:
            y = y + F.pad(x[:-k] * same[k-1], (0, 0, k, 0)) * w[k]
    return x + y


def check_ops(f):
    maxima = {dt:[0.]*5 for dt in (torch.float32, torch.bfloat16)}
    for n, c in [(1, 3), (2, 31), (3, 35), (32, 64), (471, 67)]:
        seg = torch.randint(0, 6, (n,)).eq(0).int().cumsum(0)
        masks = [(seg[k:] == seg[:-k]).float()[:, None] for k in (1, 2, 3)]
        for dtype in (torch.float32, torch.bfloat16):
            g, u = (torch.randn(n, c).to(dtype).requires_grad_() for _ in range(2))
            w, v = ((torch.randn(4, 1, c)*0.27).requires_grad_() for _ in range(2))
            x, y = screen(g, w, masks), screen(u, v, masks)
            ref = (M.softcap(x, 4.) * x.sigmoid() * M.softcap(y, 25.)).to(dtype)
            p = (g, u, w, v)
            got = f(*p, *masks, 4., 25.)
            da = torch.randn_like(got)
            for j, (a, b) in enumerate(zip((got, *torch.autograd.grad(got, p, da)),
                                           (ref, *torch.autograd.grad(ref, p, da)))):
                maxima[dtype][j] = max(maxima[dtype][j], (a.float()-b.float()).abs().max().item())
                tol = 0.008 if a.dtype == torch.bfloat16 else 1e-5
                torch.testing.assert_close(a, b, atol=2e-5, rtol=tol)
    print('max abs errors [act, dgate, dup, dgate_taps, dup_taps]:', maxima)


def check_model():
    import train
    import optim_zero1 as OZ
    with patch.object(sys, 'argv', ['train.py', '--data', '.', '--out', '.']):
        args = train.parse()
    cfg = train._build_inkling_cfg(args, 258, 256, 257, 32)
    assert cfg['canon_d'] is True and M.CONFIG['canon_d'] is True
    cfg.update(hidden=32, inter=64, heads=2, kv_heads=1, head_dim=16, layers=7,
               d_rel=4, rel_extent=16, sliding_window_size=16)
    cand, base = M.Inkling2Mini(cfg), M.Inkling2Mini(dict(cfg, canon_d=False))
    cand.init_weights(77); base.init_weights(77)
    shared = dict(base.named_parameters())
    taps = {k:p for k,p in cand.named_parameters() if k not in shared}
    assert len(taps) == 2*cfg['layers'] and all('canon_d_' in k and not p.count_nonzero() for k,p in taps.items())
    for k,p in cand.named_parameters():
        if k in shared:
            assert torch.equal(p, shared[k])
    def hidden(m, ids):
        cu, mx = M.doc_boundaries(ids, cfg['eos_id'])
        return m.hidden(ids.flatten(), cu, mx)
    ids = torch.randint(0, 256, (2, 15)); ids[0, 5:7] = 257
    h, h0 = hidden(cand, ids), hidden(base, ids)
    assert torch.equal(h, h0)
    upstream = torch.randn_like(h)
    h.backward(upstream); h0.backward(upstream)
    for k,p in cand.named_parameters():
        if k in taps:
            assert p.grad.isfinite().all() and p.grad.abs().sum((1,2)).min() > 0
        elif p.grad is not None or shared[k].grad is not None:
            assert torch.equal(p.grad, shared[k].grad), k
    tap_ids = set(map(id, taps.values()))
    for decay in (0., 0.1):
        opt = OZ.ShardedInklingMuonH(cand, emb_wd=decay)
        groups = opt.adam.param_groups
        assigned = opt.muon_params + [opt.head] + [p for grp in groups for p in grp['params']]
        assert len(assigned) == len(set(map(id, assigned))) == len(list(cand.parameters()))
        assert set(map(id, assigned)) == set(map(id, cand.parameters()))
        assert {id(p) for grp in groups if grp['lr_scale'] == 3. for p in grp['params']} == tap_ids
        assert all(grp['weight_decay'] == 0 for grp in groups if grp['lr_scale'] == 3.)
        assert all(p.grad is v for p, v in zip(opt.adam_params, opt._adam_flat_views))
        for p in taps.values(): p.grad.fill_(1.)
        before = cand.layers[0].canon_d_gate.detach().clone()
        opt.step(0., 0.001, torch.zeros_like(opt.head), [])
        torch.testing.assert_close(cand.layers[0].canon_d_gate - before, torch.full_like(before, -0.003))
    with torch.no_grad():
        for p in taps.values(): p.normal_(0., 0.25)
        pred = hidden(cand, ids)
        assert not torch.equal(pred, h0)
        for start, end in [(0, 5), (7, 15), (11, 15), (15, 30), (22, 30)]:
            edit = ids.clone(); edit.flatten()[start:end] ^= 127
            changed = hidden(cand, edit)
            assert torch.equal(changed[:start], pred[:start])
            if start == 0: assert torch.equal(changed[6:], pred[6:])
            if start == 7: assert torch.equal(changed[15:], pred[15:])
        cu, mx = M.doc_boundaries(ids, cfg['eos_id'])
        for l, r in zip(cu[:-1], cu[1:]):
            assert torch.equal(pred[l:r], hidden(cand, ids.flatten()[l:r][None]))
        with tempfile.TemporaryDirectory() as td:
            M.CopyTikTok(r'(?s).', {bytes([i]): i for i in range(256)}, {'<B>':256, '<E>':257}, 258, 256, 257).save(td+'/custom_tok.json')
            for m in (cand, base):
                Path(td, 'config.json').write_text(json.dumps({'model':m.c}))
                torch.save(m.state_dict(), td+'/model.pt')
                loaded = M.load(td, 'cpu').model
                assert loaded.c == m.c and torch.equal(hidden(m, ids), hidden(loaded, ids))
    print('config/reload, seeded identity and shared gradients, all tap gradients, 3x optimizer step, active EOS/window and suffix isolation: passed')


if __name__ == '__main__':
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.manual_seed(936)
    check_ops(K.canon_swiglu)
    if os.environ.get('TRITON_INTERPRET') == '1':
        # The interpreter doesn't implement CUDA libdevice calls. Emulate only tanhf;
        # actual gathers, reductions, pointer masks, dtype casts and autograd run unmodified.
        import numpy as np
        from triton.runtime.interpreter import TensorHandle
        def tanh(x):
            return K.tl.tensor(TensorHandle(np.tanh(x.handle.data), x.dtype), x.type)
        with patch.object(K.libdevice, 'tanh', tanh):
            check_ops(K._op)
    else:
        check_model()
