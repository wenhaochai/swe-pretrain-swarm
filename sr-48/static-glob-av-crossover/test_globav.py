"""Synthetic-only model, scorer, gradient-routing, and optimizer checks for GlobAV.
Run: python3 -I test_globav.py
"""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
CONTROL = ROOT / 'control'


def read_module(name, path):
    spec = spec_from_file_location(name, path)
    mod = module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def check(control, treat, optim, device):
    cuda = device == 'cuda'
    cfg = dict(
        control.CONFIG,
        vocab=79,
        bos_id=77,
        eos_id=78,
        hidden=128,
        mlp_dim=384,
        heads=4,
        kv_heads=4,
        gate_groups=2,
        head_dim=32,
        rope_dim=16,
        layers=8,
        seq_len=32,
        window_schedule=(2, 3, 4, -1),
        use_holo=False,
    )
    c = control.MHGAU(cfg).to(device)
    t = treat.MHGAU(cfg).to(device)
    c.reset_parameters(91)
    t.reset_parameters(91)

    extra_keys = [k for k in t.state_dict() if k not in c.state_dict()]
    assert extra_keys == [
        'layers.4.glob_av_mix',
        'layers.5.glob_av_mix',
        'layers.6.glob_av_mix',
        'layers.7.glob_av_mix',
    ], extra_keys
    for k, value in c.state_dict().items():
        assert torch.equal(value, t.state_dict()[k]), f'mismatch at {k}'
    assert [b.glob_av_mix is not None for b in t.layers] == [False] * 4 + [True] * 4

    cfg_16 = dict(cfg, layers=16, window_schedule=(1024, 2048, 4096, -1))
    assert [i for i in range(16) if treat.MHGAULayer(cfg_16, i).glob_av_mix is not None] == list(range(4, 16))
    cfg_12 = dict(cfg, layers=12, window_schedule=(1024, 2048, 4096, 8192, 2048, -1))
    assert [i for i in range(12) if treat.MHGAULayer(cfg_12, i).glob_av_mix is not None] == list(range(6, 12))

    cw, tw = control._M(c, None, device, 32), treat._M(t, None, device, 32)
    ids = torch.tensor(
        [
            [2, 4, 9, 12, 15, 78, 5, 7, 8, 9, 10, 14],
            [3, 5, 6, 11, 78, 4, 7, 1, 2, 13, 16, 17],
        ],
        device=device,
    )
    initial = tw.logits(ids)
    torch.testing.assert_close(initial, cw.logits(ids), rtol=0, atol=0)

    cu, mx, pos, keep = treat.doc_boundaries_and_pos(ids, cfg['eos_id'])
    cos, sin = [v[pos] for v in tw._rope]
    opt = optim.ShardedSplitMuonH(t)
    mix_params = [t.layers[i].glob_av_mix for i in range(4, 8)]
    for mp in mix_params:
        fast_group, = [g for g in opt.adam.param_groups if any(p is mp for p in g['params'])]
        assert fast_group['lr_scale'] == 3.0 and sum(p is mp for p in opt.adam_params) == 1

    opt.zero_grads()
    kwargs = (
        dict(bf16_layer_views=opt.bf16_layer_views, w_ve_all_leaf=opt.w_ve_all_leaf)
        if cuda or (treat.TK._TRITON_CPU and opt.act_dtype == torch.bfloat16)
        else {}
    )
    hidden = t.hidden(ids.flatten(), cos, sin, keep, cu, mx, **kwargs)
    loss = F.cross_entropy(t.lm_head(hidden.float()), ids.flatten().roll(-1))
    loss.backward()
    min_grad = min(mp.grad.abs().min().item() for mp in mix_params)
    for mp in mix_params:
        assert torch.isfinite(mp.grad).all() and torch.all(mp.grad != 0), mp.grad

    for g in opt.adam.param_groups:
        g['lr'] = 1e-3 * g['lr_scale']
    opt.adam.step()
    for mp in mix_params:
        assert torch.all(mp != 0)

    # Verify reset_parameters restores exact zero-init
    t.reset_parameters(91)
    assert all(torch.count_nonzero(mp) == 0 for mp in mix_params)

    # Set distinct non-zero mixes across L4..L7 and verify upstream L3 grad shift + causality/isolation
    alphas = [
        torch.tensor([0.25, -0.15, 0.35, -0.20], device=device),
        torch.tensor([-0.10, 0.30, -0.25, 0.15], device=device),
        torch.tensor([0.20, 0.10, 0.25, -0.30], device=device),
        torch.tensor([0.15, -0.20, 0.10, 0.25], device=device),
    ]
    with torch.no_grad():
        for mp, a in zip(mix_params, alphas):
            mp.copy_(a)

    # Upstream gradient check: L3 w_v receives direct highway gradients from L4..L7
    c.zero_grad(set_to_none=True)
    t.zero_grad(set_to_none=True)
    hc = c.hidden(ids.flatten(), cos, sin, keep, cu, mx)
    ht = t.hidden(ids.flatten(), cos, sin, keep, cu, mx)
    F.cross_entropy(c.lm_head(hc.float()), ids.flatten().roll(-1)).backward()
    F.cross_entropy(t.lm_head(ht.float()), ids.flatten().roll(-1)).backward()
    l3_grad_delta = (t.layers[3].w_v.weight.grad - c.layers[3].w_v.weight.grad).abs().max().item()
    assert l3_grad_delta > 1e-5, f'expected upstream L3 value gradient delta, got {l3_grad_delta}'

    logits = tw.logits(ids)
    assert logits.isfinite().all() and not torch.equal(logits, initial)
    torch.testing.assert_close(logits.softmax(-1).sum(-1), torch.ones_like(ids, dtype=torch.float32))

    # Causal prefix invariance (same shape)
    edited = ids.clone()
    edited[:, 8:] = 19
    edited_logits = tw.logits(edited)
    torch.testing.assert_close(edited_logits[:, :8], logits[:, :8], rtol=0, atol=0)

    # Intra-row <eos> isolation (row 0 has <eos>=78 at index 5) and batch-row isolation
    edited = ids.clone()
    edited[0, :4] = 21
    edited_logits = tw.logits(edited)
    torch.testing.assert_close(edited_logits[0, 6:], logits[0, 6:], rtol=0, atol=0)
    torch.testing.assert_close(edited_logits[1], logits[1], rtol=0, atol=0)

    # Statelessness across repeated calls after corrupting intermediate call
    _ = tw.logits(ids.flip(1))
    assert torch.equal(tw.logits(ids), logits)

    print(
        f'{device}: exact init, fast_p(3x) registration, all 4 layer gate grads finite/nonzero '
        f'(min={min_grad:.4g}), L3 upstream grad delta={l3_grad_delta:.4g}, '
        f'causal prefix/EOS/row/stateless checks: PASS'
    )


def main():
    torch.set_num_threads(1)
    torch.manual_seed(91)
    sys.path.insert(0, str(CONTROL))
    c = read_module('static_control', CONTROL / 'model.py')
    with tempfile.TemporaryDirectory() as dest:
        d = Path(dest) / 'treatment'
        subprocess.run([sys.executable, '-I', str(ROOT / 'make_treatment.py'), str(d)], check=True)
        for fname in ('train.py', 'cuda_kernels.py', 'triton_kernels.py', 'lexical.py', 'budget.json'):
            assert (d / fname).read_bytes() == (CONTROL / fname).read_bytes(), fname
        t = read_module('static_treatment', d / 'model.py')
        o = read_module('static_treatment_optim', d / 'optim_zero1.py')
        check(c, t, o, 'cpu')
        if torch.cuda.is_available():
            check(c, t, o, 'cuda')
        else:
            print('CUDA fused execution: skipped (no GPU on login/CPU container)')


if __name__ == '__main__':
    main()
