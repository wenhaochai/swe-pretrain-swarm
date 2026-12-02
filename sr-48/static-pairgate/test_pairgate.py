"""Synthetic-only model, scorer and optimizer checks. Run: python -I test_pairgate.py"""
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
    cfg = dict(control.CONFIG, vocab=79, eos_id=78, hidden=64, mlp_dim=128,
               heads=4, kv_heads=4, head_dim=64, layers=4, seq_len=32,
               window_schedule=(2, 3, 4, -1))
    c = control.MHGAU(cfg).to(device)
    t = treat.MHGAU(cfg).to(device)
    assert list(k for k in t.state_dict() if k not in c.state_dict()) == ['layers.3.pair_alpha']
    for k, value in c.state_dict().items():
        assert torch.equal(value, t.state_dict()[k]), k
    assert [b.pair_alpha is not None for b in t.layers] == [False, False, False, True]
    cfg_16 = dict(cfg, layers=16, window_schedule=(1024, 2048, 4096, -1))
    assert [i for i in range(16) if treat.MHGAULayer(cfg_16, i).pair_alpha is not None] == [3,7,11,15]
    av = torch.randn(3, 4, 64, device=device)
    av[0, 1] = 0
    alpha = torch.tensor([0.4, -0.6, 0.7, -0.3], device=device)
    expected = torch.stack([av[:, h] * (1 + alpha[h] * F.cosine_similarity(av[:, h], av[:, h ^ 1], dim=-1, eps=1e-6))[:, None]
                            for h in range(4)], dim=1)
    torch.testing.assert_close(treat._pair_gate(av, alpha), expected)

    cw, tw = control._M(c, None, device, 32), treat._M(t, None, device, 32)
    ids = torch.tensor([[2, 4, 78, 5, 7, 8, 9, 10], [3, 5, 6, 78, 4, 7, 1, 2]], device=device)
    # The first pass exercises the actual model dispatch (fused on SM90).
    initial = tw.logits(ids)
    torch.testing.assert_close(initial, cw.logits(ids), rtol=0, atol=0)
    cu, mx, pos, keep = treat.doc_boundaries_and_pos(ids, cfg['eos_id'])
    cos, sin = [v[pos] for v in tw._rope]
    opt = optim.ShardedSplitMuonH(t)
    gates = t.layers[-1].pair_alpha
    base_group, = [g for g in opt.adam.param_groups if any(p is gates for p in g['params'])]
    assert base_group['lr_scale'] == 1 and sum(p is gates for p in opt.adam_params) == 1
    opt.zero_grads()
    kwargs = dict(bf16_layer_views=opt.bf16_layer_views, w_ve_all_leaf=opt.w_ve_all_leaf) if cuda or (treat.TK._TRITON_CPU and opt.act_dtype == torch.bfloat16) else {}
    hidden = t.hidden(ids.flatten(), cos, sin, keep, cu, mx, **kwargs)
    loss = F.cross_entropy(t.lm_head(hidden.float()), ids.flatten().roll(-1))
    loss.backward()
    assert torch.isfinite(gates.grad).all() and torch.all(gates.grad != 0), gates.grad
    grad = gates.grad.abs().min().item()
    base_group['lr'] = 1e-3
    opt.adam.step()
    assert torch.all(gates != 0)
    t.reset_parameters()
    assert torch.count_nonzero(gates) == 0
    with torch.no_grad():
        gates.copy_(alpha)
    logits = tw.logits(ids)
    assert logits.isfinite().all() and not torch.equal(logits, initial)
    torch.testing.assert_close(logits.softmax(-1).sum(-1), torch.ones_like(ids, dtype=torch.float32))
    # Compare only same-shape inputs to isolate causality from GEMM rounding.
    edited = ids.clone()
    edited[:, 5:] = 11
    edited_logits = tw.logits(edited)
    torch.testing.assert_close(edited_logits[:, :5], logits[:, :5], rtol=0, atol=0)
    edited = ids.clone()
    edited[0, :2] = 11
    edited_logits = tw.logits(edited)
    torch.testing.assert_close(edited_logits[0, 3:], logits[0, 3:], rtol=0, atol=0)
    torch.testing.assert_close(edited_logits[1], logits[1], rtol=0, atol=0)
    print(f'{device}: exact init, all gate gradients finite/nonzero (min={grad:.6g}), Adam update/reset, normalization, causal prefix/EOS/row isolation: pass')


def main():
    torch.set_num_threads(1)
    torch.manual_seed(91)
    sys.path.insert(0, str(CONTROL))  # user-built helper modules only
    c = read_module('static_control', CONTROL / 'model.py')
    with tempfile.TemporaryDirectory() as dest:
        d = Path(dest) / 'treatment'
        subprocess.run([sys.executable, '-I', str(ROOT / 'make_treatment.py'), str(d)], check=True)
        t = read_module('static_treatment', d / 'model.py')
        o = read_module('static_treatment_optim', d / 'optim_zero1.py')
        check(c, t, o, 'cpu')
        if torch.cuda.is_available():
            check(c, t, o, 'cuda')
        else:
            print('CUDA fused execution: skipped (no GPU)')


if __name__ == '__main__':
    main()
