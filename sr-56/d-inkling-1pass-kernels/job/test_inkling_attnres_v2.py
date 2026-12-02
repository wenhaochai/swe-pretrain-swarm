"""Run with pytest; repeat -k equivalence with TRITON_INTERPRET=1 for CPU Triton.
The offline compile tests require Triton's NVIDIA backend, not a CUDA device.
"""
import importlib.util
import os
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch

import inkling_attnres_v2 as ar


@pytest.fixture
def stock():
    path = Path(os.environ.get('INKLING_STOCK_MODEL', '/opt/start/arch/inkling_2_mini/model.py'))
    if not path.is_file():
        pytest.skip(f'set INKLING_STOCK_MODEL to run stock comparisons: {path} not found')
    spec = importlib.util.spec_from_file_location('stock_inkling', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize('op,nb', [
    ('rms', 0), ('unweighted', 0), ('single', 0), ('single', 3), ('single_ln', 12),
    ('three', 3), ('three_ln', 0), ('three_ln', 12), ('message', 3), ('message_large', 3),
    ('no_q', 0), ('no_q_three', 0),
])
def test_equivalence(stock, monkeypatch, op, nb):
    check_equivalence(stock, monkeypatch, op, nb, 67)


@pytest.mark.parametrize('d', [1536, 2048])
@pytest.mark.parametrize('op', ['single_ln','three_ln'])
def test_wide_equivalence(stock, monkeypatch, op, d):
    check_equivalence(stock, monkeypatch, op, 12, d)


def check_equivalence(stock, monkeypatch, op, nb, d):
    interpret = os.environ.get('TRITON_INTERPRET') == '1'
    device = 'cuda' if torch.cuda.is_available() and not interpret else 'cpu'
    if interpret:
        # Force public dispatch through the actual autograd functions on CPU.
        assert ar._HAS_TRITON
        monkeypatch.setattr(ar, '_use_triton', lambda *args: True)
        monkeypatch.setattr(ar, '_rows_per_cta', lambda *args: 4)
        # Exercise a full four-row tile followed by a one-row tail, including
        # the nonzero starting offsets of every query and parameter-gradient CTA.
        monkeypatch.setattr(ar, '_NQ_SCRATCH_BYTES', 4 * 3 * d * (nb + 1) * 4)
    torch.manual_seed(2026)
    n, eps = 5, 1e-5  # multiple CTAs and a partial last CTA
    def rand(*shape, dtype=torch.float32):
        return torch.randn(*shape, device=device).to(dtype).requires_grad_()
    p = rand(d, n, dtype=torch.bfloat16 if op in ('rms', 'three', 'message') or (op == 'three_ln' and d >= 1536) else torch.float32).T.detach().requires_grad_()
    blocks = [rand(n, d, dtype=torch.bfloat16) for _ in range(nb)]
    inputs = [p, *blocks]
    if op in ('rms', 'unweighted', 'no_q', 'no_q_three'):
        if op == 'unweighted':
            a = ar.unweighted_rms_norm_bf16(p, eps)
            b = stock.unweighted_rms_norm_f32(p, eps).bfloat16()
        else:
            weights = [rand(d) for _ in range(3 if op == 'no_q_three' else 1)]
            inputs.extend(weights)
            if op == 'no_q_three':
                a = torch.stack(ar.block_attn_res_rms_norm_3way([], p, None, *weights, eps))
                b = torch.stack([stock.rms_norm_f32(p, w, eps).bfloat16() for w in weights])
            else:
                a = (ar.rms_norm_bf16(p, weights[0], eps, torch.bfloat16) if op == 'rms'
                     else ar.block_attn_res_rms_norm([], p, None, weights[0], eps))
                b = stock.rms_norm_f32(p, weights[0], eps).bfloat16()
    else:
        q = (rand(2, 4, d) if op == 'message_large' else rand(1, 3, d) if op == 'message'
             else rand(3, 1, d) if 'three' in op else rand(d))
        inputs.append(q)
        if op.startswith('message'):
            if op == 'message_large':
                def reject_large_backward(*args):
                    pytest.fail('large message training must not select multi-query kernel')
                monkeypatch.setattr(ar, '_use_triton', lambda *args: True)
                monkeypatch.setattr(ar._BlockAttnResNQFn, 'apply', reject_large_backward)
            a = ar.message_attn_res_all(blocks, p, q, eps)
            b = stock.message_attn_res_all(blocks, p, q, eps)
        else:
            b = stock._block_attn_res_impl(blocks, p, q, eps)
            if op.endswith('_ln'):
                weights = [rand(d) for _ in range(3 if 'three' in op else 1)]
                inputs.extend(weights)
                if 'three' in op:
                    a = ar.block_attn_res_rms_norm_3way(blocks, p, q, *weights, eps)
                    b = tuple(stock.rms_norm_f32(h, w, eps).bfloat16() for h, w in zip(b, weights))
                else:
                    a = ar.block_attn_res_rms_norm(blocks, p, q, weights[0], eps)
                    b = stock.rms_norm_f32(b, weights[0], eps).bfloat16()
            else:
                a = ar.block_attn_res(blocks, p, q, eps)
            if isinstance(b, tuple):
                a, b = torch.stack(a), torch.stack(b)
    dy = torch.randn_like(b)
    ag = torch.autograd.grad(a, inputs, dy)
    bg = torch.autograd.grad(b, inputs, dy)
    for x, y in zip((a, *ag), (b, *bg)):
        # Stock has separate BF16 gradient paths for score and value terms;
        # the fused kernel adds in FP32 before casting once.
        atol, rtol = (0.016, 0.009) if y.dtype == torch.bfloat16 else (2e-5, 2e-5)
        torch.testing.assert_close(x, y, atol=atol, rtol=rtol)


@pytest.mark.parametrize('passes,checkpoint,hook', [(1, True, None), (1, False, None),
                                                    (2, True, None), (2, False, 'prenorm'),
                                                    (1, False, 'custom')])
def test_model_patch(stock, passes, checkpoint, hook):
    torch.manual_seed(10)
    c = dict(stock.CONFIG, vocab=32, hidden=16, inter=24, layers=7, heads=2, kv_heads=1,
             head_dim=8, d_rel=4, rel_extent=8, sliding_window_size=8, loop_start=2, loop_end=6,
             n_layers_per_attn_res_block=2, checkpoint_loop=checkpoint)
    model = stock.Inkling2Mini(c)
    model.init_weights(19)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if 'query' in name or 'queries' in name:
                p.normal_(std=0.2)
    ids, cu = torch.arange(9), torch.tensor([0, 4, 9], dtype=torch.int32)
    dy = torch.randn(9, 16)
    def run():
        model.zero_grad(set_to_none=True)
        with patch.object(stock, 'grad_ckpt', wraps=stock.grad_ckpt) as ckpt:
            h = model.hidden(ids, cu, num_passes=passes)
            h.backward(dy)
            assert ckpt.call_count == (4 * passes if checkpoint else 0)
            assert all(call.kwargs == {'use_reentrant': False} for call in ckpt.call_args_list)
        return h.detach(), {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    expected, eg = run()
    prenorm = None
    if hook:
        stock._MLP_POST = Mock(wraps=stock._MLP_POST)
        if hook == 'prenorm':
            def adapter(h, *args):
                assert h.dtype == torch.bfloat16
                return ar._mlp_normed_impl(h, *args, stock.static_sconv)
            prenorm = Mock(wraps=adapter)
    ar.patch_inkling_attnres_v2(stock, compile_mlp_normed=False, mlp_post_prenormed=prenorm)
    actual, ag = run()
    if hook == 'prenorm':
        assert prenorm.call_count == c['layers']
        assert stock._MLP_POST.call_count == (passes - 1) * (c['loop_end'] - c['loop_start'])
    elif hook == 'custom':
        assert stock._MLP_POST.call_count == c['layers']
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert ag.keys() == eg.keys()
    for name in ag:
        torch.testing.assert_close(ag[name], eg[name], atol=0, rtol=0, msg=name)


@pytest.mark.parametrize('family', ['rms_norm', 'ar1', 'ar_nq'])
@pytest.mark.parametrize('backward', [False, True])
def test_offline_sm90(family, backward):
    if os.environ.get('TRITON_INTERPRET') == '1':
        pytest.skip('requires JIT functions; unset TRITON_INTERPRET')
    import triton
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget

    fn = getattr(ar, f'_{family}_{"bwd" if backward else "fwd"}_kernel')
    cases = [(0, False), (0, True)] if family == 'rms_norm' else [(0, False), (3, False), (3, True), (12, True)]
    for nb, fuse in cases:
        d = 512
        const = dict(D=d, BLOCK_D=ar._pick_block_d(d), ROWS_PER_CTA=ar._rows_per_cta(32768, d, nb, 3 if family == 'ar_nq' else 1))
        if family == 'rms_norm':
            const.update(HAS_WEIGHT=fuse)
        else:
            const.update(NB=nb, FUSE_LN=fuse)
        sig = {}
        for name in fn.arg_names:
            if name in const:
                sig[name] = 'constexpr'
            elif name.endswith('_ptr'):
                # BF16 activations/completed blocks, FP32 parameters and partial sums.
                bf = name in ('P_ptr', 'X_ptr', 'DX_ptr', 'DP_ptr') or name.startswith('B') or (name.startswith('DB') and 'PART' not in name)
                if name in ('Y_ptr', 'DY_ptr'):
                    bf = fuse or family == 'rms_norm'
                sig[name] = '*bf16' if bf else '*fp32'
            else:
                sig[name] = 'fp32' if name in ('eps', 'scale') else 'i32'
        out = triton.compile(ASTSource(fn, sig, const), target=GPUTarget('cuda', 90, 32), options={'num_warps': ar._pick_warps(d)})
        assert out.asm['cubin'][:4] == b'\x7fELF' and '.target sm_90' in out.asm['ptx']
