"""CPU integration check for the 89eb75f5 sr-69 one-pass AttnRes port.
Run with python -IB; see --help. No tokenizers, network or CUDA required.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import importlib
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parent


def enable_interpreter_rne(stack):
    # Triton 3.6.0's interpreter casts fp32->bf16 by chopping mantissa bits
    # in cast_impl; GPU default is round-to-nearest-even. ONLY emulate that
    # cast; preserve kernel math/reductions and typed loads/stores unchanged.
    import triton.language as tl
    import triton.runtime.interpreter as it
    original = it._convert_float

    def convert(x, src, dst, mode):
        if src == tl.float32 and dst == tl.bfloat16 and mode is None:
            return torch.from_numpy(x.copy()).to(torch.bfloat16).view(torch.uint16).numpy()
        return original(x, src, dst, mode)
    stack.enter_context(patch.object(it, '_convert_float', convert))


def exercise(mod, model, ids, cu, probe, mode, port=None, counts=None):
    model.c.update(checkpoint_loop=mode != 'off', split_checkpoint_loop=mode == 'split')
    model.zero_grad(set_to_none=True)
    emb = []
    def tap(_, __, y):
        y.retain_grad()
        emb.append(y)
    hook = model.embed.register_forward_hook(tap)
    undo = None
    visits = Counter()
    attention = mod._block_attn
    def observed_attention(blk, *args):
        visits[blk.layer_idx] += 1
        return attention(blk, *args)
    observer = patch.object(mod, '_block_attn', observed_attention)
    observer.start()
    try:
        if port is not None:
            undo = port.install(mod, compile_mlps=False)
        out = model.hidden(ids, cu, num_passes=1)
        assert visits == Counter(range(12)), visits
        if undo is not None:
            # Checkpoint closures must replay the same forward after removing
            # this install, not consult patched module globals on backward.
            undo()
            undo = None
        calls = counts.copy() if counts is not None else None
        assert out.dtype == torch.float32  # pinned CPU hidden contract
        loss = (out * probe).sum()
        loss.backward()
        expected = Counter(range(12))
        if mode == 'whole':
            expected.update(range(model.c['loop_start'], model.c['loop_end']))
        assert visits == expected, (mode, visits)
        assert len(emb) == 1
        result = {'hidden': out.detach(), 'loss': loss.detach(), 'd_embedding_activation': emb[0].grad.detach()}
        for name, param in model.named_parameters():
            grad = param.grad
            unused = 'msg_gate' in name or name in ('message_queries', 'lm_head.weight')
            assert (grad is None) == unused, name
            if grad is not None:
                assert grad.dtype == param.dtype and torch.isfinite(grad).all(), name
                result['d_' + name] = grad.detach().clone()
        return result, calls
    finally:
        observer.stop()
        hook.remove()
        if undo is not None:
            undo()


def compare(ref, got, interpreted):
    assert ref.keys() == got.keys()
    stats = []
    bad = []
    for k, a in ref.items():
        b = got[k]
        assert a.shape == b.shape and a.dtype == b.dtype, (k, a.shape, b.shape, a.dtype, b.dtype)
        assert torch.isfinite(a).all() and torch.isfinite(b).all(), k
        delta = (a.float() - b.float()).abs()
        err = delta.max().item()
        rel_l2 = delta.norm().item() / max(a.float().norm().item(), 1e-12)
        stats.append((k, err, rel_l2))
        if interpreted:
            # Candidate and stock both use a custom FP32 VJP before BF16
            # writeback. Permit small reduction-order differences but not
            # percent-level drift, even when many intermediate tensors round.
            if rel_l2 > 0.001 and err > 3e-5:
                bad.append((k, err, rel_l2))
        elif err != 0:
            bad.append((k, err, rel_l2))
    worst = max(stats[2:], key=lambda t:t[1]); worst_rel = max(stats[2:], key=lambda t:t[2]);
    print(f'  hidden_max={stats[0][1]:.8g} loss_abs={stats[1][1]:.8g} '
          f'grad_max={worst[1]:.8g} ({worst[0]}) worst_grad_rel_l2={worst_rel[2]:.8g} ({worst_rel[0]}) '
          f'active_param_grads={len(stats)-3}', flush=True)
    assert not bad, f'{len(bad)} mismatch(es), first: {bad[:8]}'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, default=ROOT/'job')
    p.add_argument('--candidate', type=Path, default=ROOT/'job')
    p.add_argument('--interpreter', action='store_true', help='execute actual v2 Triton kernels via CPU interpreter with BF16 RNE emulation')
    p.add_argument('--seed', type=int, default=5669)
    p.add_argument('--direct3', action='store_true', help='exercise direct three-query VJP in interpreter mode')
    p.add_argument('--params-bf16', action='store_true', help='also exercise BF16 parameter/gradient storage instead of stock FP32 masters')
    args = p.parse_args()
    if args.interpreter:
        os.environ['TRITON_INTERPRET'] = '1'
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    sys.path.insert(0, str(args.reference.resolve()))
    mod = importlib.import_module('model')
    # Compare like with like. The stock production Triton VJP combines
    # score/value (and 3-query) contributions in FP32 before casting once;
    # CPU autograd rounds those contributions separately for BF16 leaves.
    mod._BLOCK_AR = mod._fused_block_attn_res if args.interpreter else mod._block_attn_res_impl
    sys.path.insert(0, str(args.candidate.resolve()))
    ar = importlib.import_module('inkling_attnres_v2')
    port = importlib.import_module('inkling_attnres_patch')
    if args.direct3:
        assert args.interpreter
        import inkling_direct3
        inkling_direct3.install(ar)
    c = dict(mod.CONFIG, hidden=64, inter=96, heads=4, kv_heads=2, head_dim=16,
             d_rel=8, rel_extent=12, sliding_window_size=5, vocab=97, loop_num_passes=1)
    model = mod.Inkling2Mini(c).train()
    model.init_weights(args.seed)
    # Zero queries do not stress score ordering or the three distinct full
    # q/k/v projections. Also vary norm weights to detect accidental swaps.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if 'res_query' in name or name == 'final_input_query':
                param.normal_(0, 0.55)
            elif 'layernorm' in name or name == 'norm':
                param.uniform_(0.65, 1.35)
    if args.params_bf16:
        model.to(torch.bfloat16)
    ids = torch.randint(c['vocab'], (17,))
    cu = torch.tensor([0, 2, 11, 17], dtype=torch.int32)
    probe = torch.randn(17, c['hidden']) / 17
    print(f'seed={args.seed} interpreted={args.interpreter} torch={torch.__version__}', flush=True)
    base = candidate_base = None
    for mode in ('off', 'split', 'whole'):
        with ExitStack() as stock_context:
            if args.interpreter:
                enable_interpreter_rne(stock_context)
            stock, _ = exercise(mod, model, ids, cu, probe, mode)
        if base is None:
            base = stock
        else:
            compare(base, stock, False)
        counts = Counter()
        with ExitStack() as stack:
            assert not port._eligible(model, ids, 1), 'production CPU guard must remain off'
            stack.enter_context(patch.object(port, '_eligible', lambda *a, **kw: True))
            if args.interpreter:
                enable_interpreter_rne(stack)
                stack.enter_context(patch.object(ar, '_use_triton', lambda *a, **kw: True))
            for sym in ('block_attn_res_rms_norm', 'block_attn_res_rms_norm_3way'):
                fn = getattr(ar, sym)
                def wrapped(blocks, partial, *a, _fn=fn, _sym=sym, **kw):
                    y = _fn(blocks, partial, *a, **kw)
                    ys = y if isinstance(y, tuple) else (y,)
                    assert all(b.dtype == torch.bfloat16 for b in blocks)
                    counts[(_sym, partial.dtype, ys[0].dtype)] += 1
                    assert all(t.shape == partial.shape and t.dtype == ys[0].dtype for t in ys)
                    return y
                stack.enter_context(patch.object(ar, sym, wrapped))
            got, pre = exercise(mod, model, ids, cu, probe, mode, port, counts)
            print(f'{mode} call_counts={pre}', flush=True)
            assert sum(v for (s, _, _), v in pre.items() if s.endswith('3way')) == 2, pre
            assert pre['block_attn_res_rms_norm', torch.bfloat16, torch.bfloat16] == 10, pre
            assert pre['block_attn_res_rms_norm', torch.float32, torch.bfloat16] == 12, pre
            assert pre['block_attn_res_rms_norm', torch.bfloat16, torch.float32] == 1, pre
            assert pre['block_attn_res_rms_norm_3way', torch.bfloat16, torch.bfloat16] == 2, pre
        print(' candidate vs stock', mode, flush=True)
        compare(stock, got, args.interpreter)
        if candidate_base is None:
            candidate_base = got
        else:
            print(' candidate vs candidate/off', mode, flush=True)
            compare(candidate_base, got, False)
    print('PASS')

if __name__ == '__main__':
    main()
