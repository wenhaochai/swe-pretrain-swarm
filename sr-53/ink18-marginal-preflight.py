"""Run with python -I /path/to/ink18-marginal-preflight.py [payload_dir]. CPU only."""
import json
import os
from pathlib import Path
import sys
import tempfile

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, models

payload = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name('inkling18-args-marginal-60m')
sys.path.insert(0, str(payload.resolve()))
sys.dont_write_bytecode = True
os.environ['NANOTB_CPU_BF16_TEST'] = '0'
from model import Inkling2Mini, load
from cuda_kernels import DenseBF16CEWorkspace, FusedDenseBF16CE


def check(actual, expected, label, exact=False):
    tol = dict(rtol=0, atol=0) if exact else dict(rtol=2e-5, atol=3e-6)
    torch.testing.assert_close(actual, expected, **tol, msg=lambda msg: f'{label}: {msg}')


def surface(raw, owners):
    # Independent owner lookup; collisions exercise gradient accumulation into shared rows.
    chunks = raw.split([8, 4, 2, 2], dim=1)
    return torch.cat([chunk[rows] for chunk, rows in zip(chunks, owners)], dim=1)


def ce(h0, W0, owners, bias):
    h = h0.detach().clone().requires_grad_()
    V, D = W0.shape
    ws = DenseBF16CEWorkspace(3, V, D, h.device)
    if bias is not None:
        ws.head_bias = bias
    idx = torch.arange(h.shape[0]); tgt = (idx * 3 + 2) % V
    conj = torch.where(idx % 3 == 0, -1, torch.where(idx % 3 == 1, tgt, (tgt + 2) % V))
    weights = (1 + idx % 5).float() / 3
    args = (idx % 2 == 0).float()
    shard = torch.full_like(W0, float('nan')); stats = torch.full((2,), float('nan'))
    nll = torch.full_like(weights, float('nan'))
    loss = FusedDenseBF16CE.apply(h, W0.detach(), tgt, weights, args, weights.sum(), None,
        1., ws, shard, None, stats, conj, .23, True, .013, nll, owners, 1., False, True)
    loss.backward()

    # Independent eager/autograd objective in double precision on the raw owner table.
    hr = h0.detach().double().requires_grad_(); wr = W0.detach().double().requires_grad_()
    z = F.linear(hr, surface(wr, owners))
    if bias is not None:
        z = z + bias.detach().double()
    nr = F.cross_entropy(z, tgt, reduction='none')
    nc = F.cross_entropy(z, conj.clamp_min(0), reduction='none')
    obj = torch.where(conj >= 0, .77 * nr + .23 * nc, nr) + .013 * z.logsumexp(1).square()
    lr = (obj * weights).sum() / weights.sum()
    dh, dw = torch.autograd.grad(lr, (hr, wr))
    result = (loss.detach(), nll, stats, h.grad, shard)
    for name, a, b in zip(('loss','per-token NLL','args stats','hidden gradient','raw head gradient'), result,
                          (lr, nr, torch.stack([(nr * args).sum(), args.sum()]), dh, dw)):
        check(a, b.float(), 'CE ' + name)
    return result


def main():
    torch.set_num_threads(1); torch.manual_seed(701)
    cfg = dict(vocab=29, hidden=16, heads=2, kv_heads=1, head_dim=8, inter=24,
        layers=3, loop_start=1, loop_end=2, n_layers_per_attn_res_block=1, seq_len=16,
        sliding_window_size=5, d_rel=4, rel_extent=8, eos_id=28, bos_id=27)
    control = Inkling2Mini(dict(cfg, head_marginal=False), init_weights=True).eval()
    arm = Inkling2Mini(dict(cfg, head_marginal=True), init_weights=True).eval()
    v = torch.arange(cfg['vocab'])
    eo = torch.stack([v, v//2, (v+3)%7, v//4]); wo = torch.stack([v, v//3, v%9, (v+2)%6])
    ids = torch.tensor([[2, 1, 6, 28, 9, 7, 5], [6, 4, 1, 3, 5, 2, 11]])
    # Reference is a separate control trunk with manually materialized dense weights;
    # never use forward(), readout(), effective_lm_head_weight() or fold() as oracle.
    with torch.no_grad():
        control.set_surface_owners(eo, wo)
        control_logits = control(ids)
        control.set_surface_owners(None, None)
        w_ref = surface(control.lm_head.weight, wo)
        e_ref = surface(control.embed.weight, eo)
        control.embed.weight.copy_(e_ref)
        cu = torch.tensor([0,4,7,14], dtype=torch.int32)
        h = control.hidden(ids.flatten(), cu, 7)
        z0 = F.linear(h, w_ref).reshape(2,7,-1)
        check(control_logits, z0, 'control forward versus oracle', True)
        arm.set_surface_owners(eo, wo)
        check(arm.head_bias, torch.zeros_like(v, dtype=torch.float), 'initial zero bias', True)
        check(arm.readout(h, w_ref), z0.flatten(0,1), 'zero readout', True)
        check(arm(ids), z0, 'zero model', True)
    a = ce(h, arm.lm_head.weight, wo, None)
    b = ce(h, arm.lm_head.weight, wo, arm.head_bias)
    for x, y in zip(a,b):
        check(x, y, 'CE zero/control parity', True)
    print('PASS zero-bias control parity (logits, CE, NLL, gradients)', flush=True)

    bias = ((v * 7) % 29 - 14).float() / 8
    expected = z0 + bias
    with torch.no_grad():
        arm.head_bias.copy_(bias)
        check(arm.readout(h, w_ref), expected.flatten(0,1), 'biased readout')
        check(arm(ids), expected, 'biased forward')
    ce(h, arm.lm_head.weight, wo, arm.head_bias)
    print('PASS biased CE, individual NLL, args stats, hidden and raw DualSurface weight gradients', flush=True)

    with torch.no_grad(), tempfile.TemporaryDirectory() as td:
        root = Path(td)
        arm.fold_surface_weights_()
        check(arm.head_bias, bias, 'bias after fold', True)
        check(arm.embed.weight, e_ref, 'folded input weights', True)
        check(arm.lm_head.weight, w_ref, 'folded output weights', True)
        check(arm(ids), expected, 'folded model')
        torch.save(arm.state_dict(), root/'model.pt')
        (root/'config.json').write_text(json.dumps({'model':arm.c}))
        Tokenizer(models.WordLevel({str(i):i for i in v.tolist()}, unk_token='0')).save(str(root/'tokenizer.json'))
        score = load(td, 'cpu')
        check(score.model.head_bias, bias, 'reloaded bias', True)
        frozen = {k:x.clone() for k,x in score.model.state_dict().items()}
        first = score.logits(ids).clone()
        check(first, expected, 'reloaded scoring API')
        check(score.logits(ids[:, :4]), expected[:, :4], 'prefix/truncation causality')
        changed = ids.clone(); changed[:, 4:] = 17
        check(score.logits(changed)[:, :4], expected[:, :4], 'suffix substitution causality')
        check(score.logits(ids[:1, 4:]), expected[:1, 4:], 'EOS reset and row isolation')
        check(score.logits(ids.flip(0)), expected.flip(0), 'batch order independence')
        check(score.logits(ids), first, 'interleaved repeat', True)
        for k,x in score.model.state_dict().items():
            check(x, frozen[k], 'scoring mutated ' + k, True)
    print('PASS DualSurface fold, checkpoint reload, scorer reference, causality and statelessness')


if __name__ == '__main__':
    main()
