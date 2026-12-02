"""Fixed D64 one-pass CPU model and paired all-target training / masked scoring."""
import hashlib
import math
from pathlib import Path
import sys

import numpy as np
import torch

STOCK = Path('/opt/start/arch/inkling_2_mini')
sys.path[:0] = [str(STOCK), '/task']
import model as IM
import train as IT
from nanotb import bpb

CFG = dict(IM.CONFIG, vocab=32768, hidden=64, inter=84, layers=24,
           n_layers_per_attn_res_block=3, loop_start=3, loop_end=3, loop_num_passes=1,
           heads=3, kv_heads=1, head_dim=16, sliding_window_size=64, d_rel=8, rel_extent=64,
           loop_gate_rank=8, seq_len=128, checkpoint_loop=False)


def sha(arr):
    return hashlib.sha256(memoryview(np.ascontiguousarray(arr)).cast('B')).hexdigest()


def fresh(seed, cfg=CFG):
    net = IM.Inkling2Mini(cfg)
    del net.message_queries
    net.register_buffer('message_queries', torch.empty(0))
    net.init_weights(seed)
    w = net.lm_head.weight
    with torch.no_grad():
        g = torch.Generator().manual_seed(seed + 10007)
        torch.nn.init.trunc_normal_(w, 0., 1., -3., 3., generator=g)
        w.div_(math.sqrt(cfg['hidden']))
    return net


def state_hash(net):
    h = hashlib.sha256()
    for name, v in net.state_dict().items():
        h.update(name.encode()); h.update(v.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def train_rows(tokens, offsets, seed):
    lens = np.maximum(0, offsets[:, 1] - offsets[:, 0] - 127)
    ends = lens.cumsum()
    g = np.random.default_rng(seed + 481).integers(ends[-1], size=128)
    docs = ends.searchsorted(g, side='right')
    starts = offsets[docs, 0] + g - (ends[docs] - lens[docs])
    assert np.all(starts >= offsets[docs, 0]) and np.all(starts+128 <= offsets[docs, 1])
    return np.stack([tokens[s:s+128] for s in starts]).astype(np.int64)


def logits(raw, bias):
    return 23.0 * torch.sigmoid((raw.float() + 5.0) / 7.5) + bias


def ce_chunk(h, weight, tgt, mask, inv_n, out, bias):
    raw = (h @ weight.t()).float()
    unit = torch.sigmoid((raw + 5.) / 7.5)
    z = 23. * unit + bias
    lse = torch.logsumexp(z, -1)
    rows = torch.arange(len(tgt))
    loss = ((lse - z[rows, tgt]) * mask).sum()
    p = (z-lse[:, None]).exp(); p[rows, tgt] -= 1.
    out.copy_(p * ((23./7.5)*unit*(1.-unit)) * (mask * inv_n)[:, None])
    return loss


def boundaries(x, eos):
    starts = torch.nonzero(x[:-1] == eos).flatten() + 1
    return torch.cat((torch.zeros(1, dtype=torch.long), starts, torch.tensor([len(x)]))).int()


def train(net, rows, bias, eos):
    opt = IT.MuonH(net)
    gw = torch.zeros_like(net.lm_head.weight)
    weights = torch.ones(128); weights[-1] = 0.
    assert rows.shape == (128, 128) and torch.isfinite(bias).all()
    # As in the U study, a complete training example belongs to one document.
    assert not (rows[:, :-1] == eos).any(), 'unexpected internal EOS in training rows'
    IT._ce_chunk_c = lambda *args: ce_chunk(*args, bias)
    net.train(); losses = []
    for step, row in enumerate(rows):
        x = torch.from_numpy(row); h = net.hidden(x, boundaries(x, eos), len(x))
        loss = IT.ChunkedCE.apply(h, net.lm_head.weight, x.roll(-1), weights, 32, gw)
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite training loss')
        loss.backward(); net.lm_head.weight.grad = gw
        factor = IT.lr_factor(step, len(rows)); opt.step(.01*factor, .004*factor)
        net.zero_grad(set_to_none=True); losses.append(float(loss.detach()))
        if (step+1) % 32 == 0:
            print('updates', step+1, flush=True)
    return dict(steps=len(rows), targets=127*len(rows), first16=float(np.mean(losses[:16])),
                last16=float(np.mean(losses[-16:])), batch_sha256=sha(rows))


def windows(ids, mask, L=128):
    assert len(ids) == len(mask) and len(ids) > 0 and not mask[0]
    for lo, hi, s, prepend in bpb.plan(len(ids), L, None, int(ids[0])):
        assert not prepend
        start = max(lo+1, s)
        idx = np.flatnonzero(mask[start:hi]) + start
        if len(idx):
            yield lo, hi, idx


@torch.inference_mode()
def evaluate(net, bias, eos, panel):
    net.eval(); w = net.lm_head.weight.bfloat16().t().contiguous()
    result = []
    for doc_id, ids, mask, nb in panel:
        seen = 0; bits = 0.
        for lo, hi, idx in windows(ids, mask):
            x = torch.from_numpy(ids[lo:hi]); cu = boundaries(x, eos)
            h = net.hidden(x, cu, len(x))
            pred = h[torch.from_numpy(idx-lo-1)] @ w
            b = bpb._bits_of(logits(pred, bias), torch.from_numpy(ids[idx]))
            bits += float(b.sum(dtype=np.float64)); seen += len(b)
        assert seen == int(mask.sum()) and math.isfinite(bits)
        result.append(dict(doc=doc_id, arg_bytes=nb, targets=seen, bits=bits))
        if len(result) % 8 == 0:
            print('evaluated repos', len(result), '/', len(panel), flush=True)
    return result


def report(seeds):
    ordered = [[s[a]['repos'] for a in ('U0', 'U7')] for s in seeds]
    assert len(ordered) == 2
    ref = [(r['doc'],r['arg_bytes'],r['targets']) for r in ordered[0][0]]
    assert len({x[0] for x in ref}) == len(ref) == 48 and all(
        [(r['doc'],r['arg_bytes'],r['targets']) for r in arm] == ref for pair in ordered for arm in pair)
    den = np.array([r[1] for r in ref]); assert den.sum() > 0
    bits = np.array([[[r['bits'] for r in arm] for arm in pair] for pair in ordered])
    vals = bits.sum(axis=2) / den.sum(); diffs = vals[:,1] - vals[:,0]
    ii = np.random.default_rng(52).integers(48, size=(10000,48)); bd = den[ii].sum(1); ok = bd > 0
    delta = (bits[:,1]-bits[:,0]).mean(axis=0)[ii[ok]].sum(1) / bd[ok]
    return dict(bpb_by_seed_U0_U7=vals.tolist(), delta_U7_minus_U0=diffs.tolist(),
                mean_delta=float(diffs.mean()), positive_both_seeds=bool((diffs<0).all()),
                paired_repo_ci95=np.quantile(delta,[.025,.975]).tolist(), valid_bootstrap=int(ok.sum()),
                repo_wins_by_seed=(bits[:,1]<bits[:,0]).sum(1).tolist(),
                bytes=int(den.sum()), targets=sum(x[2] for x in ref), zero_byte_repos=int((den==0).sum()))
