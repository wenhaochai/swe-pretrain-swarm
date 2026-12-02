"""Tail checkpoint averaging on stock native Qwen + fixed TRAIN marginal."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from tokenizers import Tokenizer

here = Path(__file__).resolve().parent.parent/'native32k-directed'
sys.path[:0] = [str(here), str(here/'recipe'), '/task']
from smoke import SDPA
import model as M
import train as trainer
from train import MuonH, ChunkedCE, lr_factor
from count_init import sample_pairs
from nanotb import score, bpb
from nanotb.appl import decode_offsets


def biased_chunk(h, W, tgt, w, inv_n, out, bias):
    logits = (h @ W.T).float() + bias
    lse = torch.logsumexp(logits, -1)
    rows = torch.arange(len(tgt), device=tgt.device)
    loss = ((lse - logits[rows, tgt]) * w).sum()
    p = torch.exp(logits - lse[:, None])
    p[rows, tgt] -= 1
    out.copy_(p * (w * inv_n)[:, None])
    return loss


def fit_with_tail(seed, src, off, starts, c, rope, bias):
    trainer._ce_chunk_c = lambda *args: biased_chunk(*args, bias)
    net = M.Qwen3(c); net.init_weights(seed); t0 = time.monotonic()
    opt = MuonH(net); gw = torch.zeros_like(net.lm_head.weight)
    weights = torch.ones(128); weights[-1] = 0
    cu = torch.tensor([0, 128], dtype=torch.int32)
    sha = hashlib.sha256(); losses = []
    snaps = set(range(len(starts) - 28, len(starts) + 1, 4))
    assert len(snaps) == 8 and len(starts) in snaps
    acc = None; count = 0
    for step, start in enumerate(starts, 1):
        row = np.asarray(src[start:start+128], dtype=np.int64)
        assert M.EOS_ID not in row[:-1]; sha.update(row.tobytes())
        x = torch.from_numpy(row)
        h = net.hidden(x, *rope, cu, 128)
        loss = ChunkedCE.apply(h, net.lm_head.weight, torch.roll(x, -1), weights, 32, gw)
        loss.backward(); net.lm_head.weight.grad = gw
        f = lr_factor(step - 1, len(starts))
        opt.step(.01 * f, .004 * f); net.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        if step in snaps:
            sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
            acc = sd if acc is None else {k: acc[k] + sd[k] for k in acc}
            count += 1
    assert count == 8 and np.isfinite(losses).all()
    plain = copy.deepcopy(net).eval(); sphere = copy.deepcopy(net).eval()
    final_sd = net.state_dict()
    avg_sd = {k: v / count for k, v in acc.items()}
    plain.load_state_dict(avg_sd)
    sph_sd = {}
    for k, v in avg_sd.items():
        if v.ndim == 2 and k != 'embed.weight':
            ref_n = torch.linalg.matrix_norm(final_sd[k])
            cur_n = torch.linalg.matrix_norm(v).clamp(min=1e-12)
            sph_sd[k] = v * (ref_n / cur_n)
        else:
            sph_sd[k] = v
    sphere.load_state_dict(sph_sd)
    return [net.eval(), plain, sphere], dict(batch_sha256=sha.hexdigest(), seconds=time.monotonic()-t0, snap_steps=sorted(snaps), last16=float(np.mean(losses[-16:])))


def main():
    fixture, panel, out = map(lambda x: Path(x).resolve(), sys.argv[1:])
    out.mkdir(); torch.set_num_threads(3); M._FA3 = SDPA()
    off = np.load(fixture/'train/offsets.npy', allow_pickle=False)
    root = Path('/data/train'); alloff = np.load(root/'offsets.npy', allow_pickle=False)
    src = np.memmap(root/'tokens.bin', mode='r', dtype=np.uint32)
    tok = Tokenizer.from_file(str(fixture/'tokenizer/tokenizer.json'))
    c = dict(M.CONFIG, hidden=64, head_dim=16, heads=4, kv_heads=4, inter=160, layers=2, seq_len=128)
    rope = M.rope_tables(128, 16, c['rope_theta'], 'cpu')
    offlens = np.maximum(0, off[:, 1] - off[:, 0] - 127); ends = offlens.cumsum()
    codec = SimpleNamespace(detokenize=lambda ids: tok.decode(ids, skip_special_tokens=False))
    docs = []; rng = np.random.default_rng(527)
    for idx in np.load(panel/'eval_ids.npy', allow_pickle=False):
        lo, hi = alloff[idx]; assert not np.any(off[:, 0] == lo) and src[hi-1] == M.EOS_ID
        text = codec.detokenize(src[lo:hi-1].tolist()); ids = tok.encode(text, add_special_tokens=False).ids
        assert codec.detokenize(ids) == text
        spans = score.tool_args_spans(text, score.tool_call_spans(text, score.assistant_spans(text)))
        offsets = decode_offsets(codec, ids, text); assert offsets is not None
        pos = np.flatnonzero(score.model_output_mask(text, offsets, spans))
        docs.append((ids, score.span_bytes(text, spans), len(pos), np.sort(rng.choice(pos, min(len(pos), 32), replace=False))))
    for seed in (0, 1):
        rng = np.random.default_rng(seed + 481); g = rng.integers(ends[-1], size=128)
        ix = ends.searchsorted(g, side='right'); starts = off[ix, 0] + g - (ends[ix] - offlens[ix])
        pairs = sample_pairs(src, off, set(), c['vocab'], seed + 8301)
        counts = np.bincount(pairs % c['vocab'], minlength=c['vocab'])
        bias = torch.from_numpy(np.log1p(counts)).float(); bias -= bias.mean()
        ref = json.loads((here.parent/'native-bias-crossover/results.json').read_text())[seed]
        nets, st = fit_with_tail(seed, src, off, starts, c, rope, bias)
        assert st['batch_sha256'] == ref['stats'][1]['batch_sha256']
        per = []
        with torch.inference_mode():
            for (ids, nb, npos, sel), old in zip(docs, ref['per_repo_bytes_and_bits']):
                assert nb == old[0]; sums = np.zeros(3); seen = 0
                for lo, hi, s, _ in bpb.plan(len(ids), 128, None, ids[0]):
                    at = sel[(sel >= max(s, lo+1)) & (sel < hi)]
                    if not len(at): continue
                    x = torch.tensor(ids[lo:at[-1]]); j = torch.tensor(at - lo - 1)
                    y = torch.tensor([ids[i] for i in at]); n = len(x); cu = torch.tensor([0, n], dtype=torch.int32); seen += len(at)
                    for k, net in enumerate(nets):
                        h = net.hidden(x, rope[0][:n], rope[1][:n], cu, n)
                        raw = (h[j] @ net.lm_head.weight.bfloat16().T).float()
                        sums[k] += bpb._bits_of(raw + bias, y).sum()
                assert seen == len(sel); per.append([nb, *(sums * npos / seen)])
        p = np.array(per); tot = p.sum(0); vals = tot[1:] / tot[0]
        assert abs(vals[0] - ref['bpb'][3]) < 1e-10
        boot = p[np.random.default_rng(52).integers(len(p), size=(10000, len(p)))].sum(1)
        contrasts = {}
        for name, a, b in [('plain_vs_final', 1, 2), ('sphere_vs_final', 1, 3), ('sphere_vs_plain', 2, 3)]:
            d = (boot[:, b] - boot[:, a]) / boot[:, 0]
            contrasts[name] = dict(delta=float(vals[b-1] - vals[a-1]), interval=np.quantile(d, [.025, .975]).tolist(), wins=int((p[:, b] < p[:, a]).sum()))
        res = dict(seed=seed, steps=len(starts), order=['final', 'plain_swa', 'sphere_swa'], bpb=vals.tolist(), contrasts=contrasts, fit=st, per_repo_bytes_bits=per)
        (out/f'{seed}.json').write_text(json.dumps(res, indent=2) + '\n'); print(seed, vals.tolist(), contrasts, flush=True)


if __name__ == '__main__':
    main()
