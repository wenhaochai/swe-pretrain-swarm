"""Interaction of asymmetric sigmoid logit softcap (23*sigmoid((x+5)/7.5)) with fixed TRAIN marginal bias."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

here = Path(__file__).resolve().parent.parent / 'native32k-directed'
sys.path[:0] = [str(here), str(here / 'recipe'), '/task']
from smoke import SDPA
import model as M
import train as trainer
from importlib.util import spec_from_file_location, module_from_spec
from count_init import sample_pairs
from nanotb import score, bpb
from nanotb.appl import decode_offsets

spec = spec_from_file_location('native_pair', here.parent / 'native-init-pair/reproduce.py')
pair = module_from_spec(spec)
spec.loader.exec_module(pair)


def apply_mode_logits(raw, bias, mode):
    if mode == 'unbiased_softcap':
        unit = torch.sigmoid((raw + 5.0) / 7.5)
        return 23.0 * unit, unit
    if mode == 'postbias_softcap':
        unit = torch.sigmoid((raw + bias + 5.0) / 7.5)
        return 23.0 * unit, unit
    if mode == 'prebias_softcap':
        unit = torch.sigmoid((raw + 5.0) / 7.5)
        return 23.0 * unit + bias, unit
    raise ValueError(f'unknown mode: {mode}')


def softcap_chunk(h, W, tgt, w, inv_n, out, bias, mode):
    raw = (h @ W.T).float()
    logits, unit = apply_mode_logits(raw, bias, mode)
    lse = torch.logsumexp(logits, -1)
    rows = torch.arange(len(tgt), device=tgt.device)
    loss = ((lse - logits[rows, tgt]) * w).sum()
    p = torch.exp(logits - lse[:, None])
    p[rows, tgt] -= 1.0
    p *= (23.0 / 7.5) * unit * (1.0 - unit)
    out.copy_((p * (w * inv_n)[:, None]).to(out.dtype))
    return loss


def verify():
    torch.manual_seed(19)
    N, D, V = 11, 16, 37
    h = torch.randn(N, D, dtype=torch.float32)
    W = torch.randn(V, D, dtype=torch.float32)
    bias = torch.linspace(-3.0, 6.0, V, dtype=torch.float32)
    bias -= bias.mean()
    tgt = torch.randint(0, V, (N,))
    w = torch.ones(N, dtype=torch.float32)
    w[-1] = 0.0
    inv_n = 1.0 / w.sum()
    for mode in ('unbiased_softcap', 'postbias_softcap', 'prebias_softcap'):
        out = torch.empty(N, V, dtype=torch.float32)
        loss = softcap_chunk(h, W, tgt, w, inv_n, out, bias, mode)
        raw_ref = (h @ W.T).detach().requires_grad_(True)
        lg_ref, _ = apply_mode_logits(raw_ref, bias, mode)
        ce = F.cross_entropy(lg_ref, tgt, reduction='none')
        loss_ref = (ce * w).sum()
        (g_ref,) = torch.autograd.grad(loss_ref * inv_n, raw_ref)
        assert torch.allclose(loss, loss_ref, atol=1e-5, rtol=1e-5)
        assert (out - g_ref).abs().max().item() < 1e-6


def main():
    verify()
    fixture, panel, out = map(lambda x: Path(x).resolve(), sys.argv[1:])
    out.mkdir()
    torch.set_num_threads(3)
    M._FA3 = SDPA()
    off = np.load(fixture / 'train/offsets.npy', allow_pickle=False)
    root = Path('/data/train')
    alloff = np.load(root / 'offsets.npy', allow_pickle=False)
    src = np.memmap(root / 'tokens.bin', mode='r', dtype=np.uint32)
    tf = fixture / 'tokenizer/tokenizer.json'
    tok = Tokenizer.from_file(str(tf))
    special = [v['id'] for v in json.loads(tf.read_text())['added_tokens'] if v.get('special')]
    c = dict(M.CONFIG, hidden=64, head_dim=16, heads=4, kv_heads=4, inter=160, layers=2, seq_len=128)
    rope = M.rope_tables(128, 16, c['rope_theta'], 'cpu')
    offlens = np.maximum(0, off[:, 1] - off[:, 0] - 127)
    ends = offlens.cumsum()
    codec = SimpleNamespace(detokenize=lambda ids: tok.decode(ids, skip_special_tokens=False))
    docs = []
    rng = np.random.default_rng(527)
    for idx in np.load(panel / 'eval_ids.npy', allow_pickle=False):
        lo, hi = alloff[idx]
        assert not np.any(off[:, 0] == lo) and src[hi - 1] == M.EOS_ID
        text = codec.detokenize(src[lo:hi - 1].tolist())
        ids = tok.encode(text, add_special_tokens=False).ids
        assert codec.detokenize(ids) == text
        spans = score.tool_args_spans(text, score.tool_call_spans(text, score.assistant_spans(text)))
        offsets = decode_offsets(codec, ids, text)
        assert offsets is not None
        pos = np.flatnonzero(score.model_output_mask(text, offsets, spans))
        docs.append((ids, score.span_bytes(text, spans), len(pos), np.sort(rng.choice(pos, min(len(pos), 32), replace=False))))

    modes = ('unbiased_softcap', 'postbias_softcap', 'prebias_softcap')
    order = ['unbiased_uncapped', 'unbiased_softcap', 'biased_uncapped', 'postbias_softcap', 'prebias_softcap']

    for seed in (0, 1):
        rng = np.random.default_rng(seed + 481)
        g = rng.integers(ends[-1], size=128)
        ix = ends.searchsorted(g, side='right')
        starts = off[ix, 0] + g - (ends[ix] - offlens[ix])
        pairs = sample_pairs(src, off, set(), c['vocab'], seed + 8301)
        counts = np.bincount(pairs % c['vocab'], minlength=c['vocab'])
        bias = torch.from_numpy(np.log1p(counts)).float()
        bias -= bias.mean()
        ref = json.loads((here.parent / 'native-bias-crossover/results.json').read_text())[seed]

        nets, fit_stats = {}, {}
        for mode in modes:
            trainer._ce_chunk_c = lambda *args, m=mode: softcap_chunk(*args, bias, m)
            net, st = pair.fit(seed, False, src, off, starts, c, rope, special)
            assert st['batch_sha256'] == ref['stats'][1]['batch_sha256']
            nets[mode] = net
            fit_stats[mode] = st

        per = []
        with torch.inference_mode():
            for (ids, nb, npos, sel), old in zip(docs, ref['per_repo_bytes_and_bits']):
                assert nb == old[0]
                sums = np.zeros(3)
                seen = 0
                for lo, hi, s, _ in bpb.plan(len(ids), 128, None, ids[0]):
                    at = sel[(sel >= max(s, lo + 1)) & (sel < hi)]
                    if not len(at):
                        continue
                    x = torch.tensor(ids[lo:at[-1]])
                    j = torch.tensor(at - lo - 1)
                    y = torch.tensor([ids[i] for i in at])
                    n = len(x)
                    cu = torch.tensor([0, n], dtype=torch.int32)
                    seen += len(at)
                    for k, mode in enumerate(modes):
                        net = nets[mode]
                        h = net.hidden(x, rope[0][:n], rope[1][:n], cu, n)
                        raw = (h[j] @ net.lm_head.weight.bfloat16().T).float()
                        lg, _ = apply_mode_logits(raw, bias, mode)
                        sums[k] += bpb._bits_of(lg, y).sum()
                assert seen == len(sel)
                scaled = sums * npos / seen
                per.append([nb, old[1], scaled[0], old[4], scaled[1], scaled[2]])

        p = np.array(per)
        tot = p.sum(0)
        vals = tot[1:] / tot[0]
        assert abs(vals[0] - ref['bpb'][0]) < 1e-10
        assert abs(vals[2] - ref['bpb'][3]) < 1e-10
        boot = p[np.random.default_rng(52).integers(len(p), size=(10000, len(p)))].sum(1)
        contrasts = {}
        for name, a, b in [
            ('softcap_vs_uncapped_unbiased', 1, 2),
            ('postbias_softcap_vs_biased_uncapped', 3, 4),
            ('prebias_softcap_vs_biased_uncapped', 3, 5),
            ('prebias_vs_postbias_softcap', 4, 5),
            ('prebias_softcap_vs_unbiased_softcap', 2, 5),
        ]:
            d = (boot[:, b] - boot[:, a]) / boot[:, 0]
            contrasts[name] = dict(
                delta=float(vals[b - 1] - vals[a - 1]),
                interval=np.quantile(d, [0.025, 0.975]).tolist(),
                wins=int((p[:, b] < p[:, a]).sum()),
            )
        res = dict(
            seed=seed,
            steps=len(starts),
            input_positions=len(starts) * 128,
            order=order,
            bpb=vals.tolist(),
            contrasts=contrasts,
            jacobian_autograd_verified=True,
            fit=fit_stats,
            per_repo_bytes_bits=per,
        )
        (out / f'{seed}.json').write_text(json.dumps(res, indent=2) + '\n')
        print(seed, vals.tolist(), contrasts, flush=True)


if __name__ == '__main__':
    main()
