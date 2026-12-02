"""Sandwich-LN residual entry normalization and post-sublayer gain radii on native Qwen3 + marginal_bias + asym23_prebias."""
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

ORIG_QWEN3 = M.Qwen3

ARMS = {
    'x0_scaled': ('scaled', 1.0, 1.0),
    'x0_rms': ('rms', 1.0, 1.0),
    'x0_rms_post025': ('rms', 0.25, 0.25),
    'x0_rms_attn0125_mlp025': ('rms', 0.125, 0.25),
}


def make_qwen3_cls(entry_mode, attn_post_init, mlp_post_init):
    class SandwichQwen3(ORIG_QWEN3):
        @torch.no_grad()
        def init_weights(self, seed):
            super().init_weights(seed)
            if attn_post_init != 1.0 or mlp_post_init != 1.0:
                for blk in self.layers:
                    blk.post_attn_layernorm.fill_(attn_post_init)
                    blk.post_mlp_layernorm.fill_(mlp_post_init)

        def embed_entry(self, ids):
            e = self.embed(ids)
            if entry_mode == 'raw':
                return e.to(torch.bfloat16)
            if entry_mode == 'scaled':
                return (e.float() * self.c['hidden']).to(torch.bfloat16)
            if entry_mode == 'rms':
                return F.rms_norm(e.float(), (self.c['hidden'],), eps=self.c['eps']).to(torch.bfloat16)
            raise ValueError(entry_mode)

        def hidden(self, ids, cos, sin, cu_seqlens, max_seqlen):
            x = self.embed_entry(ids)
            for blk in self.layers:
                x = blk(x, cos, sin, cu_seqlens, max_seqlen)
            return M.rms_norm(x, self.norm, self.c['eps'])

        @torch.no_grad()
        def fold_entry_into_stock(self):
            stock = ORIG_QWEN3(self.c)
            stock.load_state_dict(self.state_dict())
            if entry_mode == 'scaled':
                stock.embed.weight.mul_(self.c['hidden'])
            elif entry_mode == 'rms':
                stock.embed.weight.copy_(
                    F.rms_norm(stock.embed.weight.float(), (self.c['hidden'],), eps=self.c['eps'])
                )
            return stock.eval()

    return SandwichQwen3


def apply_asym23(raw, bias):
    unit = torch.sigmoid((raw + 5.0) * (1.0 / 7.5))
    return 23.0 * unit + bias, unit


def asym23_chunk(h, W, tgt, w, inv_n, out, bias):
    raw = (h @ W.T).float()
    logits, unit = apply_asym23(raw, bias)
    lse = torch.logsumexp(logits, -1)
    rows = torch.arange(len(tgt), device=tgt.device)
    loss = ((lse - logits[rows, tgt]) * w).sum()
    p = torch.exp(logits - lse[:, None])
    p[rows, tgt] -= 1.0
    p *= (23.0 / 7.5) * unit * (1.0 - unit)
    out.copy_((p * (w * inv_n)[:, None]).to(out.dtype))
    return loss


def gain_summary(net):
    return dict(
        post_attn_rms=[float(blk.post_attn_layernorm.float().pow(2).mean().sqrt().item()) for blk in net.layers],
        post_mlp_rms=[float(blk.post_mlp_layernorm.float().pow(2).mean().sqrt().item()) for blk in net.layers],
    )


def verify():
    M._FA3 = SDPA()
    torch.manual_seed(31)
    N, D, V = 11, 16, 37
    h = torch.randn(N, D, dtype=torch.float32)
    W = torch.randn(V, D, dtype=torch.float32)
    bias = torch.linspace(-3.0, 6.0, V, dtype=torch.float32)
    bias -= bias.mean()
    tgt = torch.randint(0, V, (N,))
    w = torch.ones(N, dtype=torch.float32)
    w[-1] = 0.0
    inv_n = 1.0 / w.sum()
    out = torch.empty(N, V, dtype=torch.float32)
    loss = asym23_chunk(h, W, tgt, w, inv_n, out, bias)
    raw_ref = (h @ W.T).detach().requires_grad_(True)
    lg_ref, _ = apply_asym23(raw_ref, bias)
    loss_ref = (F.cross_entropy(lg_ref, tgt, reduction='none') * w).sum()
    (g_ref,) = torch.autograd.grad(loss_ref * inv_n, raw_ref)
    assert torch.allclose(loss, loss_ref, atol=1e-5, rtol=1e-5)
    assert (out - g_ref).abs().max().item() < 1e-6

    c_small = dict(M.CONFIG, vocab=64, hidden=32, head_dim=16, heads=2, kv_heads=2, inter=64, layers=2, seq_len=16)
    rope = M.rope_tables(16, 16, c_small['rope_theta'], 'cpu')
    ids = torch.randint(0, 64, (13,))
    cu = torch.tensor([0, 13], dtype=torch.int32)
    g_noise = torch.Generator().manual_seed(77)
    noise = torch.randn(64, 32, generator=g_noise) * 0.07
    for arm, cfg in ARMS.items():
        cls = make_qwen3_cls(*cfg)
        net = cls(c_small)
        net.init_weights(5)
        with torch.no_grad():
            net.embed.weight.add_(noise)
        net.eval()
        folded = net.fold_entry_into_stock()
        with torch.inference_mode():
            h_live = net.hidden(ids, rope[0][:13], rope[1][:13], cu, 13)
            h_fold = folded.hidden(ids, rope[0][:13], rope[1][:13], cu, 13)
        assert torch.equal(h_live, h_fold), f'Fold mismatch on {arm}'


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

    modes = ('x0_scaled', 'x0_rms', 'x0_rms_post025', 'x0_rms_attn0125_mlp025')
    order = ['asym23_ctrl', 'x0_scaled', 'x0_rms', 'x0_rms_post025', 'x0_rms_attn0125_mlp025']
    refs = json.loads((here.parent / 'native-softcap-marginal/results.json').read_text())

    for seed in (0, 1):
        rng = np.random.default_rng(seed + 481)
        g = rng.integers(ends[-1], size=128)
        ix = ends.searchsorted(g, side='right')
        starts = off[ix, 0] + g - (ends[ix] - offlens[ix])
        pairs = sample_pairs(src, off, set(), c['vocab'], seed + 8301)
        counts = np.bincount(pairs % c['vocab'], minlength=c['vocab'])
        bias = torch.from_numpy(np.log1p(counts)).float()
        bias -= bias.mean()
        ref = refs[seed]
        expected_sha = ref['fit']['prebias_softcap']['batch_sha256']
        trainer._ce_chunk_c = lambda *args, b=bias: asym23_chunk(*args, b)

        nets, fit_stats = {}, {}
        probe_ids = torch.tensor(docs[0][0][:64], dtype=torch.long)
        probe_cu = torch.tensor([0, len(probe_ids)], dtype=torch.int32)
        try:
            for mode in modes:
                M.Qwen3 = make_qwen3_cls(*ARMS[mode])
                net, st = pair.fit(seed, False, src, off, starts, c, rope, special)
                assert st['batch_sha256'] == expected_sha
                folded = net.fold_entry_into_stock()
                with torch.inference_mode():
                    n_probe = len(probe_ids)
                    h_live = net.hidden(probe_ids, rope[0][:n_probe], rope[1][:n_probe], probe_cu, n_probe)
                    h_fold = folded.hidden(probe_ids, rope[0][:n_probe], rope[1][:n_probe], probe_cu, n_probe)
                assert torch.equal(h_live, h_fold)
                st['gains'] = gain_summary(folded)
                st['stock_fold_bitwise_equal'] = True
                nets[mode] = folded
                fit_stats[mode] = st
        finally:
            M.Qwen3 = ORIG_QWEN3

        per = []
        with torch.inference_mode():
            for (ids, nb, npos, sel), old in zip(docs, ref['per_repo_bytes_bits']):
                assert nb == old[0]
                sums = np.zeros(4)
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
                        lg, _ = apply_asym23(raw, bias)
                        sums[k] += bpb._bits_of(lg, y).sum()
                assert seen == len(sel)
                scaled = sums * npos / seen
                per.append([nb, old[5], scaled[0], scaled[1], scaled[2], scaled[3]])

        p = np.array(per)
        tot = p.sum(0)
        vals = tot[1:] / tot[0]
        assert abs(vals[0] - ref['bpb'][4]) < 1e-10
        boot = p[np.random.default_rng(52).integers(len(p), size=(10000, len(p)))].sum(1)
        contrasts = {}
        for name, a, b in [
            ('x0_scaled_vs_ctrl', 1, 2),
            ('x0_rms_vs_ctrl', 1, 3),
            ('x0_rms_vs_x0_scaled', 2, 3),
            ('post025_vs_x0_rms', 3, 4),
            ('post025_vs_ctrl', 1, 4),
            ('attn0125_mlp025_vs_post025', 4, 5),
            ('attn0125_mlp025_vs_x0_rms', 3, 5),
            ('attn0125_mlp025_vs_ctrl', 1, 5),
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
            arms={k: dict(entry_mode=v[0], attn_post_init=v[1], mlp_post_init=v[2]) for k, v in ARMS.items()},
            bpb=vals.tolist(),
            contrasts=contrasts,
            stock_fold_verified=True,
            fit=fit_stats,
            per_repo_bytes_bits=per,
        )
        (out / f'{seed}.json').write_text(json.dumps(res, indent=2) + '\n')
        print(seed, vals.tolist(), contrasts, flush=True)


if __name__ == '__main__':
    main()
