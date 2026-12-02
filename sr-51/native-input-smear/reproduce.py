"""Standalone <eos>-isolated gated input bigram smear on sequential stock Qwen + marginal."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

here = Path(__file__).resolve().parent.parent/'native32k-directed'
sys.path[:0] = [str(here), str(here/'recipe'), '/task']
import model as M
import train as trainer
from importlib.util import spec_from_file_location, module_from_spec
from count_init import sample_pairs
from nanotb import score, bpb
from nanotb.appl import decode_offsets

spec = spec_from_file_location('native_pair', here.parent/'native-init-pair/reproduce.py')
pair = module_from_spec(spec); spec.loader.exec_module(pair)


class VarlenSDPA:
    def flash_attn_varlen_func(self, q, k, v, cu, cv, m, n, causal):
        assert torch.equal(cu, cv) and causal
        out = []
        for a, b in zip(cu[:-1].tolist(), cu[1:].tolist()):
            out.append(F.scaled_dot_product_attention(*(z[a:b].transpose(0, 1) for z in (q, k, v)), is_causal=True).transpose(0, 1))
        return torch.cat(out, 0)


class SmearQwen3(M.Qwen3):
    def __init__(self, c=M.CONFIG):
        super().__init__(c)
        r = max(16, c['hidden'] // 4)
        self.smear_r = r
        self.smear_gate = nn.Parameter(torch.zeros(r))
        self.smear_lambda = nn.Parameter(torch.zeros(1))

    @torch.no_grad()
    def init_weights(self, seed):
        super().init_weights(seed)
        self.smear_gate.zero_()
        self.smear_lambda.zero_()

    def hidden(self, ids, cos, sin, cu_seqlens, max_seqlen):
        x0 = self.embed(ids).to(torch.bfloat16)
        N, D = x0.shape
        prev = torch.zeros_like(x0)
        if N > 1:
            prev[1:] = x0[:-1]
            starts = cu_seqlens[:-1].to(torch.long)
            prev[starts[starts > 0]] = 0
        gate = torch.sigmoid((x0[:, :self.smear_r].float() @ self.smear_gate).unsqueeze(-1))
        x = x0 + (self.smear_lambda * gate).to(x0.dtype) * prev
        for blk in self.layers:
            x = blk(x, cos, sin, cu_seqlens, max_seqlen)
        return M.rms_norm(x, self.norm, self.c['eps'])


def biased_chunk(h, W, tgt, w, inv_n, out, bias):
    logits = (h @ W.T).float() + bias
    lse = torch.logsumexp(logits, -1)
    rows = torch.arange(len(tgt), device=tgt.device)
    loss = ((lse - logits[rows, tgt]) * w).sum()
    p = torch.exp(logits - lse[:, None])
    p[rows, tgt] -= 1
    out.copy_(p * (w * inv_n)[:, None])
    return loss


def verify():
    M._FA3 = VarlenSDPA()
    c = dict(M.CONFIG, vocab=64, hidden=32, head_dim=8, heads=4, kv_heads=4, inter=64, layers=2, seq_len=16)
    base_net = M.Qwen3(c); base_net.init_weights(11); base_net.eval()
    smear_net = SmearQwen3(c); smear_net.init_weights(11); smear_net.eval()
    rope = M.rope_tables(16, 8, c['rope_theta'], 'cpu')
    ids = torch.tensor([3, 5, 8, 0, 9, 4, 2, 11, 13, 0, 6, 1, 7, 10, 12, 14])
    cu = torch.tensor([0, 4, 5, 10, 16], dtype=torch.int32)
    with torch.no_grad():
        assert torch.equal(base_net.hidden(ids, *rope, cu, 6), smear_net.hidden(ids, *rope, cu, 6))
        smear_net.smear_lambda.fill_(0.5)
        smear_net.smear_gate.copy_(torch.linspace(-0.5, 0.5, smear_net.smear_r))
        ref = smear_net.hidden(ids, *rope, cu, 6)
        alt_future = ids.clone(); alt_future[11:] = (alt_future[11:] + 19) % 64
        assert torch.equal(ref[:11], smear_net.hidden(alt_future, *rope, cu, 6)[:11])
        alt_prev_doc = ids.clone(); alt_prev_doc[:4] = (alt_prev_doc[:4] + 29) % 64; alt_prev_doc[4] = 31
        assert torch.equal(ref[5:], smear_net.hidden(alt_prev_doc, *rope, cu, 6)[5:])


def main():
    verify()
    fixture, panel, out = map(lambda x: Path(x).resolve(), sys.argv[1:])
    out.mkdir(); torch.set_num_threads(3); M._FA3 = VarlenSDPA(); M.Qwen3 = SmearQwen3
    off = np.load(fixture/'train/offsets.npy', allow_pickle=False)
    root = Path('/data/train'); alloff = np.load(root/'offsets.npy', allow_pickle=False)
    src = np.memmap(root/'tokens.bin', mode='r', dtype=np.uint32)
    tf = fixture/'tokenizer/tokenizer.json'; tok = Tokenizer.from_file(str(tf))
    special = [v['id'] for v in json.loads(tf.read_text())['added_tokens'] if v.get('special')]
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
        trainer._ce_chunk_c = lambda *args: biased_chunk(*args, bias)
        net, st = pair.fit(seed, False, src, off, starts, c, rope, special)
        assert st['batch_sha256'] == ref['stats'][1]['batch_sha256']
        per = []
        with torch.inference_mode():
            for (ids, nb, npos, sel), old in zip(docs, ref['per_repo_bytes_and_bits']):
                assert nb == old[0]; bits = 0.0; seen = 0
                for lo, hi, s, _ in bpb.plan(len(ids), 128, None, ids[0]):
                    at = sel[(sel >= max(s, lo+1)) & (sel < hi)]
                    if not len(at): continue
                    x = torch.tensor(ids[lo:at[-1]]); j = torch.tensor(at - lo - 1)
                    y = torch.tensor([ids[i] for i in at]); n = len(x)
                    cu = torch.tensor([0, n], dtype=torch.int32); seen += len(at)
                    h = net.hidden(x, rope[0][:n], rope[1][:n], cu, n)
                    raw = (h[j] @ net.lm_head.weight.bfloat16().T).float()
                    bits += bpb._bits_of(raw + bias, y).sum()
                assert seen == len(sel); per.append([nb, old[4], bits * npos / seen])
        p = np.array(per); tot = p.sum(0); vals = tot[1:] / tot[0]
        assert abs(vals[0] - ref['bpb'][3]) < 1e-10
        boot = p[np.random.default_rng(52).integers(len(p), size=(10000, len(p)))].sum(1)
        d = (boot[:, 2] - boot[:, 1]) / boot[:, 0]
        res = dict(seed=seed, steps=len(starts), input_positions=len(starts)*128, order=['plain_embed', 'input_bigram_smear'], bpb=vals.tolist(), delta=float(vals[1] - vals[0]), interval=np.quantile(d, [.025, .975]).tolist(), wins=int((p[:, 2] < p[:, 1]).sum()), learned_smear_lambda=float(net.smear_lambda.item()), learned_gate_norm=float(net.smear_gate.norm().item()), init_and_causal_verified=True, fit=st, per_repo_bytes_bits=per)
        (out/f'{seed}.json').write_text(json.dumps(res, indent=2) + '\n'); print(seed, vals.tolist(), res['delta'], res['interval'], res['wins'], res['learned_smear_lambda'], flush=True)


if __name__ == '__main__':
    main()
