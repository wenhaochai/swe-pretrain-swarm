"""Zero-parameter <eos>-isolated multi-tap FFN input shift on sequential stock Qwen + marginal."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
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


def shift_multitap(h, cu):
    # First D/4 channels from t-1, next D/4 from t-2, remaining D/2 from t; zero across document starts.
    N, D = h.shape
    q = D // 4
    assert 4 * q == D
    starts = cu[:-1].to(torch.long)
    s1 = torch.zeros(N, q, dtype=h.dtype, device=h.device)
    if N > 1:
        s1[1:] = h[:-1, :q]
        s1[starts[starts > 0]] = 0
    s2 = torch.zeros(N, q, dtype=h.dtype, device=h.device)
    if N > 2:
        s2[2:] = h[:-2, q:2*q]
        s2[starts[starts > 0]] = 0
        nxt = starts + 1
        s2[nxt[nxt < N]] = 0
    return torch.cat([s1, s2, h[:, 2*q:]], dim=-1)


def block_post_shifted(x, o, wo, ln_pa, ln_pre_mlp, wg, wu, wd, ln_pm, eps, cu):
    N = x.shape[0]
    a = F.linear(o.reshape(N, -1), wo.to(torch.bfloat16))
    x = x + M.rms_norm(a, ln_pa, eps)
    h = shift_multitap(M.rms_norm(x, ln_pre_mlp, eps), cu)
    m = F.linear(F.silu(F.linear(h, wg.to(torch.bfloat16))) * F.linear(h, wu.to(torch.bfloat16)), wd.to(torch.bfloat16))
    return x + M.rms_norm(m, ln_pm, eps)


def forward_shifted(self, x, cos, sin, cu_seqlens, max_seqlen):
    q, k, v = M._PRE(x, self.input_layernorm, self.q_proj.weight, self.k_proj.weight, self.v_proj.weight,
                     self.q_norm, self.k_norm, cos, sin, self.H, self.KV, self.hd, self.eps)
    o = M.fa3().flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, causal=True)
    if isinstance(o, tuple):
        o = o[0]
    return block_post_shifted(x, o, self.o_proj.weight, self.post_attn_layernorm, self.post_attention_layernorm,
                              self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight, self.post_mlp_layernorm,
                              self.eps, cu_seqlens)


def biased_chunk(h, W, tgt, w, inv_n, out, bias):
    logits = (h @ W.T).float() + bias
    lse = torch.logsumexp(logits, -1)
    rows = torch.arange(len(tgt), device=tgt.device)
    loss = ((lse - logits[rows, tgt]) * w).sum()
    p = torch.exp(logits - lse[:, None])
    p[rows, tgt] -= 1
    out.copy_(p * (w * inv_n)[:, None])
    return loss


@torch.no_grad()
def verify():
    M._FA3 = VarlenSDPA()
    c = dict(M.CONFIG, vocab=64, hidden=32, head_dim=8, heads=4, kv_heads=4, inter=64, layers=2, seq_len=16)
    M.Block.forward = forward_shifted
    net = M.Qwen3(c); net.init_weights(7); net.eval()
    rope = M.rope_tables(16, 8, c['rope_theta'], 'cpu')
    ids = torch.tensor([[3, 5, 8, M.EOS_ID % 64, 9, 4, 2, 11, 13, M.EOS_ID % 64, 6, 1, 7, 10, 12, 14]])
    ids[0, 3] = 0; ids[0, 9] = 0
    cu = torch.tensor([0, 4, 5, 10, 16], dtype=torch.int32)
    base = net.hidden(ids[0], *rope, cu, 6)
    alt_future = ids[0].clone(); alt_future[11:] = (alt_future[11:] + 17) % 64
    assert torch.equal(base[:11], net.hidden(alt_future, *rope, cu, 6)[:11])
    alt_prev_doc = ids[0].clone(); alt_prev_doc[:4] = (alt_prev_doc[:4] + 23) % 64; alt_prev_doc[4] = 31
    assert torch.equal(base[5:], net.hidden(alt_prev_doc, *rope, cu, 6)[5:])


def main():
    verify()
    fixture, panel, out = map(lambda x: Path(x).resolve(), sys.argv[1:])
    out.mkdir(); torch.set_num_threads(3); M._FA3 = VarlenSDPA(); M.Block.forward = forward_shifted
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
        res = dict(seed=seed, steps=len(starts), input_positions=len(starts)*128, order=['unshifted', 'ffn_multitap_shift'], bpb=vals.tolist(), delta=float(vals[1] - vals[0]), interval=np.quantile(d, [.025, .975]).tolist(), wins=int((p[:, 2] < p[:, 1]).sum()), causal_and_eos_verified=True, fit=st, per_repo_bytes_bits=per)
        (out/f'{seed}.json').write_text(json.dumps(res, indent=2) + '\n'); print(seed, vals.tolist(), res['delta'], res['interval'], res['wins'], flush=True)


if __name__ == '__main__':
    main()
