"""Foldable runtime-tokenizer lexical surface channel sharing on sequential stock Qwen3 + marginal."""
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
CODE_DELIMS = b' \t._(-/<,[=\\:$"\''


def gpt2_byte_decoder():
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def rfc8259_escape_bytes(b: bytes) -> bytes:
    out = bytearray()
    for ch in b:
        if ch == 92:
            out.extend(b'\\\\')
        elif ch == 34:
            out.extend(b'\\"')
        elif ch == 10:
            out.extend(b'\\n')
        elif ch == 13:
            out.extend(b'\\r')
        elif ch == 9:
            out.extend(b'\\t')
        else:
            out.append(ch)
    return bytes(out)


def build_surface_rows(tok_json_path: Path, vocab: int):
    raw_tok = json.loads(tok_json_path.read_text())
    special = {v['id'] for v in raw_tok['added_tokens'] if v.get('special')}
    bdec = gpt2_byte_decoder()
    pieces = [b''] * vocab
    for s, tid in raw_tok['model']['vocab'].items():
        if 0 <= tid < vocab and tid not in special:
            pieces[tid] = bytes(bdec[ch] for ch in s)

    mr = {pieces[i]: i for i in range(vocab) if i not in special and pieces[i]}
    fwd, escaped_targets = {}, set()
    for b_seq, tid in mr.items():
        b_esc = rfc8259_escape_bytes(b_seq)
        if b_esc != b_seq:
            dst = mr.get(b_esc, -1)
            if 0 <= dst < vocab and dst != tid:
                fwd[tid] = dst
                escaped_targets.add(dst)

    canon = np.arange(vocab, dtype=np.int64)
    used = set()
    for s, dst in sorted(fwd.items()):
        if s not in escaped_targets and s not in used and dst not in used:
            used.add(s)
            used.add(dst)
            canon[dst] = s
    for s, dst in sorted(fwd.items()):
        if s in escaped_targets:
            canon[dst] = canon[s]

    alnum_lut = bytearray(256)
    for c in range(48, 58):
        alnum_lut[c] = ord('#')
    for c in range(65, 91):
        alnum_lut[c] = c + 32
    for c in range(97, 123):
        alnum_lut[c] = c
    alnum_lut[95] = 95

    out = np.repeat(np.arange(vocab, dtype=np.int64)[:, None], 3, axis=1)
    d0, d1, d2 = {}, {}, {}
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        c = pieces[int(canon[i])]
        stem = c.lstrip(CODE_DELIMS).lower()
        if stem and all(alnum_lut[b] for b in stem):
            num = bytes(alnum_lut[b] for b in stem)
            k0, k1, k2 = (0, stem), (1, num[:3]), (2, num[-3:])
        else:
            k0 = k1 = k2 = (3, c)
        out[i, 0] = d0.setdefault(k0, i)
        out[i, 1] = d1.setdefault(k1, i)
        out[i, 2] = d2.setdefault(k2, i)

    cardinalities = [int(len(np.unique(out[:, j]))) for j in range(3)]
    return torch.from_numpy(out), dict(
        canon_escape_collapsed=int((canon != np.arange(vocab)).sum()),
        channel_unique_rows=cardinalities,
    )


def lexical_embed(ids, weight, rows):
    d = weight.shape[1]
    assert d % 8 == 0
    cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
    maps = (ids, *rows[ids].unbind(-1))
    return torch.cat([F.embedding(x, weight[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])], dim=-1)


SURFACE_ROWS = None


class LexicalQwen3(ORIG_QWEN3):
    def __init__(self, c=M.CONFIG):
        super().__init__(c)
        self.surface_rows = SURFACE_ROWS

    def embed_tokens(self, ids):
        if self.surface_rows is None:
            return self.embed(ids)
        return lexical_embed(ids, self.embed.weight, self.surface_rows.to(ids.device))

    @torch.no_grad()
    def fold_surface_rows(self):
        if self.surface_rows is not None:
            all_ids = torch.arange(self.embed.weight.shape[0], device=self.embed.weight.device)
            self.embed.weight.copy_(self.embed_tokens(all_ids))
            self.surface_rows = None

    def hidden(self, ids, cos, sin, cu_seqlens, max_seqlen):
        x = self.embed_tokens(ids).to(torch.bfloat16)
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
    global SURFACE_ROWS
    M._FA3 = SDPA()
    c = dict(M.CONFIG, vocab=64, hidden=32, head_dim=8, heads=4, kv_heads=4, inter=64, layers=2, seq_len=16)
    rows = torch.arange(64, dtype=torch.long).unsqueeze(1).repeat(1, 3)
    rows[10, :] = torch.tensor([2, 3, 4])
    rows[11, :] = torch.tensor([2, 3, 5])
    SURFACE_ROWS = rows
    net = LexicalQwen3(c)
    net.init_weights(17)
    # Perturb embed weights as Adam would during training, then verify fold -> stock Qwen3 is bitwise exact.
    with torch.no_grad():
        net.embed.weight.add_(0.05 * torch.randn_like(net.embed.weight))
    net.eval()
    rope = M.rope_tables(16, 8, c['rope_theta'], 'cpu')
    ids = torch.tensor([10, 11, 2, 3, 4, 5, 0, 19, 23, 10, 11, 7, 8, 9, 12, 13])
    cu = torch.tensor([0, 16], dtype=torch.int32)
    with torch.no_grad():
        unfolded = net.hidden(ids, *rope, cu, 16)
        alt_future = ids.clone()
        alt_future[9:] = (alt_future[9:] + 13) % 64
        assert torch.equal(unfolded[:9], net.hidden(alt_future, *rope, cu, 16)[:9])
        net.fold_surface_rows()
        stock = ORIG_QWEN3(c)
        stock.load_state_dict(net.state_dict())
        stock.eval()
        folded = stock.hidden(ids, *rope, cu, 16)
        assert torch.equal(unfolded, folded)


def main():
    global SURFACE_ROWS
    verify()
    fixture, panel, out = map(lambda x: Path(x).resolve(), sys.argv[1:])
    out.mkdir()
    torch.set_num_threads(3)
    M._FA3 = SDPA()
    tf = fixture / 'tokenizer/tokenizer.json'
    c = dict(M.CONFIG, hidden=64, head_dim=16, heads=4, kv_heads=4, inter=160, layers=2, seq_len=128)
    SURFACE_ROWS, row_meta = build_surface_rows(tf, c['vocab'])
    M.Qwen3 = LexicalQwen3

    off = np.load(fixture / 'train/offsets.npy', allow_pickle=False)
    root = Path('/data/train')
    alloff = np.load(root / 'offsets.npy', allow_pickle=False)
    src = np.memmap(root / 'tokens.bin', mode='r', dtype=np.uint32)
    tok = Tokenizer.from_file(str(tf))
    special = [v['id'] for v in json.loads(tf.read_text())['added_tokens'] if v.get('special')]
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
        trainer._ce_chunk_c = lambda *args: biased_chunk(*args, bias)
        net, st = pair.fit(seed, False, src, off, starts, c, rope, special)
        assert st['batch_sha256'] == ref['stats'][1]['batch_sha256']

        # Verify fold into plain stock ORIG_QWEN3 is bitwise exact on real panel tokens before scoring stock Qwen3.
        with torch.inference_mode():
            probe_ids = torch.tensor(docs[0][0][:128])
            probe_cu = torch.tensor([0, len(probe_ids)], dtype=torch.int32)
            pre_fold = net.hidden(probe_ids, rope[0][:len(probe_ids)], rope[1][:len(probe_ids)], probe_cu, len(probe_ids))
            net.fold_surface_rows()
            stock_net = ORIG_QWEN3(c)
            stock_net.load_state_dict(net.state_dict())
            stock_net.eval()
            post_fold = stock_net.hidden(probe_ids, rope[0][:len(probe_ids)], rope[1][:len(probe_ids)], probe_cu, len(probe_ids))
            assert torch.equal(pre_fold, post_fold)

        per = []
        with torch.inference_mode():
            for (ids, nb, npos, sel), old in zip(docs, ref['per_repo_bytes_and_bits']):
                assert nb == old[0]
                bits = 0.0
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
                    h = stock_net.hidden(x, rope[0][:n], rope[1][:n], cu, n)
                    raw = (h[j] @ stock_net.lm_head.weight.bfloat16().T).float()
                    bits += bpb._bits_of(raw + bias, y).sum()
                assert seen == len(sel)
                per.append([nb, old[4], bits * npos / seen])

        p = np.array(per)
        tot = p.sum(0)
        vals = tot[1:] / tot[0]
        assert abs(vals[0] - ref['bpb'][3]) < 1e-10
        boot = p[np.random.default_rng(52).integers(len(p), size=(10000, len(p)))].sum(1)
        d = (boot[:, 2] - boot[:, 1]) / boot[:, 0]
        res = dict(
            seed=seed,
            steps=len(starts),
            input_positions=len(starts) * 128,
            order=['plain_embed', 'folded_lexical_surface'],
            bpb=vals.tolist(),
            delta=float(vals[1] - vals[0]),
            interval=np.quantile(d, [0.025, 0.975]).tolist(),
            wins=int((p[:, 2] < p[:, 1]).sum()),
            surface_meta=row_meta,
            fold_to_stock_bitwise_verified=True,
            fit=st,
            per_repo_bytes_bits=per,
        )
        (out / f'{seed}.json').write_text(json.dumps(res, indent=2) + '\n')
        print(seed, vals.tolist(), res['delta'], res['interval'], res['wins'], flush=True)


if __name__ == '__main__':
    main()
