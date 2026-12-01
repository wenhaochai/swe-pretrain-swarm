"""Frozen second-stage BPE on *base IDs*, not on decoded/re-tokenized text.

Requirements: numpy and Hugging Face tokenizers (tested with 0.23.3). No compiler,
GPU, disk cache or network required. Fit ONLY on training rows. Each row/slice is
independent. Never concatenate across cuts (e.g. a separately scored suffix).
Text encode delegates to the given base tokenizer first. A boundary *inside* a
base token cannot be recovered from IDs: tokenize the two text spans separately
if necessary. Ordinary BPE is not append-stable; freeze the prompt encoding at
generation time. Do not score a prompt using a token containing target bytes.

    c = fit(base_tok, train_id_rows, 32768, special_ids)
    compressed = c.encode_ids(ids, cuts=[prompt_end_in_base_ids])
    assert c.decode_ids(compressed) == list(ids)
    c.save(path); c = PhraseCodec.load(base_tok, path)

c.table maps *added* IDs to immutable tuples of base IDs (base IDs are identity).
c.pb gives exact bytes for every ID. Inputs must use the same base tokenizer on
reload, including its pre-tokenization pattern. Run --self-test or --bench for
CPU-only synthetic checks. No fitting, compilation or I/O on import.
"""
from hashlib import sha256
import json
from operator import index
from pathlib import Path
import re
from types import MappingProxyType

import numpy as np
from tokenizers import Tokenizer, models, trainers

# One supplementary-plane scalar per ID. No normalizer, special strings,
# pre-tokenizer, decoder, or post-processor is ever applied to this alphabet.
_OFFSET = 0x10000
_MAX_PHRASE = 32
_WORD = re.compile(rb' *[A-Za-z_]+(?: +[A-Za-z_]+)* *| +')
_DIGITS = re.compile(rb'[0-9]+')


def _layout(base, special_ids):
    size = getattr(base, 'vocab_size', None)
    n = index(base.n_vocab if size is None else size)
    if not 0 < n <= 0x110000 - _OFFSET:
        raise ValueError('base vocabulary does not fit the scalar alphabet')
    special = set(map(index, special_ids))
    special.update(getattr(base, 'special_tokens', {}).values())
    special.update(getattr(base, '_special_tokens', {}).values())  # tiktoken
    for name in ('bos_id', 'eos_id', 'pad_id', 'eot_id'):
        i = getattr(base, name, None)
        if i is not None and i >= 0:
            special.add(index(i))
    if any(not 0 <= i < n for i in special):
        raise ValueError('special ID outside declared base vocabulary')
    if hasattr(base, 'pb'):
        pieces = tuple(base.pb)
    else:
        pieces = []
        for i in range(n):
            try:
                pieces.append(base.decode_single_token_bytes(i))
            except KeyError:  # reserved hole; never merge
                pieces.append(b'')
        pieces = tuple(pieces)
    if len(pieces) != n or not all(isinstance(p, bytes) for p in pieces):
        raise ValueError('need exact bytes for every base ID (empty bytes for holes)')
    # No punctuation, tabs, newlines, Unicode or mixed digit/word tokens.
    kinds = bytes(0 if i in special else 1 if _WORD.fullmatch(p) else
                  2 if _DIGITS.fullmatch(p) else 0 for i, p in enumerate(pieces))
    return pieces, frozenset(special), kinds


def _signature(base, pieces, special):
    h = sha256()
    for p in pieces:
        h.update(len(p).to_bytes(8, 'little')); h.update(p)
    h.update(json.dumps([sorted(special), getattr(base, 'pat_str',
                        getattr(base, '_pat_str', None))]).encode())
    return h.hexdigest()


def _symbols(row, n):
    a = np.asarray(row)
    if a.ndim != 1:
        raise ValueError('expected one-dimensional base ID row')
    if not a.size:
        return ''
    if a.dtype.kind not in 'iu' or int(a.min()) < 0 or int(a.max()) >= n:
        raise ValueError('expected integer IDs in base vocabulary')
    # Explicit byte order on the wire; no per-token Python chr()/join().
    return (a.astype('<u4', copy=False) + np.uint32(_OFFSET)).astype(
        '<u4', copy=False).tobytes().decode('utf-32-le')


_RUN = re.compile(rb'\x01{2,}|\x02{2,}')


def fit(base_tok, train_rows, vocab_target, special_ids):
    """Fit once on the supplied rows. Target is an upper bound, not a promise.

    Only homogeneous contiguous runs can supply pairs. Candidate pairs must
    occur at least twice. Splitting a train row at additional labeled boundaries
    is supported: pass the resulting slices as independent rows.
    """
    pieces, special, kinds = _layout(base_tok, special_ids)
    n = len(pieces)
    target = index(vocab_target)
    if not n <= target < 2**32:
        raise ValueError('vocab_target must cover base vocabulary and fit uint32')
    categories = np.frombuffer(kinds, dtype=np.uint8)
    def batches():
        for row in train_rows:
            a = np.asarray(row)
            s = _symbols(a, n)
            if s:
                # Regex on two category bytes, not a 16K Unicode character class.
                matches = [s[m.start():m.end()] for m in _RUN.finditer(categories[a])]
                if matches:
                    yield matches  # independent Rust trainer words/documents
    tok = Tokenizer(models.BPE())
    alphabet = [chr(_OFFSET+i) for i in range(n)]  # include specials and unused IDs
    tok.train_from_iterator(batches(), trainers.BpeTrainer(
        initial_alphabet=alphabet, vocab_size=target, show_progress=False,
        min_frequency=2, max_token_length=_MAX_PHRASE))
    model = json.loads(tok.to_str())['model']
    vocab = model['vocab']
    if any(vocab[c] != i for i, c in enumerate(alphabet)):
        raise RuntimeError('unexpected trainer alphabet ordering')
    rules = []
    for pair in model['merges']:
        a, b = pair.split(' ') if isinstance(pair, str) else pair
        rules.append((vocab[a], vocab[b], vocab[a+b]))
    return PhraseCodec(base_tok, pieces, special, kinds, rules)


class PhraseCodec:
    def __init__(self, base, pieces, special, kinds, rules):
        self.base_tok = base
        self.special_ids = special
        n = self.base_vocab_size = len(pieces)
        symbols = [chr(_OFFSET+i) for i in range(n)]
        vocab = {s: i for i, s in enumerate(symbols)}
        merges, table, pb = [], {}, list(pieces)
        for a, b, out in rules:
            if not (0 <= a < len(symbols) and 0 <= b < len(symbols)):
                raise ValueError('rule has unknown operand')
            x, y = symbols[a], symbols[b]
            s = x + y
            if len(s) > _MAX_PHRASE or out != vocab.get(s, len(symbols)):
                raise ValueError('bad phrase length or output ID')
            if out == len(symbols):
                ids = tuple(ord(c)-_OFFSET for c in s)
                k = kinds[ids[0]]
                if not k or any(kinds[i] != k for i in ids):
                    raise ValueError('merge across lexical boundary')
                table[out] = ids
                pb.append(b''.join(pieces[i] for i in ids))
                symbols.append(s); vocab[s] = out
            merges.append((x, y))
        # One native rank grammar for all rows at train retokenization and eval.
        # No need to find lexical runs at inference: no forbidden pair has a rank.
        self._tok = Tokenizer(models.BPE(vocab=vocab, merges=merges))
        self._rules = tuple(map(tuple, rules))
        self._signature = _signature(base, pieces, special)
        self._tiktoken = hasattr(base, 'special_tokens_set') and hasattr(base, 'n_vocab')
        self.pb = tuple(pb)
        self.vocab_size = len(pb)
        self.table = MappingProxyType(table)

    def encode_ids_batch(self, rows, *, cuts=None):
        """Cuts, if supplied, are sorted base-ID offsets per row (0 and end implicit)."""
        from itertools import repeat
        strings, ends = [], []
        pairs = zip(rows, repeat(())) if cuts is None else zip(rows, cuts, strict=True)
        for row, boundaries in pairs:
            s = _symbols(row, self.base_vocab_size)
            start = 0
            for stop in boundaries:
                stop = index(stop)
                if not start <= stop <= len(s):
                    raise ValueError('cuts must be sorted offsets in base ID row')
                if stop > start:
                    strings.append(s[start:stop])
                start = stop
            if start < len(s):
                strings.append(s[start:])
            ends.append(len(strings))
        enc = self._tok.encode_batch_fast(strings, add_special_tokens=False) if strings else []
        result, start = [], 0
        for end in ends:
            if end == start + 1:
                result.append(enc[start].ids)
            else:
                result.append([i for j in range(start, end) for i in enc[j].ids])
            start = end
        return result

    def encode_ids(self, ids, *, cuts=()):
        return self.encode_ids_batch([ids], cuts=[cuts])[0]

    def encode(self, text):
        kwargs = {'allowed_special': 'all'} if self._tiktoken else {}
        return self.encode_ids(self.base_tok.encode(text, **kwargs))

    def encode_batch(self, texts, num_threads=4):
        """Use the base tokenizer's multithreaded text encoder when available."""
        if not hasattr(self.base_tok, 'encode_batch'):
            return [self.encode(text) for text in texts]
        kwargs = {'allowed_special': 'all'} if self._tiktoken else {}
        rows = self.base_tok.encode_batch(texts, num_threads=num_threads, **kwargs)
        return self.encode_ids_batch(rows)

    def decode_ids(self, ids):
        result = []
        for i in ids:
            i = index(i)
            if not 0 <= i < self.vocab_size:
                raise ValueError('encoded ID out of range')
            if i < self.base_vocab_size:
                result.append(i)
            else:
                result.extend(self.table[i])
        return result

    def decode(self, ids):
        return self.base_tok.decode(self.decode_ids(ids))

    def decode_batch(self, rows):
        return [self.decode(row) for row in rows]

    def save(self, path):
        Path(path).write_text(json.dumps({'version': 1, 'base_sha256': self._signature,
            'special': sorted(self.special_ids), 'rules': self._rules}, separators=(',', ':')))

    @classmethod
    def load(cls, base_tok, path):
        state = json.loads(Path(path).read_text())
        if state['version'] != 1:
            raise ValueError('unsupported codec version')
        pieces, special, kinds = _layout(base_tok, state['special'])
        if _signature(base_tok, pieces, special) != state['base_sha256']:
            raise ValueError('base tokenizer fingerprint mismatch')
        return cls(base_tok, pieces, special, kinds, state['rules'])


def _synthetic_base():
    # Local-only byte BPE, not a pretrained tokenizer. Extra base tokens use
    # arbitrary distinct byte pieces for a realistic 16K-sized ID namespace.
    import tiktoken
    ranks = {bytes([i]): i for i in range(256)}
    for i in range(16384 - 259):
        q = i
        word = bytearray(b' w')
        for _ in range(4):
            word.append(97 + q % 26); q //= 26
        ranks[bytes(word)] = len(ranks)
    return tiktoken.Encoding(name='synthetic', pat_str=r'(?s).', mergeable_ranks=ranks,
        special_tokens={'<role>': 16381, '<score>': 16382, '<end>': 16383})


def _self_test():
    from tempfile import TemporaryDirectory
    base = _synthetic_base()
    text = '<role>alpha beta_fox42:{"field":"alpha beta_fox"}\n\\<score>é\x00<end>'
    row = base.encode(text, allowed_special='all')
    c = fit(base, [row]*8 + [[65], [66]]*4, base.n_vocab+100, [ord('x')])
    enc = c.encode(text)
    assert c.decode(enc) == text and c.decode_ids(enc) == row and len(enc) < len(row)
    assert c.encode_batch(['', text]) == [[], enc] and c.decode_batch([enc]) == [text]
    assert all(i not in sum((list(v) for v in c.table.values()), [])
               for i in [ord('x'), *base._special_tokens.values()])
    for i, expansion in c.table.items():
        assert c.pb[i] == b''.join(c.pb[j] for j in expansion)
        assert _WORD.fullmatch(c.pb[i]) or _DIGITS.fullmatch(c.pb[i])
    assert not fit(base, [[65], [66]]*5, base.n_vocab+5, []).table
    assert not fit(base, [], base.n_vocab+4, []).table
    assert not fit(base, [row]*5, base.n_vocab, []).table
    for j in range(len(row)+1):
        assert c.encode_ids(row, cuts=[j]) == c.encode_ids(row[:j])+c.encode_ids(row[j:])
    # Slow independent ranked-pair reference, including repeated-pair overlap.
    ranks = {(a,b): (r,out) for r,(a,b,out) in enumerate(c._rules)}
    def reference(xs):
        xs = list(xs)
        while True:
            choice = min(((r,k,v) for k,p in enumerate(zip(xs,xs[1:]))
                          if p in ranks for r,v in [ranks[p]]), default=None)
            if choice is None:
                return xs
            _, k, v = choice
            xs[k:k+2] = [v]
    rng = np.random.default_rng(91)
    rows = [rng.choice(row, size=90).tolist() for _ in range(24)] + [row, [], [42]*33]
    assert c.encode_ids_batch(rows) == list(map(reference, rows))
    for xs, ys in zip(rows, c.encode_ids_batch(rows)):
        assert c.decode_ids(ys) == xs
    for invalid in [[-1], [base.n_vocab], [1.5]]:
        try:
            c.encode_ids(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError('accepted invalid base ID')
    with TemporaryDirectory() as d:
        path = Path(d)/'codec.json'; c.save(path)
        clone = PhraseCodec.load(base, path)
        assert clone.table == c.table and clone.encode_ids_batch(rows) == c.encode_ids_batch(rows)
    print('PASS: lossless IDs/text, boundaries, specials, slices, budgets, batch, rank oracle, reload')


def _bench():
    from time import perf_counter
    base = _synthetic_base()
    rng = np.random.default_rng(213)
    # Structured repeated motifs, variable frequencies, independently sampled
    # rows. Vary nonce IDs so the benchmark is not a cache of identical rows.
    motifs = rng.integers(256, 16381, size=(8192, 8), dtype=np.int32)
    motifs[:, -1] = rng.choice([10, 34, 58, 125, 16381], size=len(motifs))
    def corpus(n):
        data = motifs[rng.integers(len(motifs), size=(n, 512))].reshape(n, -1)
        data[:, ::137] = rng.integers(256, 16381, size=data[:, ::137].shape)
        return data.tolist()
    train, held = corpus(256), corpus(128)
    t = perf_counter(); c = fit(base, train, 32768, []); f = perf_counter()-t
    total = sum(map(len, held)); encoded = []
    t = perf_counter()
    for i in range(0, len(held), 32):
        encoded.extend(c.encode_ids_batch(held[i:i+32]))
    e = perf_counter()-t
    assert all(c.decode_ids(y) == x for x,y in zip(held,encoded))
    print(f'base={base.n_vocab} actual_vocab={c.vocab_size} train={sum(map(len,train)):,} '
          f'fit={f:.3f}s held={total:,} encode={e:.3f}s ({total/e:,.0f} base IDs/s) '
          f'base_ids/encoded_id={total/sum(map(len,encoded)):.3f}')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--bench', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        _self_test()
    if args.bench:
        _bench()
