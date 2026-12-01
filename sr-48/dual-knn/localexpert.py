"""Window-local next-token retrieval. No model imports, training, or window state."""
import json

import numpy as np
import torch
import torch.nn.functional as F


try:
    import triton
    import triton.language as tl
except ImportError:  # The CPU reference path only needs PyTorch.
    triton = None


if triton is not None:
    @triton.jit
    def _normalize(H, X, S0: tl.constexpr, S1: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
        row = tl.program_id(0)
        d = tl.arange(0, BD)
        v = tl.load(H + row*S0 + d*S1, d < D, 0).to(tl.float32)
        norm = tl.maximum(tl.sqrt(tl.sum(v*v, 0)), 1e-12)
        tl.store(X + row*D + d, v / norm, d < D)

    @triton.jit
    def _rank(X, C, IDS, START, QS, RANK, T, D: tl.constexpr, WIDTH,
              EOS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        # Fixed tensor-core dot tile (and fixed K reduction order) independent
        # of the number/identity of other queries and the amount of future data.
        row = tl.program_id(0)*BM + tl.arange(0, BM)
        p = tl.program_id(1)*BN + tl.arange(0, BN)
        q = tl.load(QS + row)
        start = tl.load(START + q)
        acc = tl.full((BM, BN), 0, tl.float32)
        for block in range(triton.cdiv(D, BK)):
            d = block*BK + tl.arange(0, BK)
            a = tl.load(X + q[:, None]*D + d[None, :], d[None, :] < D, 0)
            b = tl.load(X + p[:, None]*D + d[None, :], (p[:, None] < T) & (d[None, :] < D), 0)
            acc = tl.dot(a, tl.trans(b), acc)
        value = tl.load(IDS + p+1, p+1 < T, EOS)
        valid = (p[None, :] < q[:, None]) & (p[None, :] >= start[:, None]) & (value[None, :] != EOS)
        same = valid
        for lag in tl.static_range(8):
            query_tok = tl.load(C + q-lag, q >= lag, -1)
            key_tok = tl.load(C + p-lag, (p >= lag) & (p-lag < T), -1)
            same = same & (p[None, :]-lag >= start[:, None]) & (query_tok[:, None] == key_tok[None, :])
            acc += tl.where(same, 0.025, 0.)
        acc = tl.where(valid, acc, -float('inf'))
        # Lexicographic int64 rank: signed sortable FP32 bits, then reverse
        # position. Unlike an epsilon tie-break this preserves every score bit.
        bits = tl.where(acc == 0., 0., acc).to(tl.int32, bitcast=True)
        ordered = bits ^ tl.where(bits < 0, 0x7fffffff, 0)
        key = (ordered.to(tl.int64) << 32) | (0xffffffff - p.to(tl.int64))[None, :]
        tl.store(RANK + row[:, None]*WIDTH + p[None, :], key)


class LocalExpert:
    """Copy prior continuations, also proposing single-token JSON-string spellings.

    qpos indexes *predictor* states: h[q] has consumed ids[q] and predicts
    ids[q+1] (which need not be present). Inputs must be in temporal order,
    with finite causal h, vocabulary IDs, and strictly ascending 0 <= q < T.
    EOS resets history. Returns (token IDs, raw scores), both [Q,k]. Repeated
    IDs are separate votes. Padding is (eos_id, -inf); skip empty rows before
    softmax. Score = cosine + 0.025 per canonical suffix token (up to 8),
    minus 0.02 for an alternate escaped spelling. No temperature is applied.
    Only vocabulary tables are reused across windows.
    """

    def __init__(self, tok, canon_lut_np, eos_id, *, k=32):
        canon = np.asarray(canon_lut_np, dtype=np.int64)
        if canon.ndim != 1 or not len(canon) or canon.min() < 0 or canon.max() >= len(canon):
            raise ValueError('expected a vocabulary-sized canonical token ID table')
        if k < 1:
            raise ValueError('k must be positive')
        self.k = k
        self.eos_id = int(eos_id)
        # latin-1 preserves individual bytes (including partial UTF-8 pieces)
        # while json.dumps escapes just JSON syntax and control characters.
        ranks = tok.mergeable_ranks
        escaped = np.full_like(canon, -1)
        for piece, tid in ranks.items():
            if 0 <= tid < len(canon) and canon[tid] == tid:
                spelling = json.dumps(piece.decode('latin1'), ensure_ascii=False)[1:-1].encode('latin1')
                dst = ranks.get(spelling, -1)
                if spelling != piece and 0 <= dst < len(canon):
                    escaped[tid] = dst
        # Gutters collapse to newline, hence also propose the escaped newline.
        # Don't duplicate an already-escaped continuation's original vote.
        escaped = escaped[canon]
        escaped[escaped == np.arange(len(canon))] = -1
        self._tables = torch.from_numpy(np.stack([canon, escaped]))
        self._by_device = {}

    @torch.no_grad()
    def neighbors(self, h, ids, qpos):
        if h.ndim != 2 or ids.shape != h.shape[:1] or qpos.ndim != 1:
            raise ValueError('expected h[T,D], ids[T], qpos[Q]')
        if h.device != ids.device or ids.device != qpos.device:
            raise ValueError('all inputs must be on the same device')
        Q, T, k = qpos.numel(), ids.numel(), self.k
        if not Q:
            return ids.new_empty((0, k), dtype=torch.long), h.new_empty((0, k), dtype=torch.float32)
        if not T:
            raise ValueError('nonempty queries require a nonempty window')
        if h.device not in self._by_device:
            self._by_device[h.device] = self._tables.to(h.device)
        canon, escape = self._by_device[h.device]
        ids = ids.long().contiguous()
        pos = torch.arange(T, device=h.device)
        start = torch.where(ids == self.eos_id, pos + 1, 0).cummax(0).values
        if h.is_cuda:
            return self._cuda(h, ids, qpos.long(), canon[ids], escape, start)
        out = ids.new_full((Q, k), self.eos_id, dtype=torch.long)
        raw = h.new_full((Q, k), -torch.inf, dtype=torch.float32)
        # Make the exact, canonical suffixes once. Negative sentinels must not
        # agree with each other at document boundaries (checked below).
        suffix = F.pad(canon[ids], (7, 0), value=-1).unfold(0, 8, 1).flip([1])
        next_ids = F.pad(ids[1:], (0, 1), value=self.eos_id)
        # Fixed GEMM shapes even for partial blocks: changing query count or
        # appending unrelated tokens must not change accumulation or tie order.
        B, N = 64, 1024
        tail = (-T) % N
        keys = F.pad(h.float().contiguous(), (0, 0, 0, tail)).view(-1, N, h.size(1))
        # Reference path: normalize and compute dots in FP32.
        keys = F.normalize(keys, dim=-1)
        values = F.pad(next_ids, (0, tail), value=self.eos_id)
        suffix = F.pad(suffix, (0, 0, 0, tail), value=-1)
        cols = torch.arange(N, device=h.device)
        # One small host transfer per window lets us skip wholly future tiles.
        stops = qpos[torch.arange(B-1, Q+B-1, B, device=h.device).clamp_max(Q-1)].tolist()
        with torch.autocast(device_type=h.device.type, enabled=False):
            for block, stop in enumerate(stops):
                row = block * B
                qs = qpos[row:row+B].long()
                n = qs.numel()
                qs = F.pad(qs, (0, B-n))
                qh = keys.view(-1, h.size(1))[qs]
                qsuffix = suffix[qs]
                doc_start = start[qs, None]
                best, indices = raw.new_empty((B, 0)), out.new_empty((B, 0))
                for lo in range(0, stop, N):
                    sl = slice(lo, lo+N)
                    p = lo + cols
                    score = qh @ keys[lo//N].T
                    eligible = ((p < qs[:, None]) & (p >= doc_start) &
                                (values[sl] != self.eos_id))
                    # Since p < q in the same document, p hits its left
                    # boundary first. Never count a suffix through that boundary.
                    match = eligible
                    for d in range(8):
                        match = match & (p-d >= doc_start) & (qsuffix[:, d, None] == suffix[sl, d])
                        score.add_(match, alpha=0.025)
                    score.masked_fill_(~eligible, -torch.inf)
                    # Stable descending sort: for ties keep the earliest source
                    # position. No epsilon that could perturb near-ties.
                    merged = torch.cat([best, score], dim=1)
                    loc = merged.argsort(dim=1, descending=True, stable=True)[:, :k]
                    best = merged.gather(1, loc)
                    indices = torch.cat([indices, p.expand(B, -1)], dim=1).gather(1, loc)
                if not indices.size(1):
                    continue
                tokens, scores = self._with_escapes(values[indices[:n]], best[:n], escape)
                dest = (slice(row, row+n), slice(0, scores.size(1)))
                raw[dest], out[dest] = scores, tokens
        return out, raw

    def _with_escapes(self, tokens, scores, escape):
        # The penalty means no source below the top k can contribute a winner.
        alt = escape[tokens]
        scores = torch.cat([scores, (scores - 0.02).masked_fill(alt < 0, -torch.inf)], 1)
        loc = scores.argsort(dim=1, descending=True, stable=True)[:, :self.k]
        scores = scores.gather(1, loc)
        tokens = torch.cat([tokens, alt], 1).gather(1, loc)
        return tokens.masked_fill_(~scores.isfinite(), self.eos_id), scores

    def _cuda(self, h, ids, qpos, canonical, escape, start):
        if triton is None:
            raise ImportError('CUDA LocalExpert requires triton')
        T, D = h.shape
        Q, k = qpos.numel(), self.k
        B, N = 64, 64
        # One transfer per window, not one scalar synchronization per tile.
        last = torch.arange(B-1, Q+B-1, B, device=h.device).clamp_max(Q-1)
        stops = qpos[last].tolist()
        qs = F.pad(qpos.contiguous(), (0, (-Q) % B))
        with torch.cuda.device(h.device):
            x = torch.empty((T,D), device=h.device, dtype=torch.float16)
            _normalize[(T,)](h, x, *h.stride(), D, triton.next_power_of_2(D))
            # Rank only prefixes, with at most B * round_up(T,N) scratch keys.
            winners = ids.new_empty((Q,k))
            for row, stop in zip(range(0,Q,B), stops):
                n = min(B, Q-row)
                width = max(N, triton.cdiv(stop, N)*N)
                rank = torch.empty((B,width), device=h.device, dtype=torch.int64)
                _rank[(B//16,width//N)](x, canonical, ids, start, qs[row:], rank,
                                         T, D, width, self.eos_id, 16, N, 32)
                take = min(k,width)
                winners[row:row+n, :take] = rank[:n].topk(take, dim=1).values
                if take < k:
                    # High word = sortable bits of -inf; low word selects p=0.
                    winners[row:row+n, take:] = (-0x7f800001 << 32) | 0xffffffff
            bits = (winners >> 32).int()
            scores = (bits ^ ((bits >> 31) & 0x7fffffff)).view(torch.float32)
            pos = 0xffffffff - (winners & 0xffffffff)
            tokens = ids[(pos+1).clamp_max(T-1)]
            return self._with_escapes(tokens, scores, escape)
