"""Timed, fit-document-only U7 prior. No prior is learned or updated at scoring."""
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

from nanotb.appl import decode_offsets
from nanotb.score import assistant_spans, model_output_mask, tool_args_spans, tool_call_spans


def fit_documents(n, excluded, seed, limit=1024):
    eligible = np.asarray([i for i in range(n) if i not in excluded], dtype=np.int64)
    rng = np.random.default_rng(seed + 8301)
    return np.sort(rng.choice(eligible, size=min(limit, len(eligible)), replace=False))


def piece_offsets(tok, ids, text, char_lens, byte_lens):
    """Exact judge incremental emissions; vectorize valid UTF-8 split pieces."""
    lengths = char_lens[ids]
    if np.all(lengths > 0):
        ends = np.cumsum(lengths, dtype=np.int64)
        return np.column_stack((ends - lengths, ends))
    if byte_lens is not None and '\ufffd' not in text:
        sizes = byte_lens[ids]
        # Valid rendered UTF-8 with no replacement character implies no decoder
        # errors for CopyTikTok's bytes.decode(errors='replace'). Only flush when
        # the final code point is complete, even if earlier chars were complete.
        raw = text.encode('utf-8')
        ends = np.cumsum(sizes, dtype=np.int64)
        if len(ends) and ends[-1] == len(raw) and np.all(sizes > 0):
            u8 = np.frombuffer(raw, dtype=np.uint8)
            char_start = (u8 & 192) != 128
            done = np.r_[char_start[ends[:-1]], True]
            groups = ends[done]
            chars = np.searchsorted(np.flatnonzero(char_start), groups)
            left = np.r_[0, chars[:-1]]
            repeat = np.diff(np.r_[-1, np.flatnonzero(done)])
            return np.repeat(np.column_stack((left, chars)), repeat, axis=0)
    return decode_offsets(SimpleNamespace(detokenize=tok.decode), ids, text)


def count_args(tokens, offsets, docs, tok):
    counts = np.zeros(tok.vocab_size, dtype=np.int64)
    byte_lens = np.fromiter(map(len, tok.pb), dtype=np.int64) if hasattr(tok, 'pb') else None
    # Independent nonempty UTF-8 pieces emit immediately in the judge's incremental
    # decoder, unless they end in U+FFFD. Use a prefix sum only in that exact case.
    char_lens = np.asarray([len(s) if s and not s.endswith('�') else -1 for s in tok.ps])
    for d in docs:
        lo, hi = map(int, offsets[d]); ids = tokens[lo:hi]
        if len(ids) and ids[-1] == tok.eos_id:
            ids = ids[:-1]
        ids = ids.tolist()
        text = tok.decode(ids)
        spans = tool_args_spans(text, tool_call_spans(text, assistant_spans(text)))
        if not spans:
            continue
        offsets_ = piece_offsets(tok, ids, text, char_lens, byte_lens)
        if offsets_ is None:
            raise ValueError('could not reconstruct fit document for argument prior')
        mask = model_output_mask(text, offsets_, spans)
        np.add.at(counts, np.asarray(ids, dtype=np.int64)[mask], 1)
    return counts


def assemble_prior(counts):
    if counts.sum() <= 0:
        raise ValueError('no scored argument targets in fit-document sample')
    smooth = counts.astype(np.float64) + 8.0
    return torch.from_numpy(np.log(smooth / smooth.sum()).astype(np.float32))


def distributed_prior(tokens, offsets, excluded, tok, seed, device, rank, world):
    docs = fit_documents(len(offsets), excluded, seed)
    err = None
    try:
        counts = count_args(tokens, offsets, docs[rank::world], tok)
    except Exception as exc:
        err = f'rank {rank}: {exc!r}'
    if world > 1:
        errors = [None] * world
        dist.all_gather_object(errors, err)
        err = next((e for e in errors if e is not None), None)
    if err:
        raise RuntimeError(err)
    buf = torch.from_numpy(counts).to(device)
    if world > 1:
        dist.all_reduce(buf, op=dist.ReduceOp.SUM)
    counts = buf.cpu().numpy()
    prior = assemble_prior(counts)
    if rank == 0:
        print(f'args-only prior: {len(docs)} eligible sampled documents, {counts.sum()} targets', flush=True)
    return prior
