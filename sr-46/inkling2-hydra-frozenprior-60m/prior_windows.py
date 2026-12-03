"""Post-checkpoint calibration only. No scorer calls back into this module."""
import time

import numpy as np
import torch

from frozen_prior import GRID, fit_log_ratio, grid_nll, select_scale
import model as M

# Bound entire-session judge offset reconstruction (never parse truncated text),
# separate from the bounded logits workspace. Fixed caps do not depend on losses.
MAX_DOC_IDS = 65536
MAX_DOC_BYTES = 1 << 20
MAX_DOCS = 4
MAX_WINDOWS = 2
FIT_TOKENS = 4 << 20


def exact_windows(scorer, ids, max_windows):
    """Yield judge windows and relative *target* indices, never predictor indices.

    Input is one complete CopyTikTok-retokenized exported train document.
    Keep its rendered BOS. Drop the trailing export EOS when present; the
    trainer also accepts complete documents with no trailing EOS.
    The job5 wrapper has bos_id=None, so the judge never prepends context.
    """
    from nanotb.appl import decode_offsets
    from nanotb.bpb import plan, window_len
    from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask

    if scorer.bos_id is not None:
        raise ValueError('unexpected judge BOS policy')
    if len(ids) < 2 or len(ids) > MAX_DOC_IDS:
        return
    ids = np.asarray(ids)
    if ids[-1] == scorer.eos_id:
        ids = ids[:-1]
    if np.sum(scorer.tok.pb_lens[ids], dtype=np.int64) > MAX_DOC_BYTES:
        return
    text = scorer.detokenize(ids)
    # Verify rendered-token alignment including job5 contextual system macros.
    if not np.array_equal(ids, scorer.tokenize(text)):
        raise ValueError('holdout token roundtrip failed')
    spans = assistant_spans(text)
    calls = tool_call_spans(text, spans)
    arguments = tool_args_spans(text, calls)
    if not arguments:
        return
    offsets = decode_offsets(scorer, ids, text)
    if offsets is None or len(offsets) != len(ids):
        return  # this document contributes no judge targets
    mask = (model_output_mask(text, offsets, spans) & model_output_mask(text, offsets, calls)
            & model_output_mask(text, offsets, arguments))
    left = max_windows
    for lo, hi, start, _ in plan(len(ids), window_len(scorer), None, int(ids[0])):
        if left <= 0:
            break
        start = max(start, lo + 1)
        positions = np.flatnonzero(mask[start:hi]) + (start - lo)
        if len(positions):
            left -= 1
            yield ids[lo:hi], positions


@torch.no_grad()
def score_windows(scorer, windows, bias, chunk_rows=128):
    """One unbiased hidden forward per selected window; one projection per row."""
    if chunk_rows <= 0:
        raise ValueError('nonpositive chunk_rows')
    sums = torch.zeros(len(GRID), dtype=torch.float64, device=scorer.device)
    count = 0
    for ids, positions in windows:
        x = torch.tensor(ids, dtype=torch.long, device=scorer.device)
        cu, mx = M.doc_boundaries(x[None], eos_id=scorer.eos_id)
        h = scorer.model.hidden(x, cu, mx)
        for start in range(0, len(positions), chunk_rows):
            target = torch.tensor(positions[start:start + chunk_rows], device=x.device, dtype=torch.long)
            rows = torch.empty((len(target), len(bias)), device=x.device, dtype=torch.float32)
            scorer._project_rows(h.index_select(0, target - 1), rows)
            sums += grid_nll(rows, x.index_select(0, target), bias, chunk_rows=chunk_rows)
        count += len(positions)
        del h
    return sums, count


def calibrate_selected(model, tok, toks, cats, offs, p_inc, holdout, doc_ids, device, deadline):
    """Rank zero only AFTER DDP teardown. No partial result on failure/timeout."""
    def check_time():
        if time.perf_counter() >= deadline:
            raise TimeoutError('post-training time limit')

    check_time()
    docs = tuple(doc_ids[:MAX_DOCS])
    if len(set(docs)) != len(docs) or any(d not in holdout or not 0 <= d < len(offs) for d in docs):
        raise ValueError('calibration requires distinct internal holdout docs')
    if not docs:
        return 0., None, 0
    b = fit_log_ratio(toks, cats, offs, p_inc, holdout, tok.vocab_size, max_tokens=FIT_TOKENS)
    if b is None or not np.isfinite(b).all():
        return 0., None, 0
    bias = torch.from_numpy(b).to(device)
    scorer = M._M(model, tok, device, model.c['seq_len']).eval()

    def windows():
        for d in docs:
            check_time()
            lo, hi = map(int, offs[d])
            for w in exact_windows(scorer, toks[lo:hi], MAX_WINDOWS):
                check_time()
                yield w

    # Match the uncompiled exported scorer rather than compiling variable shapes
    # in the job5 training process. All state here is local to the rank-0 tail.
    with torch.compiler.set_stance('force_eager'):
        sums, count = score_windows(scorer, windows(), bias)
    scale = select_scale(sums, count)
    check_time()
    return scale, torch.from_numpy(b * np.float32(scale)) if scale else None, count
