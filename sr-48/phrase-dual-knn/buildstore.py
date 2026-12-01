"""Post-fit TRAIN-only datastore extraction for the 0e708f9825de recipe.

Call build_shard on every rank after opt.sync_fp32_to_model(), with the live
retokenized train arrays and the complete set of reserved document indices.
No collectives here: barrier at the caller before rank 0 opens the files.
store.{rank}.bf16 is row-major [N, hidden] (raw little-endian bf16 bits);
store.{rank}.i32 is [N] little-endian next-token IDs, including for N == 0.
"""
from pathlib import Path
import time

import numpy as np
import torch


def _sessions(offs, cats, holdout, rank, world, rng, width, deadline):
    # A common shuffled permutation deals disjoint documents to ranks. Enumerate
    # occupied target cells just once; keep only two offsets per occupied cell.
    docs = rng.permutation(len(offs))[rank::world]
    sessions = []
    for d in docs:
        if time.monotonic() >= deadline:
            break
        if d in holdout:
            continue
        lo, hi = map(int, offs[d])
        if hi - lo < 2:
            continue
        cat = cats[lo:hi]
        # ToolArgsTokenTagger's fallback for absent headers/disabled parsing is
        # *all 6*. Those positions are NOT observed tool arguments.
        if cat[0] == 6 and np.all(cat == 6):
            continue
        pos = np.flatnonzero((cat[1:] == 6) | (cat[1:] == 7)) + 1
        if not len(pos):
            continue
        # Partition targets (not contexts) into half-window cells. Shuffling the
        # cells avoids a bias to session starts; overlapping context is free to
        # be reused, but no target occurrence can be emitted twice.
        cell = (pos + rng.integers(width)) // width
        cuts = np.flatnonzero(cell[1:] != cell[:-1]) + 1
        spans = np.column_stack((pos[np.r_[0, cuts]], pos[np.r_[cuts - 1, -1]])) + lo
        rng.shuffle(spans)
        sessions.append((lo, hi, spans))
    return sessions


def _windows(sessions, toks, cats, rng, T, per_window, eos):
    # One randomly selected cell from each session before revisiting any.
    depth = 0
    while sessions:
        more = []
        for lo, hi, spans in sessions:
            first, last = map(int, spans[depth])
            # Place the argument cell toward the right, leaving >=T/2 causal
            # prefix when available. For short sessions only pad on the right.
            start = max(lo, last - T + 1)
            tags = cats[first:last + 1]
            p = np.flatnonzero((tags == 6) | (tags == 7)) + first
            p = p[(toks[p] != eos) & (toks[p - 1] != eos)]
            if len(p) > per_window:
                # One target per equal-sized stratum, not the first few tokens
                # of every call or a dense dump of a single long string.
                edges = np.arange(per_window + 1) * len(p) // per_window
                p = p[rng.integers(edges[:-1], edges[1:])]
            if len(p):
                yield start, min(start + T, hi), p
            if depth + 1 < len(spans):
                more.append((lo, hi, spans))
        sessions = more
        depth += 1


@torch.no_grad()
def build_shard(model, toks, offs, cats_mmap, holdout_set, out_dir, rank, world,
                *, seed=0, seconds=60.0, window=512, batch_size=32,
                max_rows=262144, per_window=16):
    """Write this rank's shard and return N. Time limit is soft (one batch).

    offs[d] = (start, exclusive_end) indexes both train-only flat arrays.
    holdout_set uses this retokenized index space, not original source offsets.
    Caller must pass a final eval-mode replica, not a sharded optimizer view.
    """
    import model as M

    if not 0 <= rank < world or window < 2 or min(per_window, batch_size) < 1:
        raise ValueError('invalid rank, window, batch_size or per_window')
    if seconds < 0 or max_rows < 0 or len(toks) != len(cats_mmap):
        raise ValueError('invalid budget or unaligned train token/tag arrays')
    if model.training:
        raise ValueError('extract after final weight sync in model.eval() mode')
    t0 = time.monotonic()
    deadline = t0 + seconds
    T, eos = window, int(model.c['eos_id'])
    rng = np.random.default_rng((seed, 9211))
    sessions = _sessions(offs, cats_mmap, set(holdout_set), rank, world, rng,
                         max(1, T // 2), deadline)
    n_docs = len(sessions)
    windows = _windows(sessions, toks, cats_mmap, rng, T, per_window, eos)
    device = model.embed.weight.device
    rdim = int(model.c.get('rope_dim', model.c['head_dim'] // 2))
    rope_cos, rope_sin = M.rope_tables(T, rdim, model.c['rope_theta'], device)
    # sync_fp32_to_model also invalidates these packed copies in today's recipe.
    model.mark_weights_dirty()
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    kpath, vpath = root / f'store.{rank}.bf16', root / f'store.{rank}.i32'
    n_rows = n_windows = 0
    with kpath.open('wb') as keys, vpath.open('wb') as values:
        while n_rows < max_rows and time.monotonic() < deadline:
            # Fixed shape even at the tail to reuse the same trunk kernels.
            # Pad with BOS, not EOS, to avoid thousands of 1-token FA segments.
            ids = np.full((batch_size, T), model.c['bos_id'], dtype=np.int64)
            select, labels = [], []
            remaining = max_rows - n_rows
            for b in range(batch_size):
                row = next(windows, None)
                if row is None:
                    break
                start, stop, p = row
                p = p[:remaining]
                ids[b, :stop-start] = toks[start:stop]
                select.append(b * T + p - start - 1)
                labels.append(toks[p])
                remaining -= len(p)
                if remaining == 0:
                    break
            if not labels:
                break
            n_windows += len(labels)
            idx = torch.from_numpy(np.concatenate(select)).to(device)
            cu, mx, pos, keep = M.doc_boundaries_and_pos_np(ids, eos)
            cu = torch.from_numpy(cu).to(device)
            pos = torch.from_numpy(pos).to(device)
            keep = torch.from_numpy(keep).to(device)
            ids_flat = torch.from_numpy(ids.reshape(-1)).to(device)
            h = model.hidden(ids_flat, rope_cos[pos], rope_sin[pos], keep, cu, mx,
                             log_pos=torch.log1p(pos.float() * (1 / 16)))
            # Same final normalized h as static eval, BEFORE lm_head. A row
            # only sees p-1 and earlier. No tag information is fed to hidden.
            buf = h.index_select(0, idx).to(torch.bfloat16).contiguous().view(torch.int16).cpu()
            buf.numpy().astype('<i2', copy=False).tofile(keys)
            vals = np.concatenate(labels).astype('<i4', copy=False)
            vals.tofile(values)
            n_rows += len(vals)
            del h, buf
    print(f'[buildstore rank={rank}] rows={n_rows} windows={n_windows} '
          f'eligible_sessions={n_docs} seconds={time.monotonic() - t0:.2f}', flush=True)
    return n_rows
