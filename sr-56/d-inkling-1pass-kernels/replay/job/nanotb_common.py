"""Shared helpers for the nanotb record ports (nanosft/recipes). Copied verbatim into every port dir by
recipes/common/sync.sh, so a submission stays self-contained when the judge copies it. Edit only the copy in
recipes/common/ and re-run sync.sh.

Data (nanotb's own standard; the files every participant gets, <data>/{train,dev,tokenizer}):
  tokens.bin  uint32, Marin (Llama 3) token ids; every session starts with BOS 128000 and ends with EOS 128001
  offsets.npy int64 [N, 2], token start/end of each session in tokens.bin

  toks = load_tokens(data, "train")                # np.memmap uint32 over the whole split
  offs = load_offsets(data, "train")               # int64 [N, 2]
  chks = chunk_offsets(offs, CONTEXT_32K)          # 32K lock: split sessions > 32768 into <= 32768 chunks
  seqs = pack_chunk_sequences(chks, len(toks))     # 32K lock: pack chunks into 32768-token sequences (no drops)
  idx  = slowrun_subset(offs, 100_000_000)          # slowrun tiny rule: whole sessions, rng(0) permutation order

Tokenizer (exact roundtrip, character offsets):
  tok = MarinTok(path)  # path = tokenizer.json or a dir holding it
  tok.encode(text) / tok.decode(ids) / tok.offsets(text)

Checkpoints: save_ckpt(out, state_dict, meta, tok_path) writes <out>/{model.pt, config.json, tokenizer.json};
load_ckpt(out) -> (state, meta). Model(logits_fn, context, out, device) is the nanotb scoring object.
"""
import json
import math
import os
import shutil

import numpy as np

VOCAB = 128256         # Marin / Llama 3 vocabulary
BOS = 128000           # <|begin_of_text|>: first token of every session
EOS = 128001           # <|end_of_text|>: last token of every session
CONTEXT_32K = 32768    # 32K context lock for every port (RULE_32K.md)


def tokenizer_path(p):
    if p and os.path.isdir(p):
        p = os.path.join(p, "tokenizer.json")
    if not p or not os.path.isfile(p):
        raise FileNotFoundError(f"no tokenizer.json at {p}")
    return p


def data_tokenizer(data):
    """<data>/tokenizer/tokenizer.json (the judge links tokenizer/ into the data view)."""
    return tokenizer_path(os.path.join(data, "tokenizer"))


def load_tokens(data, split="train"):
    return np.memmap(os.path.join(data, split, "tokens.bin"), dtype=np.uint32, mode="r")


def load_offsets(data, split="train"):
    return np.load(os.path.join(data, split, "offsets.npy"))


def chunk_offsets(offsets, max_len=CONTEXT_32K):
    """Split sessions longer than `max_len` tokens into consecutive chunks of at most `max_len` tokens
    (RULE_32K.md: no token is dropped; BOS stays only at each session's first token).
    `offsets`: int64 [N, 2] [start, end) ranges in the caller's order -> int64 [M, 2] chunk [start, end) ranges."""
    offsets = np.asarray(offsets, dtype=np.int64)
    if len(offsets) == 0:
        return np.empty((0, 2), dtype=np.int64)
    starts, ends = offsets[:, 0], offsets[:, 1]
    lens = ends - starts
    n_chunks = np.maximum(1, (lens + max_len - 1) // max_len)
    idx = np.repeat(np.arange(len(offsets), dtype=np.int64), n_chunks)
    k = np.arange(len(idx), dtype=np.int64) - np.repeat(np.cumsum(n_chunks) - n_chunks, n_chunks)
    cs = starts[idx] + k * max_len
    ce = np.minimum(cs + max_len, ends[idx])
    return np.stack([cs, ce], axis=1)


def load_chunk_offsets(data, split="train", max_len=CONTEXT_32K):
    """Load <data>/<split>/offsets.npy and split sessions > `max_len` into consecutive `<= max_len` chunks."""
    return chunk_offsets(load_offsets(data, split), max_len=max_len)


def pack_chunk_sequences(chunks, total_tokens, seq_len=CONTEXT_32K):
    """Pack session/chunk [start, end) ranges (within [0, total_tokens)) into `seq_len`-token sequences with no
    dropped interior tokens. Full `seq_len` chunks are emitted intact as single-document sequences; shorter chunks
    are packed in order, carrying any overflow across the boundary into the next open sequence. Each `(starts, ends)`
    entry has `sum(e - s) == seq_len` and `ends[-1] < total_tokens` (leaving room for a +1 target lookahead).
    Because full `seq_len` chunks emit ahead of open partial buffers, adjacent segments can be non-contiguous
    (`ends[m] != starts[m + 1]`): always slice `(inputs, targets)` per segment via `pack_chunk_io` (never `buf[:-1]` /
    `buf[1:]` across concatenated segments), and build packed document masks with `pack_chunk_doc_ids`."""
    limit = int(total_tokens) - 1
    if limit < seq_len:
        return []
    chunks = chunk_offsets(chunks, max_len=seq_len)
    seqs = []
    p_starts, p_ends, p_len = [], [], 0
    for a, b in chunks.tolist():
        if a >= limit:
            break
        if b > limit:
            b = limit
        length = b - a
        if length <= 0:
            continue
        if length == seq_len:
            seqs.append(([a], [b]))
        else:
            cur = a
            rem = length
            while rem > 0:
                take = min(rem, seq_len - p_len)
                p_starts.append(cur)
                p_ends.append(cur + take)
                p_len += take
                cur += take
                rem -= take
                if p_len == seq_len:
                    seqs.append((p_starts, p_ends))
                    p_starts, p_ends, p_len = [], [], 0
    return seqs


def pack_chunk_io(tokens, starts, ends):
    """Slice `(inputs, targets)` per `[s, e)` segment from `pack_chunk_sequences` so `+1` targets never cross a
    non-contiguous chunk seam. Supports numpy arrays/memmaps (returns int64 ndarrays) and torch Tensors."""
    if hasattr(tokens, "numel"):
        import torch
        if len(starts) == 1:
            s, e = int(starts[0]), int(ends[0])
            return tokens[s:e], tokens[s + 1 : e + 1]
        inp = torch.cat([tokens[int(s):int(e)] for s, e in zip(starts, ends)])
        tgt = torch.cat([tokens[int(s) + 1 : int(e) + 1] for s, e in zip(starts, ends)])
        return inp, tgt
    if len(starts) == 1:
        s, e = int(starts[0]), int(ends[0])
        buf = np.asarray(tokens[s : e + 1], dtype=np.int64)
        return buf[:-1], buf[1:]
    inp = np.concatenate([np.asarray(tokens[int(s):int(e)], dtype=np.int64) for s, e in zip(starts, ends)])
    tgt = np.concatenate([np.asarray(tokens[int(s) + 1 : int(e) + 1], dtype=np.int64) for s, e in zip(starts, ends)])
    return inp, tgt


def pack_chunk_doc_ids(ids):
    """Per-token document id `[T]` for a 1-D token tensor `ids`, incrementing at `BOS` (128000) and right after `EOS`
    (128001) so non-BOS continuation chunks of `>32K` sessions packed after `EOS` stay isolated."""
    import torch.nn.functional as F
    if ids.numel() <= 1:
        return ids.new_zeros(ids.shape, dtype=ids.dtype)
    doc_start = (ids == BOS) | F.pad(ids[:-1] == EOS, (1, 0), value=False)
    return doc_start.cumsum(0)


def slowrun_subset(offsets, budget=100_000_000, seed=0):
    """Session indices in np.random.default_rng(seed).permutation(N) order, taken until the next session would pass
    `budget` tokens (the slowrun tiny 100M-token rule on nanotb data)."""
    n = len(offsets)
    perm = np.random.default_rng(seed).permutation(n)
    lens = (offsets[perm, 1] - offsets[perm, 0]).astype(np.int64)
    cum = np.cumsum(lens)
    k = int(np.searchsorted(cum, budget, side="right"))   # cum[k-1] <= budget < cum[k]
    return perm[:k]


def gather_sessions(tokens, offsets, idx):
    """Concatenate the sessions idx (in that order) into one int64 array; returns (array, starts) with starts the
    position of each session's first token (its BOS) in the array."""
    lens = (offsets[idx, 1] - offsets[idx, 0]).astype(np.int64)
    out = np.empty(int(lens.sum()), np.int64)
    starts = np.zeros(len(idx), np.int64)
    p = 0
    for j, i in enumerate(idx):
        a, b = int(offsets[i, 0]), int(offsets[i, 1])
        out[p:p + b - a] = tokens[a:b]
        starts[j] = p
        p += b - a
    return out, starts


class MarinTok:
    """HF tokenizers wrapper. encode() adds no special tokens; a literal "<|begin_of_text|>" in the text maps to 128000
    (the Marin chat rendering starts with it). decode() keeps special tokens, so decode(encode(t)) == t."""

    def __init__(self, path):
        from tokenizers import Tokenizer
        self.path = tokenizer_path(path)
        self.tk = Tokenizer.from_file(self.path)

    def encode(self, text):
        return self.tk.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tk.decode([int(i) for i in ids], skip_special_tokens=False)

    def offsets(self, text):
        return self.tk.encode(text, add_special_tokens=False).offsets


def strip_prefix(state):
    """Drop torch.compile / DDP prefixes (_orig_mod., module.) from state-dict keys."""
    out = {}
    for k, v in state.items():
        for p in ("module.", "_orig_mod."):
            while k.startswith(p):
                k = k[len(p):]
        out[k.replace("._orig_mod.", ".")] = v
    return out


def save_ckpt(out, state, meta, tok_path):
    """<out>/model.pt (CPU tensors; floats as fp32), <out>/config.json (meta), <out>/tokenizer.json."""
    import torch
    os.makedirs(out, exist_ok=True)
    torch.save({k: (v.detach().float().cpu() if v.is_floating_point() else v.detach().cpu()) for k, v in state.items()},
               os.path.join(out, "model.pt"))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(meta, f, indent=1)
    shutil.copy2(tokenizer_path(tok_path), os.path.join(out, "tokenizer.json"))


def load_ckpt(out):
    import torch
    state = torch.load(os.path.join(out, "model.pt"), map_location="cpu", weights_only=True)
    with open(os.path.join(out, "config.json")) as f:
        meta = json.load(f)
    return state, meta


class Model:
    """The nanotb scoring object (nanotb.score.load_model): tokenize, detokenize, token_offsets, logits, context,
    bos_id. logits_fn(ids [B, T] long on device) -> [B, T, >= VOCAB] logits; it runs under torch.no_grad() and is cut
    to the first VOCAB columns (padding rows of the recipe's padded vocab are never scored)."""

    def __init__(self, logits_fn, context, out, device, module=None):
        self._fn = logits_fn
        self.context = int(context)
        self.bos_id = BOS
        self.device = device
        self.module = module
        self._tok = MarinTok(os.path.join(out, "tokenizer.json"))

    def eval(self):
        if self.module is not None:
            self.module.eval()
        return self

    def tokenize(self, text):
        return self._tok.encode(text)

    def detokenize(self, ids):
        return self._tok.decode(ids)

    def token_offsets(self, text):
        return self._tok.offsets(text)

    def logits(self, ids):
        import torch
        with torch.no_grad():
            y = self._fn(ids.to(self.device, dtype=torch.long))
        return y[..., :VOCAB].float()


def chunked_logits(h, head_fn, chunk=4096):
    """Scoring-only memory helper (session 2026-11-29: 32K x 128256 fp32 logits = 16.8 GB; temporaries of a whole-window
    head OOM'd score worker 0 on #25). h: [T, D] final hidden states; head_fn(h_chunk) -> [t, V] logits (lm_head + the
    recipe's softcap, any dtype). Returns fp32 [T, V] filled chunk by chunk, so the peak is one [T, V] fp32 buffer plus
    one chunk. Same numbers as head_fn(h).float() row by row."""
    import torch
    T = h.shape[0]
    first = head_fn(h[:min(chunk, T)]).float()
    out = torch.empty(T, first.shape[-1], dtype=torch.float32, device=h.device)
    out[:first.shape[0]] = first
    del first
    for i in range(chunk, T, chunk):
        out[i:i + chunk] = head_fn(h[i:i + chunk]).float()
    return out


# ---- in-training AgenticBPB (owner 2026-11-29 16:5x: the recipe's own validation must record what is needed for BPB) ----
DEV_ARGS_MASK = None  # optional in-training AgenticBPB: set $NANOTB_DEV_ARGS_MASK to a mask .npz (tools/dev_args_mask.py)
_DEV_ARGS = None


def dev_args_tables(device):
    """(mask uint8, weight int32) torch tensors on device, one entry per token of <data>/dev/tokens.bin (the Flash dev
    split, Marin tokens). mask = token is scored by AgenticBPB; weight = its UTF-8 bytes (0 if not scored)."""
    global _DEV_ARGS
    import torch
    if _DEV_ARGS is None or _DEV_ARGS[0].device != torch.device(device):
        z = np.load(os.environ["NANOTB_DEV_ARGS_MASK"])
        _DEV_ARGS = (torch.from_numpy(z["mask"].astype(np.uint8)).to(device),
                     torch.from_numpy(z["weight"].astype(np.int32)).to(device))
    return _DEV_ARGS


def agentic_sums(loss_nats, target_pos):
    """loss_nats: per-target cross-entropy in nats (any shape, float); target_pos: same shape, int64 index into
    dev/tokens.bin of each TARGET token (the token being predicted). Returns (bits, bytes) as float64 0-dim tensors
    for the scored targets. Sum them over batches and ranks (all_reduce SUM), then AgenticBPB = bits / bytes."""
    import torch
    mask, weight = dev_args_tables(loss_nats.device)
    pos = target_pos.reshape(-1).long()
    m = mask[pos].bool()
    bits = (loss_nats.reshape(-1).double()[m]).sum() / math.log(2)
    byts = weight[pos][m].double().sum()
    return bits, byts


def log_val_point(out_dir, step, bits, byts, extra=None):
    """Rank 0: append {"step", "train_seconds" (the nanotb clock's total), "agentic_bpb", "bits", "bytes"} to
    <out_dir>/val_curve.jsonl. Call after the all-reduce of bits/bytes, outside the clocked step."""
    import json as _json
    from nanotb import clock as _clock
    rec = {"step": int(step), "train_seconds": round(float(_clock.total()), 3), "bits": float(bits), "bytes": float(byts),
           "agentic_bpb": float(bits) / max(float(byts), 1.0)}
    if extra:
        rec.update(extra)
    with open(os.path.join(out_dir, "val_curve.jsonl"), "a") as f:
        f.write(_json.dumps(rec) + "\n")
    return rec["agentic_bpb"]


def log_train_point(out_dir, step, loss, train_seconds=None):
    """Rank 0: append {"step", "train_seconds", "train_loss" (nats/token)} to <out_dir>/train_curve.jsonl. train_seconds:
    pass the clock total recorded right after that step (default: the clock total now).
    loss: float or 0-dim tensor (one .item() here)."""
    import json as _json
    from nanotb import clock as _clock
    v = float(loss.item() if hasattr(loss, "item") else loss)
    with open(os.path.join(out_dir, "train_curve.jsonl"), "a") as f:
        ts = float(_clock.total()) if train_seconds is None else float(train_seconds)
        f.write(_json.dumps({"step": int(step), "train_seconds": round(ts, 3), "train_loss": v}) + "\n")


def resume_clock(out_dir, saved_step, saved_total):
    """Resume nanotb.clock at (saved_step, saved_total), appending to <out_dir>/clock.jsonl without restarting at 0.
    nanotb.clock.init() opens clock.jsonl with 'w' and zeroes step/total, so on resume this helper trims any
    uncheckpointed tail past saved_step, preserves the init header, and reopens clock.jsonl in append mode."""
    import json as _json
    import time as _time
    from nanotb import clock as _clock
    s = _clock._State(None)
    s.out = out_dir
    s.step = int(saved_step)
    s.total = float(saved_total)
    s.t_init = _time.perf_counter() - s.total
    s.done = s.total >= s.budget
    if s.rank == 0 and out_dir:
        os.makedirs(out_dir, exist_ok=True)
        cpath = os.path.join(out_dir, "clock.jsonl")
        kept = []
        has_init = False
        if os.path.isfile(cpath):
            with open(cpath) as f:
                for line in f:
                    ls = line.strip()
                    if not ls:
                        continue
                    r = _json.loads(ls)
                    ev = r.get("event")
                    if ev == "init":
                        r["budget"] = s.budget
                        has_init = True
                        kept.append(_json.dumps(r) + "\n")
                    elif ev == "end":
                        continue
                    elif int(r.get("step", 0)) <= s.step:
                        kept.append(ls + "\n")
        if not has_init:
            d = _clock._dist()
            kept.insert(0, _json.dumps({
                "event": "init", "budget": s.budget, "clock_sha256": _clock.source_sha256(),
                "clock_path": os.path.abspath(_clock.__file__),
                "world_size": d.get_world_size() if d else 1, "unix_time": _time.time(),
            }) + "\n")
        tmp = cpath + ".tmp"
        with open(tmp, "w") as f:
            f.writelines(kept)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, cpath)
        s.f = open(cpath, "a", buffering=1)
    _clock._S = s
    d = _clock._dist()
    if d is not None and d.get_world_size() > 1:
        d.barrier()
    return s
