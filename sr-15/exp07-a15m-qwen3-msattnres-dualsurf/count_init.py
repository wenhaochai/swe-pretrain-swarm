"""Train-time only Directed +1 Token PPMI SVD Lexical Initialization (`sr-51/qwen60-directed@d9946b0e`, Levy & Goldberg 2014).

Low-rank SVD factors of sampled directed +1 token positive-PMI matrix installed row-norm-preserving
strictly inside the token-private slice `[:rank]` (`rank <= D // 2`) of `embed.weight` and `lm_head.weight`.
"""
import numpy as np
import torch
import torch.nn.functional as F


def sample_pairs(toks, offsets, excluded, vocab: int, seed: int, limit: int = 2**22, window: int = 4096):
    rng = np.random.default_rng(seed)
    ids = np.array(
        [i for i, (a, b) in enumerate(offsets) if i not in excluded and (b - a) > 1],
        dtype=np.int64,
    )
    if not len(ids) or limit <= 0:
        return np.empty(0, dtype=np.int64)
    lens = offsets[ids, 1] - offsets[ids, 0] - 1
    full = int(lens.sum()) <= limit
    if not full:
        ends = np.cumsum(lens)
    out = np.empty(min(limit, int(lens.sum())), dtype=np.int64)
    used = 0
    it = 0
    while used < len(out):
        if full:
            j = it
            it += 1
        else:
            j = int(np.searchsorted(ends, rng.integers(int(ends[-1])), side="right"))
        a = int(offsets[ids[j], 0])
        m = int(lens[j])
        n = m if full else min(window, len(out) - used)
        if full:
            at = np.arange(m, dtype=np.int64)
        else:
            at = (int(rng.integers(m)) + np.arange(n, dtype=np.int64)) % m
        x = toks[a + at].astype(np.int64)
        y = toks[a + at + 1].astype(np.int64)
        if x.min() < 0 or y.min() < 0 or x.max() >= vocab or y.max() >= vocab:
            raise ValueError("token ID outside fitted vocabulary")
        out[used : used + n] = x * vocab + y
        used += n
    return out


def factors(encoded: np.ndarray, vocab: int, rank: int, seed: int, device="cpu"):
    if len(encoded) == 0 or rank <= 0:
        return None
    uniq, g = np.unique(encoded, return_counts=True)
    x, y = np.divmod(uniq, vocab)
    left = np.bincount(x, weights=g, minlength=vocab)
    right = np.bincount(y, weights=g, minlength=vocab)
    weight = (g / (4.0 + g)) * np.maximum(
        0.0, np.log((g * float(len(encoded))) / np.maximum(left[x] * right[y], 1e-12))
    )
    keep = weight > 0
    if not np.any(keep):
        return None
    x, y, weight = x[keep], y[keep], weight[keep]
    rank = min(int(rank), int(vocab))
    l = min(int(vocab), rank + 16)

    def csr(a, b, w):
        ptr = np.r_[0, np.bincount(a, minlength=vocab).cumsum()]
        return torch.sparse_csr_tensor(
            torch.as_tensor(ptr, device=device),
            torch.as_tensor(b, device=device),
            torch.as_tensor(w, dtype=torch.float32, device=device),
            size=(vocab, vocab),
            device=device,
        )

    A = csr(x, y, weight)
    ix = np.lexsort((x, y))
    AT = csr(y[ix], x[ix], weight[ix])
    del ix
    gen = torch.Generator(device=device).manual_seed(int(seed))
    omega = torch.randn(vocab, l, generator=gen, device=device)
    q = torch.linalg.qr(A @ omega).Q
    for _ in range(2):
        q = torch.linalg.qr(A @ torch.linalg.qr(AT @ q).Q).Q
    v, s, ut = torch.linalg.svd(AT @ q, full_matrices=False)
    root = s[:rank].sqrt()
    di = (q @ ut[:rank, :].T) * root
    do = v[:, :rank] * root
    active_l = torch.as_tensor(np.bincount(x, minlength=vocab) > 0, device=device)
    active_r = torch.as_tensor(np.bincount(y, minlength=vocab) > 0, device=device)
    return di, do, active_l, active_r


@torch.no_grad()
def install(input_weight: torch.Tensor, output_weight: torch.Tensor, fitted, special_ids=(), max_slice: int = 0):
    if fitted is None:
        return 0, 0
    di, do, al, ar = fitted
    counts = []
    for w, d, active in ((input_weight, di, al), (output_weight, do, ar)):
        cap = w.shape[1] if max_slice <= 0 else min(int(max_slice), w.shape[1])
        r_eff = min(d.shape[1], cap)
        d_dev = d[:, :r_eff].to(device=w.device, dtype=torch.float32)
        act_dev = active.to(device=w.device).clone()
        valid_spec = [int(s) for s in special_ids if 0 <= int(s) < w.shape[0]]
        if valid_spec:
            act_dev[valid_spec] = False
        act_dev &= d_dev.norm(dim=1) > 1e-8
        wpart = w[:, :r_eff]
        if bool(act_dev.any()):
            row_norms = wpart[act_dev].float().norm(dim=1, keepdim=True)
            wpart[act_dev] = (F.normalize(d_dev[act_dev], dim=1) * row_norms).to(w.dtype)
        counts.append(int(act_dev.sum().item()))
    return counts[0], counts[1]
