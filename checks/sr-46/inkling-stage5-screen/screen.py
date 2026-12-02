"""Stage-5 NextTransformer (`Hydra` & `MSAR` & `Canon`) Single-Factor Ablation on 1-Pass Inkling 2 Mini (`/data/train` ONLY).

Per the `15:40 UTC` (`loop_num_passes = 1`) and `16:10 UTC` (`/opt/start/refs/NextTransformer/`) owner directives,
evaluates cleanly de-confounded single factors on 1-pass `Inkling 2 Mini` across TWO disjoint strictly repo-held-out
`/data/train` panels (`S2-panel` docs `220..460` + `S3-panel` docs `480..720`, `14` unseen repos x `2` seeds each =
`56` unseen repo-seed pairs per arm, `0` `/data/dev` accesses enforced via `sys.addaudithook`):

  - `H0_unloop_b3_ctrl`   : Stock 1-pass `Inkling 2 Mini` (`loop_num_passes=1, attn_res_block=3`, `5:1` SWA:Full)
  - `H1_full_attnres_b1`  : `+ Full Per-Layer AttnRes` (`attn_res_block=1`, `+0` matrix FLOPs; Wang et al. 2025 / `Hydra`)
  - `H2a_hydramem_source` : `+ <eos>-Isolated QuietAdam Hashed {2,3}-Gram Depth-Source Memory` (`ngram_inject="source"`,
                            `normed_blocks=[mem, ...]`, `Hydra` #1 `CORE 0.3704` + Huang et al. `arXiv:2501.16975`)
  - `H2b_hydramem_embed`  : `+ <eos>-Isolated QuietAdam Hashed {2,3}-Gram Embed Add` (`ngram_inject="embed"` control,
                            `N-gram AttnRes-Canon` #5; directly tests `source` vs `embed` on unseen repositories)
  - `H3a_canon_d`         : `+ <eos>-Isolated Zero-Init Residual 4-Tap Pre-SwiGLU Canon-D` (`lr_scale=3.0`, Allen-Zhu `arXiv:2512.17351`)
  - `H3b_canon_q_post`    : `+ <eos>-Isolated Zero-Init Residual 4-Tap Post-Proj Canon-Q` (`q_raw + conv4(q_raw)`, leaving `rel_linear(q_in)` sharp)
  - `H3c_canon_ac_sub`    : `+ <eos>-Isolated Zero-Init Residual 4-Tap Sublayer Canon-A/C` (`HydraLM.canon`, `lr_scale=3.0`)
  - `H4_msar_4stream`     : `<eos>-Isolated MSAR 4-Stream {raw, K4, K8, K12} Temporal Depth Attention + HPre` (Qin et al. `arXiv:2610.13630`, #2)
  - `H5_hydra_combo`      : `Hydra-Inkling Synthesis` (`H1_full_attnres_b1 + H2a_hydramem_source + H3a_canon_d`)
"""
import gzip
import json
import math
import os
import sys
import time
from collections import Counter

_DEV_EVENTS = []


def _audit(event, args):
    if event in ("open", "os.listdir", "os.scandir", "os.stat"):
        p = str(args[0]) if args else ""
        if "/data" in p and ("/data/dev" in p or p.endswith("/dev") or "/dev/" in p):
            _DEV_EVENTS.append((event, p))
            raise RuntimeError(f"FORBIDDEN /data/dev access: {event} {p}")


sys.addaudithook(_audit)

import numpy as np
import regex as re
import torch
import torch.nn as nn
import torch.nn.functional as F

# Point this to sr-46/inkling2-quiet-msggate-eq3349@110784ef when reproducing locally.
sys.path.insert(0, os.environ.get("INKLING_STAGE5_BASE", "/workspace/inkling2-quiet-msggate-eq3349"))
import model as MB
import optim_zero1 as OZ_BASE

# Exact prime hash multipliers from `/opt/start/refs/NextTransformer/nexttransformer/methods/hydra/memory.py`
HYDRA_MULTIPLIERS = (
    (1000003, 999983, 999979, 999961),
    (1300021, 1299989, 1299971, 1299967),
    (1600033, 1599997, 1599991, 1599979),
    (1900009, 1899997, 1899991, 1899983),
    (2200013, 2199997, 2199971, 2199959),
    (2500009, 2499997, 2499989, 2499967),
    (2800001, 2799991, 2799971, 2799967),
    (3100007, 3099997, 3099991, 3099973),
)


def _largest_prime_at_most(n: int) -> int:
    def _is_prime(m: int) -> bool:
        if m < 2:
            return False
        i = 2
        while i * i <= m:
            if m % i == 0:
                return False
            i += 1
        return True

    while not _is_prime(n):
        n -= 1
    return n


def _merge_word(w, a, b, ab):
    nw = []
    i, L = 0, len(w)
    while i < L:
        if i + 1 < L and w[i] == a and w[i + 1] == b:
            nw.append(ab)
            i += 2
        else:
            nw.append(w[i])
            i += 1
    return nw


def load_train_panel_eos(panel_name: str, skip_docs: int, max_docs: int = 240, val_repos_n: int = 14, split_seed: int = 202612):
    """Build argument-bearing windows from a fixed document range of /data/train."""
    from itertools import islice
    from types import SimpleNamespace

    if "/task" not in sys.path:
        sys.path.insert(0, "/task")
    from nanotb.appl import decode_offsets
    from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes

    t0 = time.perf_counter()
    docs = []
    n_read = 0
    with gzip.open("/data/train/sessions.jsonl.gz", "rt", encoding="utf-8") as fh:
        records = (json.loads(line) for line in fh)
        eligible = (obj for obj in records if len(obj["text"]) >= 1024)
        for obj in islice(eligible, skip_docs, skip_docs + max_docs):
            n_read += 1
            text = obj["text"]
            calls = tool_call_spans(text, assistant_spans(text))
            spans = [(a, b) for a, b in tool_args_spans(text, calls) if a < b]
            if not spans:
                continue
            repo = obj["repo"].strip().casefold()
            if not repo:
                raise ValueError(f"[{panel_name}] missing repository identity")
            # Parse complete assistant turns before cropping (a crop can cut a closing tag).
            lo = max(0, spans[0][0] - 256)
            hi = min(len(text), lo + 20480)
            docs.append((repo, text[lo:hi], [(a-lo, min(b, hi)-lo) for a, b in spans if a < hi]))

    repos = sorted({r for r, _, _ in docs})
    if not 0 < val_repos_n < len(repos):
        raise ValueError(f"[{panel_name}] cannot hold out {val_repos_n} of {len(repos)} argument-bearing repos")
    rng = np.random.default_rng(split_seed)
    val_repos = {repos[i] for i in rng.permutation(len(repos))[:val_repos_n]}
    train_texts = [t for r, t, _ in docs if r not in val_repos]

    pat = (
        MB.GPT4_SPLIT_PATTERN
        if hasattr(MB, "GPT4_SPLIT_PATTERN")
        else r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
    )
    rx = re.compile(pat)
    piece_counts = Counter()
    for t in train_texts[:110]:
        for m in rx.finditer(t[:8192]):
            b = m.group(0).encode("utf-8")
            if 2 <= len(b) <= 16:
                piece_counts[b] += 1
    mergeable = {bytes([i]): i for i in range(256)}
    nxt = 256
    top_items = piece_counts.most_common(1600)
    words = [[bytes([b]) for b in w] for w, _ in top_items]
    wfreqs = [c for _, c in top_items]
    pair_counts = Counter()
    target_v = 2048
    n_spec = 4
    while nxt < target_v - n_spec:
        pair_counts.clear()
        for w, c in zip(words, wfreqs):
            for i in range(len(w) - 1):
                pair_counts[(w[i], w[i + 1])] += c
        if not pair_counts:
            break
        (a, b), _ = pair_counts.most_common(1)[0]
        ab = a + b
        if ab not in mergeable:
            mergeable[ab] = nxt
            nxt += 1
        words = [_merge_word(w, a, b, ab) for w in words]

    vocab_sz = nxt + n_spec
    bos_id, eos_id = nxt, nxt + 1
    specials = {"<|bos|>": bos_id, "<|eos|>": eos_id, "<|p0|>": nxt + 2, "<|p1|>": nxt + 3}
    ctok = MB.CopyTikTok(pat, mergeable, specials, vocab_sz, bos_id, eos_id)

    decoder = SimpleNamespace(detokenize=ctok.decode)
    # A leading separator aligns the 160 shifted targets in main() with each
    # 159-token training slice plus EOS. Never train on its contextless first token.
    tr_ids, tr_w = [eos_id], [0.0]
    train_repos, val_packs = set(), {}
    train_windows = train_tokens = train_bytes = 0
    for repo, text, spans in docs:
        held_out = repo in val_repos
        if held_out and repo in val_packs:
            continue
        ids = ctok.encode(text)
        off = decode_offsets(decoder, ids, text)
        if off is None:
            raise ValueError(f"[{panel_name}] could not align character offsets for {repo}")
        mask = model_output_mask(text, off, spans)
        # Retain only windows with an actual argument target after the causal shift.
        width = 1023 if held_out else 159
        for start in range(0, len(ids), width):
            stop = min(start + width, len(ids))
            arg = mask[start:stop].copy()
            arg[0] = False
            # The judge groups tokens that jointly decode a Unicode character.
            # Don't cut such a group or count its bytes more than once.
            if (start and off[start, 0] < off[start-1, 1]) or (stop < len(ids) and off[stop, 0] < off[stop-1, 1]):
                continue
            if not arg.any() or (not held_out and stop-start < width):
                continue
            if off[start+1, 0] < off[start, 1]:
                continue
            left, right = off[start, 1], off[stop-1, 1]  # token zero is context only
            nb = span_bytes(text, [(max(a, left), min(b, right)) for a, b in spans if b > left and a < right])
            if nb <= 0:
                raise ValueError(f"[{panel_name}] argument targets without argument bytes for {repo}")
            if held_out:
                val_packs[repo] = (np.asarray(ids[start:stop] + [eos_id], dtype=np.int64), np.r_[arg, False], nb)
                break
            weights = np.where(arg, 1.0, 0.22)
            weights[0] = 0.0
            tr_ids.extend(ids[start:stop] + [eos_id])
            tr_w.extend(weights)
            tr_w.append(0.0)
            train_repos.add(repo)
            train_windows += 1
            train_tokens += int(arg.sum())
            train_bytes += nb

    if train_windows < 2 or val_packs.keys() != val_repos or train_repos.intersection(val_packs):
        raise ValueError(f"[{panel_name}] invalid split: {train_windows} train windows, "
                         f"missing val repos={sorted(val_repos - val_packs.keys())}, "
                         f"overlap={sorted(train_repos.intersection(val_packs))}")
    tr_ids, tr_w = np.asarray(tr_ids, dtype=np.int64), np.asarray(tr_w, dtype=np.float32)
    print(
        f"[{panel_name}] {time.perf_counter()-t0:.1f}s | V={vocab_sz} | arg_docs={len(docs)}/{n_read} | "
        f"train_repos={len(train_repos)} | train_windows={train_windows} | train_arg_tokens={train_tokens} | "
        f"train_arg_bytes={train_bytes} | val_repos/windows={len(val_packs)} | "
        f"val_arg_tokens={sum(int(m.sum()) for _, m, _ in val_packs.values())} | "
        f"val_arg_bytes={sum(nb for _, _, nb in val_packs.values())} | repo_overlap=0", flush=True,
    )
    return vocab_sz, bos_id, eos_id, tr_ids, tr_w, val_packs


def causal_conv_eos(x: torch.Tensor, w: torch.Tensor, seg: torch.Tensor) -> torch.Tensor:
    """`<eos>`-isolated causal depthwise K-tap conv `conv_K(x, w)` (NO residual added; exact `0.0` when `w=0`).
    `x`: `[N, C]`, `w`: `[K, 1, C]` or `[K, C]`, `seg`: `[N]` int32/int64 monotonic document segment IDs.
    """
    xf = x.float()
    wf = w.squeeze(1).float() if w.ndim == 3 else w.float()
    K = wf.shape[0]
    N = xf.shape[0]
    out = xf * wf[0]
    for lag in range(1, K):
        if N > lag:
            same = (seg[lag:] == seg[:-lag]).float().unsqueeze(-1)
            out = out + F.pad(xf[:-lag] * same, (0, 0, lag, 0)) * wf[lag]
    return out


def canon4_eos(x: torch.Tensor, w4: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor) -> torch.Tensor:
    """`<eos>`-isolated residual 4-tap Canon `x + conv4_eos(x, w4)` (`Hydra` / Allen-Zhu `arXiv:2512.17351`).
    Starts at exact bitwise identity (`0.0` diff) when `w4 = 0`.
    """
    xf = x.float()
    wf = w4.squeeze(1).float()
    N = xf.shape[0]
    y = xf * wf[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    return (xf + y).to(x.dtype)


class EosHydraNgramMemory(nn.Module):
    """`<eos>`-isolated prime-hashed `{2, 3}`-gram memory (`Hydra` `memory.py` + `QuietAdam` zero-init projection)."""

    def __init__(self, vocab_size: int, width: int, orders=(2, 3), heads: int = 2, rows: int = 4096, ngram_dim: int = 0, eps: float = 1e-6):
        super().__init__()
        self.orders = tuple(int(n) for n in orders)
        self.heads = int(heads)
        self.dim = int(ngram_dim) if ngram_dim > 0 else int(width)
        assert self.dim % self.heads == 0
        self.head_dim = self.dim // self.heads
        self.pad_id = int(vocab_size)
        self.eps = float(eps)

        self.sizes = []
        sz = int(rows)
        for _ in range(len(self.orders) * self.heads):
            sz = _largest_prime_at_most(sz)
            self.sizes.append(sz)
            sz -= 1
        self.tables = nn.ModuleList([nn.Embedding(s, self.head_dim) for s in self.sizes])
        self.in_dim = len(self.orders) * self.dim
        self.ngram_proj = nn.Linear(self.in_dim, width, bias=False)

    def forward(self, ids: torch.Tensor, seg: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        N = ids.numel()
        t0 = ids.long()
        pad = self.pad_id
        shifted = [t0]
        max_o = max(self.orders)
        for back in range(1, max_o):
            t_b = torch.full_like(t0, pad)
            if N > back:
                t_b[back:] = torch.where(seg[back:] == seg[:-back], t0[:-back], pad)
            shifted.append(t_b)

        parts = []
        slot = 0
        for n in self.orders:
            for _ in range(self.heads):
                mult = HYDRA_MULTIPLIERS[slot % len(HYDRA_MULTIPLIERS)]
                code = shifted[0] * mult[0]
                for back in range(1, n):
                    code = code + (shifted[back] + 1) * mult[back]
                idx_mod = torch.remainder(code, self.sizes[slot])
                parts.append(self.tables[slot](idx_mod).float())
                slot += 1
        z_ng = MB.unweighted_rms_norm_f32(torch.cat(parts, dim=-1), self.eps)
        return F.linear(z_ng, self.ngram_proj.weight.float()).to(out_dtype)


class EosMSARTemporalAug(nn.Module):
    """`<eos>`-isolated MSAR 4-stream temporal augmentation (`raw` + zero-init causal `K=4, 8, 12` depthwise taps)."""

    def __init__(self, width: int):
        super().__init__()
        self.taps = nn.ParameterList([nn.Parameter(torch.zeros(k, 1, width)) for k in (4, 8, 12)])

    def forward(self, raw: torch.Tensor, seg: torch.Tensor) -> torch.Tensor:
        rf = raw.float()
        branches = [rf]
        for w in self.taps:
            branches.append(causal_conv_eos(rf, w, seg))
        return torch.stack(branches, dim=1)  # [N, 4, D]


class MSARDepthRead(nn.Module):
    """MSAR 4-stream pseudo-queries + scalar-per-stream HPre (`arXiv:2610.13630`, `msar/ops.py`)."""

    def __init__(self, width: int):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(4, width))
        self.proj_pre = nn.Parameter(torch.zeros(4 * width, 4))
        self.alpha_pre = nn.Parameter(torch.full((1,), 0.01))
        self.bias_pre = nn.Parameter(torch.zeros(4))

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        # streams: [N, 4, D]
        flat = streams.float().flatten(-2)  # [N, 4*D]
        ms = flat.square().mean(-1, keepdim=True)
        safe_ms = torch.where(ms > 0.0, ms, torch.ones_like(ms))
        logits = (flat @ self.proj_pre.float()) * safe_ms.rsqrt()
        gates = torch.sigmoid(logits * self.alpha_pre.float() + self.bias_pre.float())  # [N, 4]
        return (gates.unsqueeze(-1) * streams.float()).sum(-2)  # [N, D]


def _msar_source_key(source: torch.Tensor) -> torch.Tensor:
    sf = source.float()
    return sf * torch.rsqrt(sf.square().mean(-1, keepdim=True) + 1e-6)


def _msar_completed_read(queries: torch.Tensor, sources: list, keys: list):
    # queries: [Q, 4, D], keys: C * [N, 4, D] -> stacked_keys: [C, N, 4, D]
    stacked_keys = torch.stack(keys, dim=0)
    logits = torch.einsum("qsd,cnsd->qcns", queries.float(), stacked_keys.float()) * (queries.shape[-1] ** -0.5)
    mx = logits.amax(dim=1, keepdim=True).detach()
    ex = (logits - mx).exp()
    den = ex.sum(dim=1, keepdim=True)
    weights = ex / den  # [Q, C, N, 4]
    lse = (mx + den.log()).squeeze(1)  # [Q, N, 4]
    val = weights[:, 0].unsqueeze(-1) * sources[0].float().unsqueeze(0)
    for idx, src in enumerate(sources[1:], 1):
        val = val + weights[:, idx].unsqueeze(-1) * src.float().unsqueeze(0)
    return val, lse  # val: [Q, N, 4, D], lse: [Q, N, 4]


def _msar_merge_partial(completed: torch.Tensor, completed_lse: torch.Tensor, partial: torch.Tensor, partial_key: torch.Tensor, query: torch.Tensor):
    # completed: [N, 4, D], completed_lse: [N, 4], partial: [N, 4, D], query: [4, D]
    logit = torch.einsum("sd,nsd->ns", query.float(), partial_key.float()) * (query.shape[-1] ** -0.5)
    w = torch.stack((completed_lse, logit), dim=0).softmax(dim=0)  # [2, N, 4]
    return w[0].unsqueeze(-1) * completed + w[1].unsqueeze(-1) * partial.float()


class HydraStage5Inkling(MB.Inkling2Mini):
    """1-Pass `Inkling 2 Mini` supporting clean single-factor switches for `Hydra`, `Canon-A/B/C/D`, and `MSAR`."""

    def __init__(self, c: dict, arm: str):
        c_arm = dict(c)
        c_arm["loop_num_passes"] = 1
        if arm in ("H1_full_attnres_b1", "H5_hydra_combo"):
            c_arm["n_layers_per_attn_res_block"] = 1
        super().__init__(c_arm)
        self.arm = arm

        # Disable unused cross-pass `MessageGate` & `message_queries` on 1-pass Inkling (`loop_num_passes=1`)
        ls, le = self.c["loop_start"], self.c["loop_end"]
        self.message_queries.requires_grad_(False)
        for blk in self.layers[ls:le]:
            for mg in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate):
                for p in mg.parameters():
                    p.requires_grad_(False)

        D = int(self.c["hidden"])
        I = int(self.c["inter"])
        L = int(self.c["layers"])
        H = int(self.c["heads"])
        hd = int(self.c["head_dim"])
        V = int(self.c["vocab"])
        eps = float(self.c["eps"])

        self.use_hydramem = arm in ("H2a_hydramem_source", "H2b_hydramem_embed", "H5_hydra_combo")
        self.hydramem_inject = "embed" if arm == "H2b_hydramem_embed" else "source"
        self.use_canon_d = arm in ("H3a_canon_d", "H5_hydra_combo")
        self.use_canon_q = (arm == "H3b_canon_q_post")
        self.use_canon_ac = (arm == "H3c_canon_ac_sub")
        self.use_msar = (arm == "H4_msar_4stream")

        if self.use_hydramem:
            self.memory = EosHydraNgramMemory(
                vocab_size=V,
                width=D,
                orders=(2, 3),
                heads=2,
                rows=int(self.c.get("ngram_rows", 4096)),
                ngram_dim=D,
                eps=eps,
            )
            if self.hydramem_inject == "source":
                # Allow Layer 0 sliding attention to attend to `[mem, x0]` just like `HydraLM` (`2*L + 1` queries)
                self.l0_attn_res_query = nn.Parameter(torch.zeros(D))

        if self.use_canon_d:
            for blk in self.layers:
                blk.canon_d_gate = nn.Parameter(torch.zeros(4, 1, I))
                blk.canon_d_up = nn.Parameter(torch.zeros(4, 1, I))

        if self.use_canon_q:
            for blk in self.layers:
                blk.canon_q = nn.Parameter(torch.zeros(4, 1, H * hd))

        if self.use_canon_ac:
            for blk in self.layers:
                blk.canon_a = nn.Parameter(torch.zeros(4, 1, D))
                blk.canon_c = nn.Parameter(torch.zeros(4, 1, D))

        if self.use_msar:
            # Freeze unused standard AttnRes queries when MSAR owns depth routing
            for blk in self.layers:
                if blk.attn_res_query is not None:
                    blk.attn_res_query.requires_grad_(False)
                blk.mlp_res_query.requires_grad_(False)
            self.final_input_query.requires_grad_(False)
            self.msar_block_layers = int(self.c["n_layers_per_attn_res_block"])
            self.msar_block_sizes = tuple(
                min(self.msar_block_layers, L - st) for st in range(0, L, self.msar_block_layers)
            )
            self.msar_reads = nn.ModuleList([MSARDepthRead(D) for _ in range(2 * L - 1)])
            self.msar_initial = EosMSARTemporalAug(D)
            self.msar_writes = nn.ModuleList([EosMSARTemporalAug(D) for _ in range(2 * L - 1)])

    @torch.no_grad()
    def init_weights(self, seed: int):
        # 1. Run base `Inkling2Mini.init_weights(seed)` FIRST using untouched `g` -> bitwise identical base trunk!
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
        sconv_std = self.c.get("sconv_init_std", 0.02)
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))
        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        self.message_queries.zero_()

        for blk in self.layers:
            for name, m in blk.named_modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            if blk.is_sliding:
                blk.input_layernorm.fill_(1.0)
                blk.k_sconv.copy_(tn(blk.k_sconv.shape) * sconv_std)
                blk.v_sconv.copy_(tn(blk.v_sconv.shape) * sconv_std)
            else:
                blk.q_input_layernorm.fill_(1.0)
                blk.k_input_layernorm.fill_(1.0)
                blk.v_input_layernorm.fill_(1.0)
                blk.k_sconv_static.zero_()
                blk.v_sconv_static.zero_()
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_scale.fill_(1.0)
            blk.rel_scale.fill_(1.0)
            blk.post_attn_sconv.copy_(tn(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn(blk.post_mlp_sconv.shape) * sconv_std)

        # 2. Initialize extra `Hydra` / `Canon` / `MSAR` modules on an isolated generator `g_ext`
        g_ext = torch.Generator(device=self.embed.weight.device).manual_seed(seed + 77777)
        if self.use_hydramem:
            for tbl in self.memory.tables:
                nn.init.trunc_normal_(tbl.weight, 0.0, 1.0, -3.0, 3.0, generator=g_ext)
                tbl.weight.mul_(1.0 / math.sqrt(D))
            self.memory.ngram_proj.weight.zero_()
            if self.hydramem_inject == "source":
                self.l0_attn_res_query.zero_()

        if self.use_canon_d:
            for blk in self.layers:
                blk.canon_d_gate.zero_()
                blk.canon_d_up.zero_()
        if self.use_canon_q:
            for blk in self.layers:
                blk.canon_q.zero_()
        if self.use_canon_ac:
            for blk in self.layers:
                blk.canon_a.zero_()
                blk.canon_c.zero_()
        if self.use_msar:
            for t in self.msar_initial.taps:
                t.zero_()
            for wr in self.msar_writes:
                for t in wr.taps:
                    t.zero_()
            for rd in self.msar_reads:
                rd.query.zero_()
                nn.init.normal_(rd.proj_pre, 0.0, 0.006, generator=g_ext)
                rd.alpha_pre.fill_(0.01)
                rd.bias_pre.zero_()

    def _run_attn_branch(self, blk: MB.Block, qh, kh, vh, log_scale, same1, same2, same3, doc_start, doc_end, cu_seqlens):
        dtype = qh.dtype
        if blk.is_sliding:
            q_in = k_in = v_in = MB.rms_norm_f32(qh, blk.input_layernorm, blk.eps).to(dtype)
            N = q_in.shape[0]
            q_raw = F.linear(q_in, blk.q_proj.weight.to(dtype))
            if self.use_canon_q:
                q_raw = canon4_eos(q_raw, blk.canon_q, same1, same2, same3)
            q = MB.scaled_l2_clip(q_raw.view(N, blk.H, blk.hd), blk.q_scale.view(blk.H, blk.hd), blk.qk_clip)
            k_raw = F.linear(k_in, blk.k_proj.weight.to(dtype))
            k_conv = MB.static_sconv(k_raw, blk.k_sconv, same1, same2, same3).view(N, blk.KV, blk.hd)
            k = MB.l2_clip(k_conv, blk.qk_clip)
            v_raw = F.linear(v_in, blk.v_proj.weight.to(dtype))
            v_conv = MB.static_sconv(v_raw, blk.v_sconv, same1, same2, same3).view(N, blk.KV, blk.hd)
            v = MB.unweighted_rms_norm_f32(v_conv, blk.eps).to(dtype)
            sinks = F.linear(q_in, blk.sink_proj.weight.to(dtype)).float()
            rel_raw = F.linear(q_in, blk.rel_linear.weight.to(dtype)).view(N, blk.H, blk.d_rel)
            rel_states = MB.scaled_l2_clip(rel_raw, blk.rel_scale.view(blk.H, blk.d_rel), blk.rel_clip)
        else:
            q_in = MB.rms_norm_f32(qh, blk.q_input_layernorm, blk.eps).to(dtype)
            k_in = MB.rms_norm_f32(kh, blk.k_input_layernorm, blk.eps).to(dtype)
            v_in = MB.rms_norm_f32(vh, blk.v_input_layernorm, blk.eps).to(dtype)
            N = q_in.shape[0]
            ls = log_scale[:, None, None]
            q_raw = F.linear(q_in, blk.q_proj.weight.to(dtype))
            if self.use_canon_q:
                q_raw = canon4_eos(q_raw, blk.canon_q, same1, same2, same3)
            q = (MB.scaled_l2_clip(q_raw.view(N, blk.H, blk.hd), blk.q_scale.view(blk.H, blk.hd), blk.qk_clip).float() * ls).to(dtype)
            k_raw = F.linear(k_in, blk.k_proj.weight.to(dtype))
            k_conv = MB.dynamic_sconv(k_raw, k_in, blk.k_sconv_static, blk.k_sconv_proj.weight, same1, same2, same3, blk.KV).view(N, blk.KV, blk.hd)
            k = MB.l2_clip(k_conv, blk.qk_clip)
            v_raw = F.linear(v_in, blk.v_proj.weight.to(dtype))
            v_conv = MB.dynamic_sconv(v_raw, v_in, blk.v_sconv_static, blk.v_sconv_proj.weight, same1, same2, same3, blk.KV).view(N, blk.KV, blk.hd)
            v = MB.unweighted_rms_norm_f32(v_conv, blk.eps).to(dtype)
            sinks = F.linear(q_in, blk.sink_proj.weight.to(dtype)).float()
            rel_raw = F.linear(q_in, blk.rel_linear.weight.to(dtype)).view(N, blk.H, blk.d_rel)
            rel_states = (MB.scaled_l2_clip(rel_raw, blk.rel_scale.view(blk.H, blk.d_rel), blk.rel_clip).float() * ls).to(dtype)

        attn_out = MB._block_attn(blk, q, k, v, rel_states, sinks, doc_start, doc_end, cu_seqlens, None, None)
        if q_in.is_cuda:
            return MB._ATTN_POST(attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight, blk.post_attn_sconv, same1, same2, same3)
        gate = torch.sigmoid(F.linear(q_in, blk.o_gate_proj.weight.to(dtype)).float())
        gated = (attn_out.reshape(N, -1).float() * gate).to(dtype)
        proj = F.linear(gated, blk.o_proj.weight.to(dtype))
        return MB.static_sconv(proj, blk.post_attn_sconv, same1, same2, same3).float()

    def _run_mlp_branch(self, blk: MB.Block, m_in: torch.Tensor, same1, same2, same3, dtype: torch.dtype):
        h = MB.rms_norm_f32(m_in, blk.post_attention_layernorm, blk.eps).to(dtype)
        gate = F.linear(h, blk.gate_proj.weight.to(dtype)).float()
        up = F.linear(h, blk.up_proj.weight.to(dtype)).float()
        if self.use_canon_d:
            gate = canon4_eos(gate, blk.canon_d_gate, same1, same2, same3).float()
            up = canon4_eos(up, blk.canon_d_up, same1, same2, same3).float()
        act = (MB.softcap(gate, blk.gate_cap) * torch.sigmoid(gate) * MB.softcap(up, blk.up_cap)).to(dtype)
        out = F.linear(act, blk.down_proj.weight.to(dtype))
        return MB.static_sconv(out, blk.post_mlp_sconv, same1, same2, same3).float()

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        eps = self.c["eps"]
        n_toks = ids.numel()
        idx_pos = torch.arange(n_toks, device=cu_seqlens.device, dtype=torch.int32)
        seg = torch.searchsorted(cu_seqlens[1:], idx_pos, right=True)
        doc_start = cu_seqlens[seg]
        doc_end = cu_seqlens[seg + 1]
        doc_pos = idx_pos - doc_start
        log_scale = 1.0 + self.c["log_scaling_alpha"] * torch.log(
            ((doc_pos + 1).float() / float(self.c["log_scaling_n_floor"])).clamp(min=1.0)
        )
        same1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if n_toks > 1 else idx_pos.new_zeros((0, 1), dtype=torch.float32)
        same2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if n_toks > 2 else idx_pos.new_zeros((0, 1), dtype=torch.float32)
        same3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if n_toks > 3 else idx_pos.new_zeros((0, 1), dtype=torch.float32)

        w_dt = torch.bfloat16 if ids.is_cuda else torch.float32
        out_dt = w_dt
        x_emb = self.embed(ids)
        hidden_states = MB.rms_norm(x_emb, self.embed_norm, eps).to(w_dt)

        if self.use_msar:
            L = len(self.layers)
            initial = self.msar_initial(hidden_states, seg)
            completed = [initial]
            keys = [_msar_source_key(initial)]
            event = 0
            for blk_sz in self.msar_block_sizes:
                stop = event + 2 * blk_sz
                first_read = max(event, 1)
                queries = torch.stack([self.msar_reads[k - 1].query for k in range(first_read, stop)], dim=0)
                retrieved, lse = _msar_completed_read(queries, completed, keys)
                retrieved_l, lse_l = retrieved.unbind(0), lse.unbind(0)
                raw, partial = None, None
                for step in range(event, stop):
                    if step == 0:
                        h_sub = hidden_states
                    else:
                        rd = self.msar_reads[step - 1]
                        streams = retrieved_l[step - first_read]
                        if partial is not None:
                            p_key = _msar_source_key(partial)
                            streams = _msar_merge_partial(streams, lse_l[step - first_read], partial, p_key, rd.query)
                        h_sub = rd(streams).to(w_dt)
                    blk = self.layers[step // 2]
                    if step % 2 == 0:
                        out_delta = self._run_attn_branch(
                            blk, h_sub, h_sub, h_sub, log_scale, same1, same2, same3, doc_start, doc_end, cu_seqlens
                        )
                    else:
                        out_delta = self._run_mlp_branch(blk, h_sub, same1, same2, same3, w_dt)
                    if step == 2 * L - 1:
                        return MB.rms_norm_f32(h_sub.float() + out_delta, self.norm, eps).to(out_dt)
                    raw = out_delta if raw is None else raw + out_delta
                    partial = self.msar_writes[step](raw, seg)
                completed.append(partial)
                keys.append(_msar_source_key(partial))
                event = stop
            raise RuntimeError("MSAR did not reach terminal MLP")

        normed_blocks: list = []
        if self.use_hydramem:
            mem = self.memory(ids, seg, w_dt)
            if self.hydramem_inject == "embed":
                hidden_states = (hidden_states.float() + mem.float()).to(w_dt)
            else:
                # Pass `mem` (`0` at `t=0`) directly as Depth Source 0 (`_BLOCK_AR` does NOT re-normalize `normed_blocks`,
                # avoiding `1/sqrt(eps)` singularity & step-1 unit-RMS shock while giving smooth QuietAdam growth!)
                normed_blocks = [mem]

        for li, blk in enumerate(self.layers):
            if blk.is_sliding:
                if blk.attn_res_query is not None:
                    h_in = MB._BLOCK_AR(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
                elif self.use_hydramem and self.hydramem_inject == "source" and li == 0:
                    h_in = MB._BLOCK_AR(normed_blocks, hidden_states, self.l0_attn_res_query, blk.eps)
                else:
                    h_in = hidden_states
                if self.use_canon_ac:
                    h_in = canon4_eos(h_in, blk.canon_a, same1, same2, same3)
                qh = kh = vh = h_in.to(w_dt)
            else:
                qh, kh, vh = MB._BLOCK_AR(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
                if self.use_canon_ac:
                    qh = canon4_eos(qh, blk.canon_a, same1, same2, same3)
                    kh = canon4_eos(kh, blk.canon_a, same1, same2, same3)
                    vh = canon4_eos(vh, blk.canon_a, same1, same2, same3)
                qh, kh, vh = qh.to(w_dt), kh.to(w_dt), vh.to(w_dt)

            a_f32 = self._run_attn_branch(
                blk, qh, kh, vh, log_scale, same1, same2, same3, doc_start, doc_end, cu_seqlens
            )
            if blk.is_block_boundary:
                normed_br = MB.unweighted_rms_norm_f32(hidden_states, blk.eps).to(w_dt)
                mlp_blocks = [*normed_blocks, normed_br]
                residual = a_f32
            else:
                normed_br = None
                mlp_blocks = normed_blocks
                residual = hidden_states.float() + a_f32

            m_in = MB._BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
            if self.use_canon_ac:
                m_in = canon4_eos(m_in, blk.canon_c, same1, same2, same3)
            m_f32 = self._run_mlp_branch(blk, m_in, same1, same2, same3, w_dt)
            hidden_states = (residual + m_f32).to(w_dt)
            if normed_br is not None:
                normed_blocks = [*normed_blocks, normed_br]

        final_h = MB._BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return MB.rms_norm_f32(final_h, self.norm, eps).to(out_dt)


class HydraStage5Opt(OZ_BASE.ShardedInklingMuonH):
    """Single-rank `ShardedInklingMuonH` routing `HydraMem` (`QuietAdam`), `Canon` (`lr_scale=3.0`), and `MSAR` cleanly."""

    def __init__(self, model: HydraStage5Inkling):
        self.model = model
        self.rank, self.world = 0, 1
        self.m_target = 0.95
        self.b1, self.b2, self.eps, self.mgn = 0.9, 0.98, 1e-20, 1.0
        self.muon_b2 = 0.95
        self.horizon_b2 = True
        self.mom_warm_steps = 200
        self.emb_wd = 0.0
        dev = model.embed.weight.device
        self.dev = dev
        self.act_dtype = torch.float32

        self.muon_params = []
        canon_3d_params = []
        hydra_tables_2d = []
        hydra_proj_2d = []
        msar_2d = []

        for blk in model.layers:
            for name, p in blk.named_parameters():
                if not p.requires_grad:
                    continue
                if p.ndim == 2:
                    self.muon_params.append(p)
                elif name.startswith("canon_"):
                    canon_3d_params.append(p)

        if model.use_hydramem:
            for tbl in model.memory.tables:
                hydra_tables_2d.append(tbl.weight)
            hydra_proj_2d.append(model.memory.ngram_proj.weight)

        if model.use_msar:
            for p in model.msar_initial.parameters():
                if p.requires_grad and p.ndim == 3:
                    canon_3d_params.append(p)
            for wr in model.msar_writes:
                for p in wr.parameters():
                    if p.requires_grad and p.ndim == 3:
                        canon_3d_params.append(p)
            for rd in model.msar_reads:
                for p in rd.parameters():
                    if p.requires_grad and p.ndim == 2:
                        msar_2d.append(p)

        self.is_transposed = [bool(p.shape[0] > p.shape[1]) for p in self.muon_params]
        self.groups = {}
        self.param_to_slot = {}
        for i, p in enumerate(self.muon_params):
            key = (p.shape[1], p.shape[0]) if self.is_transposed[i] else tuple(p.shape)
            pos = len(self.groups.setdefault(key, []))
            self.groups[key].append(i)
            self.param_to_slot[i] = (key, pos)

        self.P_sh, self.buf_sh, self.v_bufs = {}, {}, {}
        self.valid_mask_sh, self.has_padding, self.w_act_tot = {}, {}, {}
        self.g_tot_buf, self.g_sh_buf, self.padded_idx = {}, {}, {}
        self._param_copy_dsts, self._param_copy_srcs = [], []

        def _canon(orig_i: int) -> torch.Tensor:
            p = self.muon_params[orig_i]
            return p.t() if self.is_transposed[orig_i] else p

        for key, idx in self.groups.items():
            d_out, d_in = key
            v_shape_2d = (1, d_in) if d_out < d_in else (d_out, 1)
            cnt = len(idx)
            self.padded_idx[key] = idx
            self.has_padding[key] = False
            self.P_sh[key] = torch.stack([_canon(k).detach().float().clone() for k in idx]).contiguous()
            self.buf_sh[key] = torch.zeros_like(self.P_sh[key])
            self.v_bufs[key] = torch.zeros((cnt,) + v_shape_2d, dtype=torch.float32, device=dev)
            self.valid_mask_sh[key] = torch.ones((cnt, 1, 1), dtype=torch.float32, device=dev)
            w_tot = torch.stack([_canon(k).detach().to(self.act_dtype) for k in idx]).contiguous()
            self.w_act_tot[key] = w_tot
            self.g_tot_buf[key] = torch.zeros((cnt, d_out, d_in), dtype=torch.float32, device=dev)
            self.g_sh_buf[key] = torch.zeros((cnt, d_out, d_in), dtype=torch.float32, device=dev)
            for pos, oi in enumerate(idx):
                self._param_copy_dsts.append(self.muon_params[oi].data)
                self._param_copy_srcs.append(w_tot[pos].t() if self.is_transposed[oi] else w_tot[pos])

        self.head = model.lm_head.weight
        V, D = self.head.shape
        self.head_vocab = self.head_per_rank = self.head_vocab_pad = self.head_r1 = self.head_valid_rows = V
        self.head_r0 = 0
        self.head_has_pad = False
        self.head_act_pad = self.head.detach().to(self.act_dtype).clone()
        self.head_act = self.head_act_pad[:V]
        self.head_sh = self.head.detach().float().clone()
        self.h_mu_sh = torch.zeros_like(self.head_sh)
        self.h_nu_sh = torch.zeros_like(self.head_sh)
        self.g_head_sh = torch.zeros_like(self.head_sh)
        self.t = 0
        self.cum_b1 = self.cum_b2_head = self.cum_b2_muon = 1.0
        self._sched_cpu = torch.zeros(8, dtype=torch.float32)
        self._sched_gpu = torch.zeros(8, dtype=torch.float32, device=dev)

        self.emb = model.embed.weight
        canon_ids = {id(p) for p in canon_3d_params}
        base_non_2d = [p for p in model.parameters() if p.ndim != 2 and p.requires_grad and id(p) not in canon_ids]

        self._adam_groups_spec = [
            {"params": [self.emb] + hydra_tables_2d + base_non_2d + msar_2d, "lr": 0.0, "lr_scale": 1.0},
        ]
        if canon_3d_params:
            self._adam_groups_spec.append({"params": canon_3d_params, "lr": 0.0, "lr_scale": 3.0})
        if hydra_proj_2d:
            # QuietAdam coherent/uncorrelated smooth ramp from exact `0.0`: `0.5 / sqrt(in_dim)`
            proj_lrs = 0.5 / math.sqrt(float(model.memory.in_dim))
            self._adam_groups_spec.append({"params": hydra_proj_2d, "lr": 0.0, "lr_scale": proj_lrs})

        self.adam_params = [self.emb] + hydra_tables_2d + base_non_2d + msar_2d + canon_3d_params + hydra_proj_2d
        self.adam_flat_numel = sum(p.numel() for p in self.adam_params)
        self.adam_flat_buf = torch.zeros(self.adam_flat_numel, dtype=torch.float32, device=dev)
        self._adam_flat_views = []
        off = 0
        for p in self.adam_params:
            n = p.numel()
            fv = self.adam_flat_buf[off : off + n].view_as(p)
            self._adam_flat_views.append(fv)
            p.grad = fv
            off += n
        emb_n = self.emb.numel() + sum(p.numel() for p in hydra_tables_2d)
        self._adam_clip_slices = [self.adam_flat_buf[:emb_n], self.adam_flat_buf[emb_n:]]

        n_req = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert sum(p.numel() for p in self.muon_params + [self.head] + self.adam_params) == n_req, (
            f"Param mismatch in {model.arm}!"
        )
        self._init_adam()


def run_preflight_invariance_checks():
    """Verify step-0 zero-init parity, strict causality (`0.0` diff), and `<eos>` document isolation (`0.0` diff)."""
    cfg = dict(
        vocab=256, bos_id=252, eos_id=253,
        hidden=48, inter=144, layers=6, heads=4, kv_heads=2, head_dim=12,
        sliding_window_size=32, d_rel=8, rel_extent=32,
        qk_l2_clip_threshold=round(2.0 * math.sqrt(12), 6),
        rel_l2_clip_threshold=round(2.0 * math.sqrt(8), 6),
        n_layers_per_attn_res_block=3, full_attn_every_n=6,
        loop_start=3, loop_end=6, loop_num_passes=1, loop_gate_rank=16,
        ngram_rows=256, checkpoint_loop=False, split_checkpoint_loop=False,
    )
    m0 = HydraStage5Inkling(cfg, "H0_unloop_b3_ctrl")
    m0.init_weights(123)
    m0.eval()

    rng = torch.Generator().manual_seed(81)
    x_doc1 = torch.randint(0, 250, (24,), dtype=torch.long, generator=rng)
    x_doc2 = torch.randint(0, 250, (24,), dtype=torch.long, generator=rng)
    x_pack = torch.cat([x_doc1, torch.tensor([253]), x_doc2], dim=0)
    cu_pack, _ = MB.doc_boundaries(x_pack.unsqueeze(0), eos_id=253)
    with torch.no_grad():
        h0 = m0.hidden(x_pack, cu_pack)

    for arm in (
        "H0_unloop_b3_ctrl",
        "H1_full_attnres_b1",
        "H2a_hydramem_source",
        "H2b_hydramem_embed",
        "H3a_canon_d",
        "H3b_canon_q_post",
        "H3c_canon_ac_sub",
        "H4_msar_4stream",
        "H5_hydra_combo",
    ):
        m = HydraStage5Inkling(cfg, arm)
        m.init_weights(123)
        m.eval()
        with torch.no_grad():
            h_a = m.hidden(x_pack, cu_pack)
            # 1. Causality check: corrupt suffix of doc2, verify prefix [0:35] has exact 0.0 diff!
            x_mut = x_pack.clone()
            x_mut[36:] = (x_mut[36:] + 17) % 250
            h_mut = m.hidden(x_mut, cu_pack)
            causal_diff = float((h_a[:36] - h_mut[:36]).abs().max().item())
            assert causal_diff == 0.0, f"[{arm}] CAUSAL VIOLATION: {causal_diff}"

            # 2. `<eos>` isolation check: run `x_doc2` standalone vs packed after `x_doc1 + <eos>`, verify `0.0` diff!
            cu_d2 = torch.tensor([0, len(x_doc2)], dtype=torch.int32)
            h_d2_alone = m.hidden(x_doc2, cu_d2)
            eos_diff = float((h_a[25:] - h_d2_alone).abs().max().item())
            # The standalone matmuls have a different shape; test independence exactly with fixed shapes too.
            x_other_doc = x_pack.clone()
            x_other_doc[:24] = (x_other_doc[:24] + 113) % 250
            h_other = m.hidden(x_other_doc, cu_pack)
            assert torch.equal(h_a[25:], h_other[25:]), f"[{arm}] preceding document affects outputs"
            torch.testing.assert_close(h_a[25:], h_d2_alone, rtol=2e-5, atol=2e-5)

            # 3. Step-0 zero-init parity check for pure zero-init additions onto b=3
            if arm in ("H2a_hydramem_source", "H2b_hydramem_embed", "H3a_canon_d", "H3b_canon_q_post", "H3c_canon_ac_sub"):
                step0_diff = float((h_a - h0).abs().max().item())
                assert step0_diff < 5e-5, f"[{arm}] Step-0 parity violation vs H0: {step0_diff}"

        # 4. Verify non-zero step-0 gradient on `HydraMem` `ngram_proj` (`QuietAdam` theorem!)
        if arm == "H2a_hydramem_source":
            m.train()
            h_tr = m.hidden(x_pack[:-1], MB.doc_boundaries(x_pack[:-1].unsqueeze(0), eos_id=253)[0])
            loss = F.cross_entropy(F.linear(h_tr, m.lm_head.weight), x_pack[1:])
            loss.backward()
            gnorm = float(m.memory.ngram_proj.weight.grad.norm().item())
            assert gnorm > 0.0, f"Dead step-0 gradient on HydraMem ngram_proj! gnorm={gnorm}"
            print(f"[Preflight] H2a_hydramem_source step-0 ||dL/d(ngram_proj)|| = {gnorm:.6f} > 0 (step0_diff={step0_diff:.2e})", flush=True)

        # Zero taps/projections can hide boundary mistakes. Repeat after activating temporal paths.
        with torch.no_grad():
            for name, param in m.named_parameters():
                if any(s in name for s in ('canon_', 'ngram_proj', '.taps.')):
                    param.uniform_(-0.02, 0.02, generator=rng)
            h_active = m.hidden(x_pack, cu_pack)
            assert torch.equal(h_active[:36], m.hidden(x_mut, cu_pack)[:36]), arm
            assert torch.equal(h_active[25:], m.hidden(x_other_doc, cu_pack)[25:]), arm

    print("[Preflight] 9/9 arms: suffix and cross-document mutation max_diff=0 at initialization and with active temporal paths; standalone atol=rtol=2e-5", flush=True)


def main():
    torch.set_num_threads(2)
    run_preflight_invariance_checks()

    panels = [
        ("S2-panel", load_train_panel_eos("S2-panel", skip_docs=220, max_docs=240, val_repos_n=14, split_seed=202604)),
        ("S3-panel", load_train_panel_eos("S3-panel", skip_docs=480, max_docs=240, val_repos_n=14, split_seed=202612)),
    ]
    T, B, STEPS = 160, 2, 60
    arms = [
        "H0_unloop_b3_ctrl",
        "H1_full_attnres_b1",
        "H2a_hydramem_source",
        "H2b_hydramem_embed",
        "H3a_canon_d",
        "H3b_canon_q_post",
        "H3c_canon_ac_sub",
        "H4_msar_4stream",
        "H5_hydra_combo",
    ]
    seeds = [42, 43]
    panel_results = {}

    for panel_name, (vocab_sz, bos_id, eos_id, tr_ids, tr_w, val_packs) in panels:
        panel_results[panel_name] = {a: {} for a in arms}
        n_win = (len(tr_ids) - 1) // T
        cfg_p = dict(
            vocab=vocab_sz, bos_id=bos_id, eos_id=eos_id,
            hidden=80, inter=240, layers=12, heads=4, kv_heads=2, head_dim=20,
            sliding_window_size=64, d_rel=8, rel_extent=64,
            qk_l2_clip_threshold=round(2.0 * math.sqrt(20), 6),
            rel_l2_clip_threshold=round(2.0 * math.sqrt(8), 6),
            n_layers_per_attn_res_block=3, full_attn_every_n=6,
            loop_start=3, loop_end=9, loop_num_passes=1, loop_gate_rank=32,
            ngram_rows=4096,
            checkpoint_loop=False, split_checkpoint_loop=False,
        )
        for seed in seeds:
            rng = np.random.default_rng(seed + 5555)
            sched = [rng.choice(n_win, size=B, replace=False) for _ in range(STEPS)]
            for arm in arms:
                t0 = time.perf_counter()
                model = HydraStage5Inkling(cfg_p, arm=arm)
                model.init_weights(seed)
                opt = HydraStage5Opt(model)

                model.train()
                for step_i, win_idxs in enumerate(sched, 1):
                    frac = step_i / float(STEPS)
                    if step_i <= 6:
                        mult = step_i / 6.0
                    elif frac < 0.78:
                        mult = 1.0
                    else:
                        mult = max(0.0, 1.0 - ((frac - 0.78) / 0.22))
                    lr = 0.020 * mult
                    adam_lr = 0.008 * mult
                    mom_cd = max(0.0, (frac - 0.78) / 0.22)

                    xs = [tr_ids[int(wi) * T : int(wi) * T + T] for wi in win_idxs]
                    ys = [tr_ids[int(wi) * T + 1 : int(wi) * T + T + 1] for wi in win_idxs]
                    ws = [tr_w[int(wi) * T + 1 : int(wi) * T + T + 1] for wi in win_idxs]
                    x_2d = torch.from_numpy(np.stack(xs, axis=0))
                    cu_tr, _ = MB.doc_boundaries(x_2d, eos_id=eos_id)
                    x_t = x_2d.reshape(-1)
                    y_t = torch.from_numpy(np.concatenate(ys))
                    w_t = torch.from_numpy(np.concatenate(ws))

                    opt.zero_grads()
                    h = model.hidden(x_t, cu_tr)
                    logits = F.linear(h.float(), model.lm_head.weight.float())
                    loss = (F.cross_entropy(logits, y_t, reduction="none") * w_t).sum() / w_t.sum().clamp(min=1.0)
                    loss.backward()
                    gW = model.lm_head.weight.grad.detach().clone()
                    model.lm_head.weight.grad = None
                    opt.step(lr=lr, adam_lr=adam_lr, gW_full_or_pad=gW, head_works_list=[], mom_cd_frac=mom_cd)

                opt.sync_fp32_to_model()
                model.eval()
                diag_val = 0.0
                if model.use_hydramem:
                    diag_val = float(model.memory.ngram_proj.weight.float().pow(2).sum(dim=-1).sqrt().mean().item())
                elif model.use_canon_d:
                    diag_val = float(model.layers[5].canon_d_gate.float().abs().mean().item())
                elif model.use_canon_q:
                    diag_val = float(model.layers[5].canon_q.float().abs().mean().item())
                elif model.use_canon_ac:
                    diag_val = float(model.layers[5].canon_a.float().abs().mean().item())
                elif model.use_msar:
                    diag_val = float(model.msar_writes[5].taps[0].float().abs().mean().item())

                repo_bpb = {}
                tot_nats, tot_bytes = 0.0, 0.0
                with torch.no_grad():
                    for repo, (v_ids, arg_mask, nb) in val_packs.items():
                        x_v = torch.from_numpy(v_ids[:-1])
                        y_v = torch.from_numpy(v_ids[1:])
                        is_arg = arg_mask[1:]
                        if not is_arg.any() or nb <= 0:
                            raise ValueError(f"[{panel_name}] no scorable tool arguments for {repo}")
                        cu_v, _ = MB.doc_boundaries(x_v.unsqueeze(0), eos_id=eos_id)
                        h_v = model.hidden(x_v, cu_v)
                        lg_v = F.linear(h_v.float(), model.lm_head.weight.float())
                        nll = F.cross_entropy(lg_v, y_v, reduction="none").numpy()
                        nats = float(nll[is_arg].sum(dtype=np.float64))
                        repo_bpb[repo] = (nats / math.log(2.0)) / nb
                        tot_nats += nats
                        tot_bytes += nb
                vb = (tot_nats / math.log(2.0)) / tot_bytes
                panel_results[panel_name][arm][seed] = (vb, repo_bpb, diag_val)
                print(
                    f"  [{panel_name}] seed={seed} {arm:20s} | unseen_arg_bpb={vb:.5f} | diag={diag_val:.4f} | dt={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    assert _DEV_EVENTS == [], f"Forbidden dev access: {_DEV_EVENTS}"
    print("\n=== Stage-5 NextTransformer (`Hydra` & `MSAR` & `Canon`) on 1-Pass Inkling (`S2+S3`, 56 Repo-Seed Pairs/Arm) ===", flush=True)
    out_summary = {}
    for arm in arms:
        s2_42, rs2_42, dg1 = panel_results["S2-panel"][arm][42]
        s2_43, rs2_43, dg2 = panel_results["S2-panel"][arm][43]
        s3_42, rs3_42, dg3 = panel_results["S3-panel"][arm][42]
        s3_43, rs3_43, dg4 = panel_results["S3-panel"][arm][43]

        b_s2_42, rbs2_42, _ = panel_results["S2-panel"]["H0_unloop_b3_ctrl"][42]
        b_s2_43, rbs2_43, _ = panel_results["S2-panel"]["H0_unloop_b3_ctrl"][43]
        b_s3_42, rbs3_42, _ = panel_results["S3-panel"]["H0_unloop_b3_ctrl"][42]
        b_s3_43, rbs3_43, _ = panel_results["S3-panel"]["H0_unloop_b3_ctrl"][43]

        ps_wins = (
            int(s2_42 < b_s2_42)
            + int(s2_43 < b_s2_43)
            + int(s3_42 < b_s3_42)
            + int(s3_43 < b_s3_43)
        )
        d_s2 = 0.5 * ((s2_42 - b_s2_42) + (s2_43 - b_s2_43))
        d_s3 = 0.5 * ((s3_42 - b_s3_42) + (s3_43 - b_s3_43))
        d_all = 0.5 * (d_s2 + d_s3)
        repo_wins = (
            sum(int(rs2_42[k] < rbs2_42[k]) for k in rs2_42)
            + sum(int(rs2_43[k] < rbs2_43[k]) for k in rs2_43)
            + sum(int(rs3_42[k] < rbs3_42[k]) for k in rs3_42)
            + sum(int(rs3_43[k] < rbs3_43[k]) for k in rs3_43)
        )
        dg_mean = 0.25 * (dg1 + dg2 + dg3 + dg4)
        out_summary[arm] = dict(
            s2_42=s2_42, s2_43=s2_43, s3_42=s3_42, s3_43=s3_43,
            d_s2=d_s2, d_s3=d_s3, d_all=d_all, ps_wins=ps_wins, repo_wins=repo_wins, diag=dg_mean,
        )
        print(
            f"  {arm:20s} | d_S2={d_s2:+.5f} | d_S3={d_s3:+.5f} | d_ALL={d_all:+.5f} | panel_seeds={ps_wins}/4 | repos={repo_wins}/56 | diag={dg_mean:.4f}",
            flush=True,
        )
    with open("/workspace/ablate_stage5_hydra46.json", "w") as fh:
        json.dump(out_summary, fh, indent=2)


if __name__ == "__main__":
    main()
