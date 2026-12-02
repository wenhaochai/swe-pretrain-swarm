"""Pass-Conditioned Core-MoE Inkling 2 Mini (`MoEUT-Inkling`, Group A 60m Confirmation) + `CopyTikTok` (`V=32,768`).

Architecture (`sr-03/exp04-a-inkling2-coremoe-60m`):
  1. Exact `Inkling 2 Mini` Spine (`/opt/start/arch/inkling_2_mini`, Thinking Machines Lab, Apache-2.0):
     - 12 physical layers -> 24 logical visits: 3 Prelude (`0..2`, 1 pass) + 6 Looped Core (`3..8`, 3 passes) +
       3 Coda (`9..11`, 1 pass).
     - Hybrid 5:1 sliding/full causal attention: physical layers `5` and `11` use full 32K causal attention (4 of 24
       logical visits); the remaining 10 physical layers use 1,024-token sliding-window causal attention (20 of 24).
     - Scaled `D=1024, H=16, KV=4, hd=64` (4:1 GQA), learned Q scale + L2 clip (`16.0`) + full-layer log position
       scaling (`floor=8192, alpha=0.1`), 4-tap causal short conv on K and V (static on sliding, dynamic on full) +
       K L2 clip + unweighted V RMSNorm, input-conditioned relative lag bias (`d_rel=16`, L2 clip `8.0`,
       `rel_extent=1024`, no RoPE), per-token attention sink, sigmoid output gate, post-attn / post-MLP static 4-tap
       short convs, Block Attention Residuals (`block_size=3`), and rank-32 cross-pass `MessageGate` (`q, k, v, mlp`).
  2. Pass-Conditioned Core-MoE (`Csordas et al., 2024`, MoEUT; `Dai et al., 2024`, DeepSeekMoE; `Wang et al., 2024`,
     Aux-Loss-Free Load Balancing; `Bjorck et al., 2024`; `Prairie et al., 2026`):
     - Controlled by `moe_scope in ("core", "all", "none")`:
       * `"none"`: 100% bit-exact Dense `Inkling 2 Mini` (`inter = 3072`).
       * `"core"` (default): Prelude (`0..2`) & Coda (`9..11`) keep Dense Softcapped-SwiGLU (`inter = 3072`);
         Looped Core (`3..8`, 18/24 logical visits = 75% of compute) uses `1` Shared Expert (`I_s = 1024`) + `E = 8`
         Routed Experts (`I_e = 1024`, `top_k = 2`, `routed_scale = 2.0`), matching `I_active = 1024 + 2*1024 = 3072`
         (`1.000x` active FLOPs of Dense `Inkling 2 Mini`, `344.8M` physical / `735.8M` unrolled logical parameters).
       * Across 3 core loop passes, each routed expert receives `3 * (2 / 8) = 0.75` token-visits per sequence token
         (`3x-6x` higher than non-looped MoE), eliminating expert starvation while allowing pass-specific routing via
         `router_weight[pass_idx]` (`[3, 8, D]`) and aux-loss-free `expert_bias[pass_idx]` (`[3, 8]`).
     - Training uses native SM90 `F.grouped_mm` (`GroupedMmBackward0` autograd); inference (`not self.training`) uses
       row-independent 4096-chunked exact-zero-masked `F.linear` so `M.logits` has `0.0` ULP cross-token routing
       coupling under prefix-perturbation `causal_check` and `0.0` cross-call drift under `stateless_check`.
  3. Verified Exact-Equivalence Group-D SM90 Kernels:
     - `sr-72/d-inkling-attn@46e506c8` (`InklingAttnFused`, `(64,64,8,2)` fwd + `(32,64,8,2)` rolled-GQA bwd, `<= 24 B`
       SM90 register spill, eliminating `373 GB/step/GPU` `[N, H, 1024]` `rel_logits` + `d_rel_logits` HBM traffic) +
       pre-hoisted `_block_bounds` across all 24 logical visits + `sr-56/inkling-sink-prelude@cf5b611b` (`_bwd_prelude`).
     - `sr-71/d-inkling-attnres@7dc896e` (`_BlockAttnRes` single-pass SM90 Triton forward + deterministic backward).
     - `sr-55/inkling-message-mix@b4c241f` (in-place `out.add_` in `message_attn_res_all`).
  4. `CopyTikTok` (`ISO_HOMO_COPY_BPE_PAT`, `V=32,768`) + RFC-8259 / `cat -n` gutter transducer conjugate tables,
     adapted from `sr-30/exp01-abl-noptr-900s@e5315ca0`.

Spec 8.2 interface: `load(out_dir, device) -> M` with `tokenize / detokenize / token_offsets / bos_id / context / logits`.
"""
import base64
import contextlib
import inspect
import json
import math
import os
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

_FORCE_TRITON_INTERPRET = False
_ATTN_BACKEND = {"sliding": "fused", "full": "fused"}

BOS_ID, EOS_ID = 128000, 128001

ISO_HOMO_COPY_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)
HOMO_COPY_BPE_PAT = ISO_HOMO_COPY_BPE_PAT
COPY_BPE_PAT = ISO_HOMO_COPY_BPE_PAT

DEFAULT_TOKENIZER_PATHS = (
    "/data/tokenizer.json",
    "/data/tokenizer/tokenizer.json",
    "/task/tokenizer/tokenizer.json",
)

CONFIG = dict(
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    hidden=1024,
    inter=3072,
    layers=12,
    heads=16,
    kv_heads=4,
    head_dim=64,
    sliding_window_size=1024,
    attn_mode="fa3_rope",          # "fa3_rope" (SM90 FA3 + Partial-RoPE SWA / NoPE Full) or "rel_bias"
    rope_theta_sliding=10000.0,    # Dense 16-pair Partial-RoPE spectrum inside 1,024-token sliding windows (20/24 visits)
    rope_theta_full=500000.0,      # Unused when rope_dim_full=0 (kept for backward compatibility)
    rope_dim_sliding=32,           # Partial-RoPE: rotate [0:32], keep [32:64] rotation-free for AtomBridge & lexical match
    rope_dim_full=0,               # 100% NoPE on Full-32K global causal visits (layers 5 & 11; 4/24 visits)
    use_atom_bridge=True,          # <eos>-isolated {t-1, t-2, t} Q/K AtomBridge in [32:64] NoPE subspace
    d_rel=16,
    rel_extent=1024,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,     # 2 * sqrt(head_dim=64)
    rel_l2_clip_threshold=8.0,     # 2 * sqrt(d_rel=16)
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=3,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=3,
    loop_end=9,
    loop_num_passes=3,
    loop_gate_rank=32,
    moe_scope="none",              # "none" (dense Inkling2Mini), "core" (layers 3..8), or "all" (0..11)
    moe_num_experts=8,
    moe_top_k=2,
    moe_shared_inter=1024,
    moe_routed_inter=1024,
    moe_routed_scale=2.0,
    moe_pass_router=True,
    moe_sconv_router=True,
    use_ve=True,                   # 4-pass untied gated token value embeddings ([V, 4 * KV * hd], 0 matmul FLOPs)
    ve_num_slots=4,                # 0: prelude, 1: core p0, 2: core p1, 3: core p2 + coda
    ve_gate_dim=32,
    ve_init_std=0.25,
    ve_gate_bias_init=-2.0,
    use_softcap=True,              # Asymmetric sigmoid logit softcap: 23.0 * sigmoid((z + 5.0) / 7.5)
    softcap_cap=23.0,
    softcap_bias=5.0,
    softcap_temp=7.5,
    use_surface_emb=False,
    use_surface_head=False,
    checkpoint_loop=True,
    ckpt_loop_passes=2,            # Selective loop ckpt: checkpoint Prelude + Core passes [0, 1]; keep pass 2 + Coda live
    ckpt_coda_layers=0,
    eps=1e-6,
    seq_len=32768,
)


# --------------------------------------------------------------------------------------------- Tokenizer & Conjugates
class CopyTikTok:
    """Lossless byte-level BPE tokenizer backed by tiktoken with O(N) bit-exact UTF-8 character offsets."""

    def __init__(
        self,
        pat_str: str,
        mergeable_ranks: dict,
        special_tokens: dict,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
    ):
        import tiktoken

        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = dict(special_tokens)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(special_tokens.values()) if special_tokens else 0,
            self.bos_id,
            self.eos_id,
        )
        self.vocab_size = max(int(vocab_size), max_id + 1)
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        char_len = [-1] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                char_len[idx] = len(b.decode("utf-8"))
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len

    def encode(self, text: str) -> list:
        return self._enc.encode(text, allowed_special="all")

    def encode_native(self, text: str):
        """Bit-exact native uint32 array encoding via tiktoken.encode_to_numpy (Group D: sr-54/sr-56)."""
        enc_np = getattr(self._enc, "encode_to_numpy", None)
        if enc_np is not None:
            try:
                return enc_np(text, allowed_special="all")
            except UnicodeEncodeError:
                pass
        return self._enc.encode(text, allowed_special="all")

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")

    def decode(self, ids) -> str:
        pb = self.pb
        return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        b = s.encode("utf-8")
        return self.mergeable_ranks.get(b)

    def token_offsets(self, text: str) -> list:
        ids = self.encode(text)
        n = len(ids)
        if n == 0:
            return []
        clen = self.char_len
        pb = self.pb
        out = [None] * n
        pos = 0
        buf = b""
        read = 0
        for i, tid in enumerate(ids):
            if not buf:
                cl = clen[tid]
                if cl >= 0:
                    end = pos + cl
                    out[i] = (pos, end)
                    pos = end
                    read = i + 1
                    continue
            buf += pb[tid]
            try:
                s = buf.decode("utf-8")
            except UnicodeDecodeError:
                continue
            end = pos + len(s)
            for j in range(read, i + 1):
                out[j] = (pos, end)
            pos = end
            buf = b""
            read = i + 1
        if read < n:
            for j in range(read, n):
                out[j] = (pos, pos)
        return out

    def save(self, path: str):
        n_merge = (max(self.mergeable_ranks.values()) + 1) if self.mergeable_ranks else 0
        ordered = [None] * n_merge
        for b_seq, idx in self.mergeable_ranks.items():
            ordered[idx] = base64.b64encode(b_seq).decode("ascii")
        payload = {
            "type": "copy_tiktok",
            "pat_str": self.pat_str,
            "vocab_size": self.vocab_size,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "special_tokens": self.special_tokens,
            "tokens_b64": ordered,
        }
        tmp = path + f".tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        return cls(
            pat_str=d["pat_str"],
            mergeable_ranks=mergeable_ranks,
            special_tokens={k: int(v) for k, v in d["special_tokens"].items()},
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
        )


_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")


def rfc8259_escape_bytes(b: bytes) -> bytes:
    out = bytearray()
    for ch in b:
        if ch == 92:
            out.extend(b"\\\\")
        elif ch == 34:
            out.extend(b'\\"')
        elif ch == 10:
            out.extend(b"\\n")
        elif ch == 13:
            out.extend(b"\\r")
        elif ch == 9:
            out.extend(b"\\t")
        else:
            out.append(ch)
    return bytes(out)


def build_transducer_conjugate_tables(tok, vocab_size: int):
    """Constructs RFC-8259 escape & `cat -n` gutter conjugate/canonicalization tables over `CopyTikTok`."""
    phi_train = np.full(vocab_size, -1, dtype=np.int64)
    bij_lut = np.full(vocab_size, -1, dtype=np.int64)
    canon_lut = np.arange(vocab_size, dtype=np.int64)
    stats = {"n_bij_pairs": 0, "n_sec_escape": 0, "n_gutter_trans": 0}
    if not isinstance(tok, CopyTikTok):
        return phi_train, bij_lut, canon_lut, stats

    specials_set = set(tok.special_tokens.values())
    mr = tok.mergeable_ranks

    fwd_edges = {}
    escaped_targets = set()
    for b_seq, tid in mr.items():
        if tid < 0 or tid >= vocab_size or tid in specials_set or not b_seq:
            continue
        b_esc = rfc8259_escape_bytes(b_seq)
        if b_esc != b_seq:
            dst = mr.get(b_esc, -1)
            if 0 <= dst < vocab_size and dst != tid and dst not in specials_set:
                fwd_edges[int(tid)] = int(dst)
                escaped_targets.add(int(dst))

    n_bij = 0
    for src, dst in sorted(fwd_edges.items()):
        if src not in escaped_targets:
            if bij_lut[src] < 0 and bij_lut[dst] < 0:
                bij_lut[src] = dst
                bij_lut[dst] = src
                phi_train[src] = dst
                phi_train[dst] = src
                canon_lut[dst] = src
                n_bij += 1

    n_sec = 0
    for src, dst in sorted(fwd_edges.items()):
        if src in escaped_targets:
            if phi_train[dst] < 0 and dst != src:
                phi_train[dst] = src
                n_sec += 1
            canon_lut[dst] = int(canon_lut[src])

    nl_id = mr.get(b"\n", -1)
    esc_nl_id = mr.get(b"\\n", -1)
    n_gut = 0
    for b_seq, tid in mr.items():
        tid_i = int(tid)
        if tid_i < 0 or tid_i >= vocab_size or tid_i in specials_set or not b_seq:
            continue
        if _RE_GUTTER_BYTES.match(b_seq) is not None:
            if 0 <= nl_id < vocab_size and nl_id not in specials_set:
                canon_lut[tid_i] = int(nl_id)
            if phi_train[tid_i] < 0 and 0 <= esc_nl_id < vocab_size and esc_nl_id not in specials_set and tid_i != esc_nl_id:
                phi_train[tid_i] = int(esc_nl_id)
                n_gut += 1

    stats["n_bij_pairs"] = n_bij
    stats["n_sec_escape"] = n_sec
    stats["n_gutter_trans"] = n_gut
    return phi_train, bij_lut, canon_lut, stats


def build_surface_rows(tok) -> tuple[torch.Tensor | None, dict]:
    """Builds `[V, 3]` representative row indices `(stem_norm, masked_pfx3, masked_sfx3)` over `CopyTikTok` pieces."""
    if not isinstance(tok, CopyTikTok):
        return None, {"enabled": False}
    _, _, canonical, _ = build_transducer_conjugate_tables(tok, tok.vocab_size)
    pieces = tok.pb
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{}, {}, {}]
    special = set(int(s) for s in tok.special_tokens.values()) | {int(tok.bos_id), int(tok.eos_id)}
    n_alnum = 0
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        c = pieces[int(canonical[i])]
        norm = c.strip(b" ").lower()
        if norm and re.fullmatch(rb"[a-z0-9_]+", norm):
            n_alnum += 1
            numerical = re.sub(rb"[0-9]", b"#", norm)
            keys = ((0, norm), (1, numerical[:3]), (2, numerical[-3:]))
        else:
            keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dictionaries)):
            out[i, j] = d.setdefault(k, i)
    stats = {
        "enabled": True,
        "vocab_size": V,
        "n_alnum_pieces": n_alnum,
        "unique_norm": len(dictionaries[0]),
        "unique_pfx3": len(dictionaries[1]),
        "unique_sfx3": len(dictionaries[2]),
        "shared_norm_rows": int(np.sum(out[:, 0] != np.arange(V))),
        "shared_pfx3_rows": int(np.sum(out[:, 1] != np.arange(V))),
        "shared_sfx3_rows": int(np.sum(out[:, 2] != np.arange(V))),
    }
    return torch.from_numpy(out), stats


def resolve_tokenizer_path(*extra_candidates) -> str:
    candidates = list(extra_candidates)
    env_tok = os.environ.get("NANOTB_TOKENIZER")
    if env_tok:
        candidates.append(env_tok)
    candidates.extend(DEFAULT_TOKENIZER_PATHS)
    for p in candidates:
        if not p:
            continue
        if os.path.isdir(p):
            p = os.path.join(p, "tokenizer.json")
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"Could not find Marin base tokenizer in {candidates}")


# --------------------------------------------------------------------------------------------- Norms & Activations
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps).to(x.dtype)


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps)


def unweighted_rms_norm_f32(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps)


def l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def scaled_l2_clip(x: torch.Tensor, scale: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float() * scale.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


def softcap_logits(logits: torch.Tensor, cap: float = 23.0, bias: float = 5.0, temp: float = 7.5) -> torch.Tensor:
    """Asymmetric sigmoid logit softcap `cap * sigmoid((z + bias) / temp)` in FP32."""
    z = logits.float() if logits.dtype != torch.float32 else logits
    return float(cap) * torch.sigmoid((z + float(bias)) * (1.0 / float(temp)))


_ROPE_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def get_rope_table(max_len: int, head_dim: int, theta: float, device: torch.device):
    alloc_T = max(int(max_len), 32768)
    key = (device.type, device.index if device.type == "cuda" else -1, int(head_dim), float(theta))
    cached = _ROPE_CACHE.get(key)
    if cached is not None and cached[0].shape[0] >= alloc_T:
        return cached
    inv_freq = 1.0 / (float(theta) ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(alloc_T, device=device, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    pair = (emb.cos().contiguous(), emb.sin().contiguous())
    _ROPE_CACHE[key] = pair
    return pair


def apply_rope(x: torch.Tensor, cos: torch.Tensor | None, sin: torch.Tensor | None) -> torch.Tensor:
    if cos is None or sin is None:
        return x
    r_dim = cos.shape[-1]
    if r_dim <= 0:
        return x
    d = r_dim // 2
    if r_dim == x.shape[-1]:
        xf = x.float()
        rot = torch.cat([-xf[..., d:], xf[..., :d]], dim=-1)
        return (xf * cos[:, None, :] + rot * sin[:, None, :]).to(x.dtype)
    xr = x[..., :r_dim].float()
    rot = torch.cat([-xr[..., d:], xr[..., :d]], dim=-1)
    x_rot = (xr * cos[:, None, :] + rot * sin[:, None, :]).to(x.dtype)
    return torch.cat([x_rot, x[..., r_dim:]], dim=-1)


# --------------------------------------------------------------------------------------------- Document Indexing
def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids [B, T] (CPU or GPU) -> cu_seqlens int32 over flattened B*T tokens (new doc at window start and after EOS)."""
    B, T = ids_2d.shape
    N = B * T
    if N == 0:
        return torch.zeros(1, dtype=torch.int32, device=ids_2d.device), 0
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.flatten()).flatten().to(torch.int32)
    cu = torch.cat([pos, torch.tensor([N], dtype=torch.int32, device=ids_2d.device)])
    max_len = int((cu[1:] - cu[:-1]).max())
    return cu, max_len


def doc_boundaries_and_pos_np(ids_2d: np.ndarray, eos_id: int = EOS_ID):
    """Zero-GIL pure-NumPy causal document boundary builder for background `StageLoader`."""
    B, T = ids_2d.shape
    N = B * T
    if N == 0:
        return (
            np.zeros(1, dtype=np.int32),
            0,
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=bool),
        )
    starts = np.zeros((B, T), dtype=bool)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    s_flat = starts.reshape(-1)
    pos_starts = np.flatnonzero(s_flat)
    cu = np.empty(len(pos_starts) + 1, dtype=np.int32)
    cu[:-1] = pos_starts
    cu[-1] = N
    max_len = int((cu[1:] - cu[:-1]).max())
    seg_id = np.cumsum(s_flat, dtype=np.int64) - 1
    pos_ids = np.arange(N, dtype=np.int64) - pos_starts[seg_id]
    doc_keep = ~s_flat
    return cu, max_len, pos_ids, doc_keep


def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
    """Precompute per-token document bounds, doc_pos, log-position scale, and 3-lag same-document masks without host sync."""
    device = cu_seqlens.device
    idx = torch.arange(n_tokens, device=device, dtype=torch.int32)
    if n_tokens == 0:
        z_f = idx.new_zeros((0,), dtype=torch.float32)
        z_m = idx.new_zeros((0, 1), dtype=torch.float32)
        return idx, idx, idx, z_f, z_m, z_m, z_m
    if cu_seqlens.numel() == 2:
        doc_start = torch.zeros_like(idx)
        doc_end = torch.full_like(idx, n_tokens)
        doc_pos = idx
        same1 = idx.new_ones((max(0, n_tokens - 1), 1), dtype=torch.float32)
        same2 = idx.new_ones((max(0, n_tokens - 2), 1), dtype=torch.float32)
        same3 = idx.new_ones((max(0, n_tokens - 3), 1), dtype=torch.float32)
    else:
        seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
        doc_start = cu_seqlens[seg]
        doc_end = cu_seqlens[seg + 1]
        doc_pos = idx - doc_start
        same1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if n_tokens > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
        same2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if n_tokens > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
        same3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if n_tokens > 3 else idx.new_zeros((0, 1), dtype=torch.float32)
    log_scale = 1.0 + alpha * torch.log(((doc_pos + 1).float() / float(n_floor)).clamp(min=1.0))
    return doc_start, doc_end, doc_pos, log_scale, same1, same2, same3


# --------------------------------------------------------------------------------------------- Causal Short Convs
from inkling_sconv import static_sconv, dynamic_sconv, verify_sconv


def _build_atom_pack(
    ve_slot: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, eps: float
) -> torch.Tensor:
    """Build `<eos>`-isolated `[5, N, KV, 16]` BF16 `(a0, a_{t-1}, b0, b_{t-1}, b_{t-2})` token-identity anchors."""
    N = ve_slot.shape[0]
    a0 = unweighted_rms_norm_f32(ve_slot[..., 32:48], eps).to(torch.bfloat16)
    b0 = unweighted_rms_norm_f32(ve_slot[..., 48:64], eps).to(torch.bfloat16)
    if N > 1:
        s1 = same1[:, :, None].to(torch.bfloat16)
        a_m1 = F.pad(a0[:-1] * s1, (0, 0, 0, 0, 1, 0))
        b_m1 = F.pad(b0[:-1] * s1, (0, 0, 0, 0, 1, 0))
    else:
        a_m1 = torch.zeros_like(a0)
        b_m1 = torch.zeros_like(b0)
    if N > 2:
        s2 = same2[:, :, None].to(torch.bfloat16)
        b_m2 = F.pad(b0[:-2] * s2, (0, 0, 0, 0, 2, 0))
    else:
        b_m2 = torch.zeros_like(b0)
    return torch.stack((a0, a_m1, b0, b_m1, b_m2), dim=0)


# --------------------------------------------------------------------------------------------- SM90 FA3 Varlen Attention
_FA3_CAPS: dict[tuple, tuple] = {}


class _EnsureContigGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, dout):
        return dout if dout.is_contiguous() else dout.contiguous()


def get_fa3_caps(H: int, KV: int, hd: int):
    dev_idx = torch.cuda.current_device() if torch.cuda.is_available() else -1
    key = (dev_idx, int(H), int(KV), int(hd))
    if key in _FA3_CAPS:
        return _FA3_CAPS[key]
    if not torch.cuda.is_available():
        _FA3_CAPS[key] = (None, False, False)
        return _FA3_CAPS[key]
    try:
        major, _ = torch.cuda.get_device_capability()
        if major != 9:
            _FA3_CAPS[key] = (None, False, False)
            return _FA3_CAPS[key]
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        from kernels import get_kernel
        try:
            mod = get_kernel("kernels-community/flash-attn3", version=1)
        except Exception:
            if "HF_HOME" not in os.environ:
                for cand in (
                    "<root>/cache/huggingface",
                    "/root/.cache/huggingface",
                    "/tmp/huggingface",
                ):
                    if os.path.isdir(cand):
                        os.environ["HF_HOME"] = cand
                        break
            mod = get_kernel("kernels-community/flash-attn3", version=1)
        sig = inspect.signature(mod.flash_attn_varlen_func)
        has_win_arg = "window_size" in sig.parameters
        dev = torch.device("cuda", torch.cuda.current_device())
        with torch.enable_grad():
            qp = torch.randn(128, H, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            kp = torch.randn(128, KV, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            vp = torch.randn(128, KV, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            cu = torch.tensor([0, 64, 128], device=dev, dtype=torch.int32)
            glob_ok, win_ok = False, False
            try:
                o = mod.flash_attn_varlen_func(qp, kp, vp, cu, cu, 64, 64, causal=True)
                o = o[0] if isinstance(o, tuple) else o
                torch.autograd.grad(o, (qp, kp, vp), grad_outputs=torch.ones_like(o))
                glob_ok = True
            except Exception:
                glob_ok = False
            if glob_ok and has_win_arg:
                try:
                    o2 = mod.flash_attn_varlen_func(qp, kp, vp, cu, cu, 64, 64, causal=True, window_size=(32, 0))
                    o2 = o2[0] if isinstance(o2, tuple) else o2
                    torch.autograd.grad(o2, (qp, kp, vp), grad_outputs=torch.ones_like(o2))
                    win_ok = True
                except Exception:
                    win_ok = False
        _FA3_CAPS[key] = (mod if glob_ok else None, glob_ok, win_ok)
    except Exception:
        _FA3_CAPS[key] = (None, False, False)
    return _FA3_CAPS[key]


class _FA2VarlenFallback(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu_seqlens, max_seqlen: int, window: int):
        wl = int(window - 1) if window > 0 else None
        wr = 0 if window > 0 else None
        out, lse, rng_state, _, _ = torch.ops.aten._flash_attention_forward(
            q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
            0.0, True, False, window_size_left=wl, window_size_right=wr,
        )
        ctx.save_for_backward(q, k, v, out, lse, cu_seqlens, rng_state)
        ctx.max_seqlen = max_seqlen
        ctx.wl = wl
        ctx.wr = wr
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse, cu_seqlens, rng_state = ctx.saved_tensors
        dout = dout.contiguous()
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        torch.ops.aten._flash_attention_backward(
            dout, q, k, v, out, lse, dq, dk, dv,
            cu_seqlens, cu_seqlens, ctx.max_seqlen, ctx.max_seqlen,
            0.0, True, rng_state, None, None,
            window_size_left=ctx.wl, window_size_right=ctx.wr,
        )
        return dq, dk, dv, None, None, None


def _cpu_varlen_causal_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens: torch.Tensor, window: int):
    """Exact f32-accumulated varlen causal + sliding-window attention fallback for CPU preflight and CPU scoring."""
    if q.shape[0] == 0:
        return q.new_empty((0, q.shape[1], v.shape[2]))
    enable_gqa = q.shape[1] != k.shape[1]
    outs = []
    idx64 = torch.arange(64, device=q.device)
    cu = cu_seqlens.tolist()
    for i in range(len(cu) - 1):
        a, b = cu[i], cu[i + 1]
        L = b - a
        if L <= 0:
            continue
        pad = (-L) % 64
        Lp = L + pad
        qs = F.pad(q[a:b].transpose(0, 1).unsqueeze(0).float(), (0, 0, 0, pad))
        ks = F.pad(k[a:b].transpose(0, 1).unsqueeze(0).float(), (0, 0, 0, pad))
        vs = F.pad(v[a:b].transpose(0, 1).unsqueeze(0).float(), (0, 0, 0, pad))
        tiles = []
        for t0 in range(0, Lp, 64):
            t1 = t0 + 64
            q_idx = (t0 + idx64)[:, None]
            k0 = max(0, t0 - window + 1) if window > 0 else 0
            k_idx = torch.arange(k0, t1, device=q.device)[None, :]
            dist = q_idx - k_idx
            mask = dist >= 0
            if window > 0:
                mask = mask & (dist < window)
            ot = F.scaled_dot_product_attention(
                qs[:, :, t0:t1], ks[:, :, k0:t1], vs[:, :, k0:t1],
                attn_mask=mask, enable_gqa=enable_gqa,
            )
            tiles.append(ot)
        os_ = torch.cat(tiles, dim=2)
        outs.append(os_[0, :, :L, :].transpose(0, 1).to(q.dtype))
    return torch.cat(outs, dim=0) if outs else q.new_empty((0, q.shape[1], v.shape[2]))


def _fa3_varlen_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    window: int,
):
    if q.shape[0] == 0:
        return q.new_empty((0, q.shape[1], v.shape[2]))
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    if q.is_cuda:
        H, KV, hd = q.shape[1], k.shape[1], q.shape[2]
        fa3_mod, glob_ok, win_ok = get_fa3_caps(H, KV, hd)
        if window > 0:
            if fa3_mod is not None and win_ok:
                out = fa3_mod.flash_attn_varlen_func(
                    q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
                    causal=True, window_size=(int(window - 1), 0),
                )
                out = out[0] if isinstance(out, tuple) else out
                return _EnsureContigGrad.apply(out)
        else:
            if fa3_mod is not None and glob_ok:
                out = fa3_mod.flash_attn_varlen_func(
                    q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
                    causal=True,
                )
                out = out[0] if isinstance(out, tuple) else out
                return _EnsureContigGrad.apply(out)
        return _EnsureContigGrad.apply(_FA2VarlenFallback.apply(q, k, v, cu_seqlens, int(max_seqlen), int(window)))
    return _cpu_varlen_causal_attn(q, k, v, cu_seqlens, int(window))


# ----------------------------------------------------------------------- Triton Attention (rel-pos bias + sinks + GQA)
def _block_bounds(doc_start: torch.Tensor, doc_end: torch.Tensor, N: int, is_sliding: bool, window: int, BM: int, BN: int):
    """`kv_lo[q_block]` (first kv token, floored to `BN`) and `q_hi[kv_block]` (one past last query token)."""
    cdiv_m = (N + BM - 1) // BM
    cdiv_n = (N + BN - 1) // BN
    idx = torch.arange(N, device=doc_start.device, dtype=torch.int64)
    lo_tok = doc_start.long()
    if is_sliding:
        lo_tok = torch.maximum(lo_tok, idx - (window - 1))
    lo_tok = F.pad(lo_tok, (0, cdiv_m * BM - N), value=N)
    kv_lo = ((lo_tok.view(cdiv_m, BM).amin(1) // BN) * BN).to(torch.int32).contiguous()
    hi_tok = doc_end.long()
    if is_sliding:
        hi_tok = torch.minimum(hi_tok, idx + window)
    hi_tok = F.pad(hi_tok, (0, cdiv_n * BN - N), value=0)
    q_hi = hi_tok.view(cdiv_n, BN).amax(1).clamp(max=N).to(torch.int32).contiguous()
    return kv_lo, q_hi


def precompute_attn_bounds(doc_start: torch.Tensor, doc_end: torch.Tensor, N: int, window: int, need_bwd: bool):
    """Hoist sliding & full block bounds once per `Inkling2Mini.hidden` call across all 24 logical visits."""
    if not _HAS_TRITON or not (doc_start.is_cuda or _FORCE_TRITON_INTERPRET) or N == 0:
        return None
    idx = torch.arange(N, device=doc_start.device, dtype=torch.int64)
    ds64 = doc_start.long()
    lo_full = ds64
    lo_slide = torch.maximum(ds64, idx - (window - 1))

    nb64 = (N + 63) // 64
    pad64 = nb64 * 64 - N
    full_kv_lo_64 = ((F.pad(lo_full, (0, pad64), value=N).view(nb64, 64).amin(1) // 64) * 64).to(torch.int32).contiguous()
    slide_kv_lo_64 = ((F.pad(lo_slide, (0, pad64), value=N).view(nb64, 64).amin(1) // 64) * 64).to(torch.int32).contiguous()
    if not need_bwd:
        return (slide_kv_lo_64, None, None, full_kv_lo_64, None, None)

    nb32 = (N + 31) // 32
    pad32 = nb32 * 32 - N
    full_kv_lo_32 = ((F.pad(lo_full, (0, pad32), value=N).view(nb32, 32).amin(1) // 64) * 64).to(torch.int32).contiguous()
    slide_kv_lo_32 = ((F.pad(lo_slide, (0, pad32), value=N).view(nb32, 32).amin(1) // 64) * 64).to(torch.int32).contiguous()

    de64 = doc_end.long()
    hi_full = de64
    hi_slide = torch.minimum(de64, idx + window)
    full_q_hi_64 = F.pad(hi_full, (0, pad64), value=0).view(nb64, 64).amax(1).clamp(max=N).to(torch.int32).contiguous()
    slide_q_hi_64 = F.pad(hi_slide, (0, pad64), value=0).view(nb64, 64).amax(1).clamp(max=N).to(torch.int32).contiguous()
    return (slide_kv_lo_64, slide_kv_lo_32, slide_q_hi_64, full_kv_lo_64, full_kv_lo_32, full_q_hi_64)


if _HAS_TRITON:
    @triton.jit
    def _bwd_prelude_kernel(
        DO_ptr, OUT_ptr, SINK_ptr, LSE_ptr, DELTA_ptr, DSINK_ptr,
        rows,
        HD: tl.constexpr,
        BR: tl.constexpr,
        BD: tl.constexpr,
    ):
        """`sr-56/inkling-sink-prelude@cf5b611b`: single-pass `delta = sum(do * out)` and `dsinks = -exp(s - lse) * delta`."""
        r = tl.program_id(0) * BR + tl.arange(0, BR)
        d = tl.arange(0, BD)
        off = r[:, None].to(tl.int64) * HD + d[None, :]
        mask = (r[:, None] < rows) & (d[None, :] < HD)
        g = tl.load(DO_ptr + off, mask=mask, other=0.0).to(tl.float32)
        o = tl.load(OUT_ptr + off, mask=mask, other=0.0).to(tl.float32)
        delta = tl.sum(g * o, axis=1)
        s = tl.load(SINK_ptr + r, mask=r < rows, other=0.0).to(tl.float32)
        lse = tl.load(LSE_ptr + r, mask=r < rows, other=0.0).to(tl.float32)
        tl.store(DELTA_ptr + r, delta, mask=r < rows)
        tl.store(DSINK_ptr + r, -tl.exp(s - lse) * delta, mask=r < rows)

    @triton.jit
    def _tile_bias(
        r, P_ptr, m0, n0,
        REL: tl.constexpr, DR: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
    ):
        """`sr-72/d-inkling-attn@46e506c8`: compute in-tile `[BM, BN]` relative lag bias without `[N, H, REL]` HBM."""
        base = m0 - n0 - (BN - 1)
        lag = base + tl.arange(0, LAGW)
        pm = (lag >= 0) & (lag < REL)
        offs_c = tl.arange(0, DR)
        pseg = tl.load(P_ptr + lag[None, :] * DR + offs_c[:, None], mask=pm[None, :], other=0.0)
        t = tl.dot(r, pseg.to(r.dtype))
        idx = tl.arange(0, BM)[:, None] - tl.arange(0, BN)[None, :] + (BN - 1)
        return tl.gather(t, idx, axis=1), pseg, pm

    @triton.jit
    def _fused_fwd_kernel(
        Q, K, V, R, P, SINK, DS, KVLO, OUT, LSE,
        sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kvh = pid_h // GQA
        m0 = pid_m * BM
        offs_m = m0 + tl.arange(0, BM)
        offs_d = tl.arange(0, HD)
        mask_m = offs_m < N
        ds_m = tl.load(DS + offs_m, mask=mask_m, other=N)
        q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        r = tl.load(
            R + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + tl.arange(0, DR)[None, :],
            mask=mask_m[:, None], other=0.0,
        )
        m_i = tl.load(SINK + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0).to(tl.float32)
        l_i = tl.full([BM], 1.0, dtype=tl.float32)
        acc = tl.zeros([BM, HD], dtype=tl.float32)
        lo = tl.load(KVLO + pid_m)
        hi = tl.minimum(N, m0 + BM)
        for n0 in range(lo, hi, BN):
            offs_n = n0 + tl.arange(0, BN)
            mask_n = offs_n < hi
            k = tl.load(K + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(V + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            if n0 + BN > m0 - REL + 1:
                bias, _, _ = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                qk = qk + tl.where(dist < REL, bias, 0.0)
            qk = tl.where(valid, qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            alpha = tl.exp(m_i - m_ij)
            p = tl.exp(qk - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_ij
        tl.store(
            OUT + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :],
            (acc / l_i[:, None]).to(q.dtype), mask=mask_m[:, None],
        )
        tl.store(LSE + offs_m.to(tl.int64) * ssn + pid_h, m_i + tl.log(l_i), mask=mask_m)

    @triton.jit
    def _fused_bwd_dq_kernel(
        Q, K, V, R, P, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
        sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale, n_slots,
        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kvh = pid_h // GQA
        m0 = pid_m * BM
        offs_m = m0 + tl.arange(0, BM)
        offs_d = tl.arange(0, HD)
        offs_c = tl.arange(0, DR)
        mask_m = offs_m < N
        ds_m = tl.load(DS + offs_m, mask=mask_m, other=N)
        q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        do = tl.load(DO + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + offs_c[None, :], mask=mask_m[:, None], other=0.0)
        lse = tl.load(LSE + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0)
        delta = tl.load(DELTA + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0)
        dq = tl.zeros([BM, HD], dtype=tl.float32)
        dr = tl.zeros([BM, DR], dtype=tl.float32)
        inv = tl.arange(0, BM)[:, None] + (BN - 1) - tl.arange(0, LAGW)[None, :]
        inv_ok = (inv >= 0) & (inv < BN)
        inv_c = tl.minimum(tl.maximum(inv, 0), BN - 1)
        slot = (pid_m * tl.num_programs(1) + pid_h) % n_slots
        lo = tl.load(KVLO + pid_m)
        hi = tl.minimum(N, m0 + BM)
        for n0 in range(lo, hi, BN):
            offs_n = n0 + tl.arange(0, BN)
            mask_n = offs_n < hi
            k = tl.load(K + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(V + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            dp = tl.dot(do, tl.trans(v))
            if n0 + BN > m0 - REL + 1:
                bias, pseg, pm = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                qk = qk + tl.where(dist < REL, bias, 0.0)
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                ds = p * (dp - delta[:, None])
                dq += tl.dot(ds.to(k.dtype), k)
                dsb = tl.where(dist < REL, ds, 0.0)
                dt = tl.where(inv_ok & pm[None, :], tl.gather(dsb, inv_c, axis=1), 0.0)
                dtc = dt.to(r.dtype)
                dr += tl.dot(dtc, tl.trans(pseg.to(r.dtype)))
                dpseg = tl.dot(tl.trans(r), dtc)
                lag = m0 - n0 - (BN - 1) + tl.arange(0, LAGW)
                tl.atomic_add(DPS + slot * (REL * DR) + lag[None, :] * DR + offs_c[:, None], dpseg, mask=pm[None, :])
            else:
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                ds = p * (dp - delta[:, None])
                dq += tl.dot(ds.to(k.dtype), k)
        tl.store(
            DQ + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :],
            (dq * sm_scale).to(q.dtype), mask=mask_m[:, None],
        )
        tl.store(
            DR_OUT + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + offs_c[None, :],
            dr.to(r.dtype), mask=mask_m[:, None],
        )

    @triton.jit
    def _fused_bwd_dkv_kernel(
        Q, K, V, R, P, DO, LSE, DELTA, DE, QHI, DK, DV,
        sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_kv = tl.program_id(1)
        n0 = pid_n * BN
        offs_n = n0 + tl.arange(0, BN)
        offs_d = tl.arange(0, HD)
        offs_c = tl.arange(0, DR)
        mask_n = offs_n < N
        de_n = tl.load(DE + offs_n, mask=mask_n, other=0)
        k = tl.load(K + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        v = tl.load(V + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        dk = tl.zeros([BN, HD], dtype=tl.float32)
        dv = tl.zeros([BN, HD], dtype=tl.float32)
        lo = (n0 // BM) * BM
        hi = tl.load(QHI + pid_n)
        for m0 in range(lo, hi, BM):
            offs_m = m0 + tl.arange(0, BM)
            mask_m = offs_m < hi
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_m[:, None] < de_n[None, :]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            band = n0 + BN > m0 - REL + 1
            for g in range(0, GQA):  # rolled GQA loop avoids sm_90 register spills
                h = pid_kv * GQA + g
                q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
                do = tl.load(DO + offs_m[:, None].to(tl.int64) * sqn + h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
                lse = tl.load(LSE + offs_m.to(tl.int64) * ssn + h, mask=mask_m, other=0.0)
                delta = tl.load(DELTA + offs_m.to(tl.int64) * ssn + h, mask=mask_m, other=0.0)
                qk = tl.dot(q, tl.trans(k)) * sm_scale
                if band:
                    r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + h * srh + offs_c[None, :], mask=mask_m[:, None], other=0.0)
                    bias, _, _ = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                    qk = qk + tl.where(dist < REL, bias, 0.0)
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta[:, None])
                dv += tl.dot(tl.trans(p.to(do.dtype)), do)
                dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
        tl.store(
            DK + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :],
            (dk * sm_scale).to(k.dtype), mask=mask_n[:, None],
        )
        tl.store(DV + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], dv.to(v.dtype), mask=mask_n[:, None])

    @triton.jit
    def _inkling_attn_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, REL_ptr, SINKS_ptr,
        DOC_START_ptr,
        OUT_ptr, LSE_ptr,
        stride_qn, stride_qh,
        stride_kn, stride_kh,
        stride_rn, stride_rh,
        stride_sn,
        N,
        sm_scale,
        H: tl.constexpr,
        GQA_GROUPS: tl.constexpr,
        HD: tl.constexpr,
        REL_EXTENT: tl.constexpr,
        WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kv_h = pid_h // GQA_GROUPS

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HD)
        mask_m = offs_m < N

        ds_m = tl.load(DOC_START_ptr + offs_m, mask=mask_m, other=N)
        if IS_SLIDING:
            row_min = tl.where(mask_m, tl.maximum(ds_m, offs_m - (WINDOW - 1)), N)
            kv_start_tok = tl.min(row_min, axis=0)
        else:
            kv_start_tok = tl.min(ds_m, axis=0)
        kv_end_tok = tl.minimum(N, (pid_m + 1) * BLOCK_M)
        n_block_start = (kv_start_tok // BLOCK_N) * BLOCK_N

        q_ptrs = Q_ptr + offs_m[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + offs_d[None, :]
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

        s_ptrs = SINKS_ptr + offs_m.to(tl.int64) * stride_sn + pid_h
        m_i = tl.load(s_ptrs, mask=mask_m, other=0.0).to(tl.float32)
        l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HD], dtype=tl.float32)

        q_min_idx = pid_m * BLOCK_M
        for start_n in range(n_block_start, kv_end_tok, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < kv_end_tok

            k_ptrs = K_ptr + offs_n[:, None].to(tl.int64) * stride_kn + kv_h * stride_kh + offs_d[None, :]
            v_ptrs = V_ptr + offs_n[:, None].to(tl.int64) * stride_kn + kv_h * stride_kh + offs_d[None, :]
            k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)

            if start_n + BLOCK_N > q_min_idx - REL_EXTENT + 1:
                in_rel = valid & (dist < REL_EXTENT)
                d_clamp = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                r_ptrs = REL_ptr + offs_m[:, None].to(tl.int64) * stride_rn + pid_h * stride_rh + d_clamp
                rel_b = tl.load(r_ptrs, mask=in_rel, other=0.0).to(tl.float32)
                qk = qk + rel_b

            qk = tl.where(valid, qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            alpha = tl.exp(m_i - m_ij)
            p = tl.exp(qk - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_ij

        lse = m_i + tl.log(l_i)
        out = acc / l_i[:, None]

        out_ptrs = OUT_ptr + offs_m[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + offs_d[None, :]
        lse_ptrs = LSE_ptr + offs_m.to(tl.int64) * stride_sn + pid_h
        tl.store(out_ptrs, out.to(q.dtype), mask=mask_m[:, None])
        tl.store(lse_ptrs, lse, mask=mask_m)

    @triton.jit
    def _inkling_attn_bwd_dq_drel_kernel(
        Q_ptr, K_ptr, V_ptr, REL_ptr, DO_ptr, LSE_ptr, DELTA_ptr,
        DOC_START_ptr,
        DQ_ptr, DREL_ptr,
        stride_qn, stride_qh,
        stride_kn, stride_kh,
        stride_rn, stride_rh,
        stride_sn,
        N,
        sm_scale,
        GQA_GROUPS: tl.constexpr,
        HD: tl.constexpr,
        REL_EXTENT: tl.constexpr,
        WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kv_h = pid_h // GQA_GROUPS

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HD)
        mask_m = offs_m < N

        ds_m = tl.load(DOC_START_ptr + offs_m, mask=mask_m, other=N)
        if IS_SLIDING:
            row_min = tl.where(mask_m, tl.maximum(ds_m, offs_m - (WINDOW - 1)), N)
            kv_start_tok = tl.min(row_min, axis=0)
        else:
            kv_start_tok = tl.min(ds_m, axis=0)
        kv_end_tok = tl.minimum(N, (pid_m + 1) * BLOCK_M)
        n_block_start = (kv_start_tok // BLOCK_N) * BLOCK_N

        q_ptrs = Q_ptr + offs_m[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + offs_d[None, :]
        do_ptrs = DO_ptr + offs_m[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + offs_d[None, :]
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
        do = tl.load(do_ptrs, mask=mask_m[:, None], other=0.0)

        lse_m = tl.load(LSE_ptr + offs_m.to(tl.int64) * stride_sn + pid_h, mask=mask_m, other=0.0)
        delta_m = tl.load(DELTA_ptr + offs_m.to(tl.int64) * stride_sn + pid_h, mask=mask_m, other=0.0)
        dq_acc = tl.zeros([BLOCK_M, HD], dtype=tl.float32)

        q_min_idx = pid_m * BLOCK_M
        for start_n in range(n_block_start, kv_end_tok, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < kv_end_tok

            k_ptrs = K_ptr + offs_n[:, None].to(tl.int64) * stride_kn + kv_h * stride_kh + offs_d[None, :]
            v_ptrs = V_ptr + offs_n[:, None].to(tl.int64) * stride_kn + kv_h * stride_kh + offs_d[None, :]
            k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)

            if start_n + BLOCK_N > q_min_idx - REL_EXTENT + 1:
                in_rel = valid & (dist < REL_EXTENT)
                d_clamp = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                r_ptrs = REL_ptr + offs_m[:, None].to(tl.int64) * stride_rn + pid_h * stride_rh + d_clamp
                rel_b = tl.load(r_ptrs, mask=in_rel, other=0.0).to(tl.float32)
                qk = qk + rel_b
                p = tl.where(valid, tl.exp(qk - lse_m[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta_m[:, None])
                dr_ptrs = DREL_ptr + offs_m[:, None].to(tl.int64) * stride_rn + pid_h * stride_rh + d_clamp
                tl.store(dr_ptrs, ds, mask=in_rel)
                dq_acc += tl.dot(ds.to(k.dtype), k)
            else:
                p = tl.where(valid, tl.exp(qk - lse_m[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta_m[:, None])
                dq_acc += tl.dot(ds.to(k.dtype), k)

        dq_ptrs = DQ_ptr + offs_m[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + offs_d[None, :]
        tl.store(dq_ptrs, (dq_acc * sm_scale).to(q.dtype), mask=mask_m[:, None])

    @triton.jit
    def _inkling_attn_bwd_dkv_kernel(
        Q_ptr, K_ptr, V_ptr, REL_ptr, DO_ptr, LSE_ptr, DELTA_ptr,
        DOC_END_ptr,
        DK_ptr, DV_ptr,
        stride_qn, stride_qh,
        stride_kn, stride_kh,
        stride_rn, stride_rh,
        stride_sn,
        N,
        sm_scale,
        GQA_GROUPS: tl.constexpr,
        HD: tl.constexpr,
        REL_EXTENT: tl.constexpr,
        WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_kv = tl.program_id(1)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HD)
        mask_n = offs_n < N

        de_n = tl.load(DOC_END_ptr + offs_n, mask=mask_n, other=0)
        if IS_SLIDING:
            row_max = tl.where(mask_n, tl.minimum(de_n, offs_n + WINDOW), 0)
            q_end_tok = tl.max(row_max, axis=0)
        else:
            q_end_tok = tl.max(de_n, axis=0)
        q_end_tok = tl.minimum(N, q_end_tok)
        m_block_start = (pid_n * BLOCK_N // BLOCK_M) * BLOCK_M

        k_ptrs = K_ptr + offs_n[:, None].to(tl.int64) * stride_kn + pid_kv * stride_kh + offs_d[None, :]
        v_ptrs = V_ptr + offs_n[:, None].to(tl.int64) * stride_kn + pid_kv * stride_kh + offs_d[None, :]
        k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

        dk_acc = tl.zeros([BLOCK_N, HD], dtype=tl.float32)
        dv_acc = tl.zeros([BLOCK_N, HD], dtype=tl.float32)

        k_max_idx = (pid_n + 1) * BLOCK_N - 1
        for start_m in range(m_block_start, q_end_tok, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < q_end_tok
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_m[:, None] < de_n[None, :]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            has_rel = start_m < k_max_idx + REL_EXTENT

            for g in range(0, GQA_GROUPS):  # rolled GQA loop avoids sm_90 register spills
                h = pid_kv * GQA_GROUPS + g
                q_ptrs = Q_ptr + offs_m[:, None].to(tl.int64) * stride_qn + h * stride_qh + offs_d[None, :]
                do_ptrs = DO_ptr + offs_m[:, None].to(tl.int64) * stride_qn + h * stride_qh + offs_d[None, :]
                q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
                do = tl.load(do_ptrs, mask=mask_m[:, None], other=0.0)
                lse_m = tl.load(LSE_ptr + offs_m.to(tl.int64) * stride_sn + h, mask=mask_m, other=0.0)
                delta_m = tl.load(DELTA_ptr + offs_m.to(tl.int64) * stride_sn + h, mask=mask_m, other=0.0)

                qk = tl.dot(q, tl.trans(k)) * sm_scale
                if has_rel:
                    in_rel = valid & (dist < REL_EXTENT)
                    d_clamp = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                    r_ptrs = REL_ptr + offs_m[:, None].to(tl.int64) * stride_rn + h * stride_rh + d_clamp
                    rel_b = tl.load(r_ptrs, mask=in_rel, other=0.0).to(tl.float32)
                    qk = qk + rel_b

                p = tl.where(valid, tl.exp(qk - lse_m[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta_m[:, None])

                dv_acc += tl.dot(tl.trans(p.to(do.dtype)), do)
                dk_acc += tl.dot(tl.trans(ds.to(q.dtype)), q)

        dk_ptrs = DK_ptr + offs_n[:, None].to(tl.int64) * stride_kn + pid_kv * stride_kh + offs_d[None, :]
        dv_ptrs = DV_ptr + offs_n[:, None].to(tl.int64) * stride_kn + pid_kv * stride_kh + offs_d[None, :]
        tl.store(dk_ptrs, (dk_acc * sm_scale).to(k.dtype), mask=mask_n[:, None])
        tl.store(dv_ptrs, dv_acc.to(v.dtype), mask=mask_n[:, None])


def _run_bwd_prelude(do: torch.Tensor, out: torch.Tensor, sinks_f: torch.Tensor, lse: torch.Tensor):
    N, H, HD = do.shape
    if _HAS_TRITON and (do.is_cuda or _FORCE_TRITON_INTERPRET) and N > 0 and (HD & (HD - 1)) == 0:
        rows = N * H
        delta = torch.empty((N, H), dtype=torch.float32, device=do.device)
        dsinks = torch.empty((N, H), dtype=torch.float32, device=do.device)
        _bwd_prelude_kernel[(triton.cdiv(rows, 16),)](
            do, out, sinks_f, lse, delta, dsinks, rows, HD=HD, BR=16, BD=HD, num_warps=4
        )
        return delta, dsinks
    delta = (do.float() * out.float()).sum(dim=-1).contiguous()
    dsinks = -torch.exp(sinks_f - lse) * delta
    return delta, dsinks


class InklingAttnFused(torch.autograd.Function):
    """`sr-72/d-inkling-attn@46e506c8` + `sr-56/inkling-sink-prelude@cf5b611b` + pre-hoisted `_block_bounds`."""

    FWD_TILE = (64, 64, 8, 2)
    BWD_TILE = (32, 64, 8, 2)
    N_SLOTS = 64

    @staticmethod
    def forward(
        ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end,
        is_sliding: bool, window: int, rel_ext: int,
        kv_lo_fwd=None, kv_lo_bwd=None, q_hi_bwd=None,
    ):
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        r = rel_states.to(q.dtype).contiguous()
        P = rel_proj_w if (rel_proj_w.dtype == torch.float32 and rel_proj_w.is_contiguous()) else rel_proj_w.float().contiguous()
        sinks_f = sinks if (sinks.dtype == torch.float32 and sinks.is_contiguous()) else sinks.float().contiguous()
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        BM, BN, NW, NST = InklingAttnFused.FWD_TILE
        if kv_lo_fwd is None:
            kv_lo_fwd, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
        out = torch.empty_like(q)
        lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
        _fused_fwd_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, sinks_f, doc_start, kv_lo_fwd, out, lse,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
            N, HD ** -0.5,
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
            LAGW=triton.next_power_of_2(BM + BN), num_warps=NW, num_stages=NST,
        )
        if kv_lo_bwd is not None and q_hi_bwd is not None:
            ctx.save_for_backward(q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, kv_lo_bwd, q_hi_bwd)
            ctx.has_bwd_bounds = True
        else:
            ctx.save_for_backward(q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end)
            ctx.has_bwd_bounds = False
        ctx.cfg = (is_sliding, window, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype)
        ctx.tile = InklingAttnFused.BWD_TILE
        return out

    @staticmethod
    def backward(ctx, dout):
        if ctx.has_bwd_bounds:
            q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, kv_lo, q_hi = ctx.saved_tensors
        else:
            q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end = ctx.saved_tensors
            kv_lo = q_hi = None
        is_sliding, window, rel_ext, r_dtype, p_dtype, s_dtype = ctx.cfg
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        BM, BN, NW, NST = ctx.tile
        if kv_lo is None or q_hi is None:
            kv_lo, q_hi = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
        NS = InklingAttnFused.N_SLOTS
        LAGW = triton.next_power_of_2(BM + BN)
        do = dout.to(q.dtype).contiguous()
        delta, dsinks = _run_bwd_prelude(do, out, sinks_f, lse)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        dr = torch.empty_like(r)
        dps = torch.zeros((NS, rel_ext, DR), dtype=torch.float32, device=q.device)
        common = dict(
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
            BM=BM, BN=BN, LAGW=LAGW, num_warps=NW, num_stages=NST,
        )
        _fused_bwd_dq_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, do, lse, delta, doc_start, kv_lo, dq, dr, dps,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            N, HD ** -0.5, NS, **common,
        )
        _fused_bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
            q, k, v, r, P, do, lse, delta, doc_end, q_hi, dk, dv,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            N, HD ** -0.5, **common,
        )
        dP = dps.sum(0).to(p_dtype)
        return dq, dk, dv, dr.to(r_dtype), dP, dsinks.to(s_dtype), None, None, None, None, None, None, None, None


class _InklingTritonAttn(torch.autograd.Function):
    """Rolled-GQA 0-spill fallback Triton attention (`BWD_BM=32, BWD_BN=64, w8`) with `_bwd_prelude_kernel`."""

    @staticmethod
    def forward(ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding: bool, window: int, rel_ext: int):
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        sinks_f = sinks.float().contiguous()
        rel_logits = F.linear(rel_states.to(q.dtype), rel_proj_w.to(q.dtype)).contiguous()

        N, H, HD = q.shape
        KV = k.shape[1]
        gqa_groups = H // KV
        sm_scale = HD ** -0.5

        out = torch.empty_like(q)
        lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
        BLOCK_M, BLOCK_N = 64, 64
        grid = (triton.cdiv(N, BLOCK_M), H)
        _inkling_attn_fwd_kernel[grid](
            q, k, v, rel_logits, sinks_f,
            doc_start,
            out, lse,
            q.stride(0), q.stride(1),
            k.stride(0), k.stride(1),
            rel_logits.stride(0), rel_logits.stride(1),
            sinks_f.stride(0),
            N,
            sm_scale,
            H=H, GQA_GROUPS=gqa_groups, HD=HD,
            REL_EXTENT=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=8, num_stages=2,
        )
        del rel_logits
        ctx.save_for_backward(q, k, v, rel_states, rel_proj_w, sinks_f, out, lse, doc_start, doc_end)
        ctx.is_sliding = is_sliding
        ctx.window = window
        ctx.rel_ext = rel_ext
        ctx.sinks_dtype = sinks.dtype
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, rel_states, rel_proj_w, sinks_f, out, lse, doc_start, doc_end = ctx.saved_tensors
        N, H, HD = q.shape
        KV = k.shape[1]
        gqa_groups = H // KV
        sm_scale = HD ** -0.5
        do = dout.to(q.dtype).contiguous()

        delta, dsinks = _run_bwd_prelude(do, out, sinks_f, lse)

        rel_logits = F.linear(rel_states.to(q.dtype), rel_proj_w.to(q.dtype)).contiguous()
        d_rel_logits = torch.zeros((N, H, ctx.rel_ext), dtype=torch.float32, device=q.device)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)

        BM_BWD, BN_BWD = 32, 64
        _inkling_attn_bwd_dq_drel_kernel[(triton.cdiv(N, BM_BWD), H)](
            q, k, v, rel_logits, do, lse, delta,
            doc_start,
            dq, d_rel_logits,
            q.stride(0), q.stride(1),
            k.stride(0), k.stride(1),
            rel_logits.stride(0), rel_logits.stride(1),
            lse.stride(0),
            N,
            sm_scale,
            GQA_GROUPS=gqa_groups, HD=HD,
            REL_EXTENT=ctx.rel_ext, WINDOW=ctx.window, IS_SLIDING=ctx.is_sliding,
            BLOCK_M=BM_BWD, BLOCK_N=BN_BWD,
            num_warps=8, num_stages=2,
        )
        _inkling_attn_bwd_dkv_kernel[(triton.cdiv(N, BN_BWD), KV)](
            q, k, v, rel_logits, do, lse, delta,
            doc_end,
            dk, dv,
            q.stride(0), q.stride(1),
            k.stride(0), k.stride(1),
            rel_logits.stride(0), rel_logits.stride(1),
            lse.stride(0),
            N,
            sm_scale,
            GQA_GROUPS=gqa_groups, HD=HD,
            REL_EXTENT=ctx.rel_ext, WINDOW=ctx.window, IS_SLIDING=ctx.is_sliding,
            BLOCK_M=BM_BWD, BLOCK_N=BN_BWD,
            num_warps=8, num_stages=2,
        )
        del rel_logits
        d_rel_states = (d_rel_logits @ rel_proj_w.float()).to(rel_states.dtype)
        d_rel_proj_w = torch.einsum("nhd,nhr->dr", d_rel_logits, rel_states.float()).to(rel_proj_w.dtype)
        del d_rel_logits
        return dq, dk, dv, d_rel_states, d_rel_proj_w, dsinks.to(ctx.sinks_dtype), None, None, None, None, None


def _can_use_fused_attn(q: torch.Tensor, rel_states: torch.Tensor) -> bool:
    hd = q.shape[2]
    dr = rel_states.shape[2]
    return (
        _HAS_TRITON
        and (q.is_cuda or _FORCE_TRITON_INTERPRET)
        and q.shape[0] > 0
        and hd >= 16 and (hd & (hd - 1)) == 0
        and dr >= 16 and (dr & (dr - 1)) == 0
    )


def autotune_inkling_attn(device: torch.device, c: dict = CONFIG, rank: int = 0, use_ddp: bool = False) -> dict:
    """`< 0.25s` pre-clock backend warmup: probes SM90 FA3 when `attn_mode == "fa3_rope"` or autotunes Triton rel-bias."""
    attn_mode = str(c.get("attn_mode", "fa3_rope")).lower()
    if attn_mode == "fa3_rope":
        if device.type == "cuda":
            H, KV, hd = int(c["heads"]), int(c["kv_heads"]), int(c["head_dim"])
            _, glob_ok, win_ok = get_fa3_caps(H, KV, hd)
            get_rope_table(int(c.get("seq_len", 32768)), hd, float(c.get("rope_theta_sliding", 10000.0)), device)
            get_rope_table(int(c.get("seq_len", 32768)), hd, float(c.get("rope_theta_full", 500000.0)), device)
            return {"selected": "fa3_rope", "mode": "fa3_rope", "fa3_glob": bool(glob_ok), "fa3_win": bool(win_ok)}
        return {"selected": "fa3_rope", "mode": "fa3_rope", "fa3_glob": False, "fa3_win": False}
    if not _HAS_TRITON or device.type != "cuda":
        return {"selected": dict(_ATTN_BACKEND)}
    H, KV, hd, dr, rel_ext, win = (
        int(c["heads"]), int(c["kv_heads"]), int(c["head_dim"]),
        int(c["d_rel"]), int(c["rel_extent"]), int(c["sliding_window_size"]),
    )
    if hd < 16 or (hd & (hd - 1)) != 0 or dr < 16 or (dr & (dr - 1)) != 0:
        _ATTN_BACKEND["sliding"] = "rolled"
        _ATTN_BACKEND["full"] = "rolled"
        return {"selected": dict(_ATTN_BACKEND)}

    choice = torch.zeros(2, dtype=torch.int32, device=device)  # 0 = fused, 1 = rolled
    timings = {}
    if rank == 0:
        N = 4096
        g = torch.Generator(device=device).manual_seed(20261201)
        q0 = torch.randn((N, H, hd), device=device, dtype=torch.bfloat16, generator=g)
        k0 = torch.randn((N, KV, hd), device=device, dtype=torch.bfloat16, generator=g)
        v0 = torch.randn((N, KV, hd), device=device, dtype=torch.bfloat16, generator=g)
        r0 = torch.randn((N, H, dr), device=device, dtype=torch.bfloat16, generator=g)
        p0 = (torch.randn((rel_ext, dr), device=device, dtype=torch.float32, generator=g) * 0.25)
        s0 = torch.randn((N, H), device=device, dtype=torch.float32, generator=g)
        do0 = torch.randn((N, H, hd), device=device, dtype=torch.bfloat16, generator=g)
        cu = torch.tensor([0, 1536, N], device=device, dtype=torch.int32)
        ds, de, _, _, _, _, _ = build_doc_meta(cu, N, 8192, 0.1)
        ab = precompute_attn_bounds(ds, de, N, win, need_bwd=True)

        for idx_m, (mode_key, is_sl) in enumerate((("sliding", True), ("full", False))):
            kv_f, kv_b, qh_b = (ab[0], ab[1], ab[2]) if is_sl else (ab[3], ab[4], ab[5])

            def _step_fused():
                qi = q0.detach().requires_grad_(True)
                ki = k0.detach().requires_grad_(True)
                vi = v0.detach().requires_grad_(True)
                ri = r0.detach().requires_grad_(True)
                pi = p0.detach().requires_grad_(True)
                si = s0.detach().requires_grad_(True)
                o = InklingAttnFused.apply(qi, ki, vi, ri, pi, si, ds, de, is_sl, win, rel_ext, kv_f, kv_b, qh_b)
                o.backward(do0)
                return o.detach(), qi.grad.detach()

            def _step_rolled():
                qi = q0.detach().requires_grad_(True)
                ki = k0.detach().requires_grad_(True)
                vi = v0.detach().requires_grad_(True)
                ri = r0.detach().requires_grad_(True)
                pi = p0.detach().requires_grad_(True)
                si = s0.detach().requires_grad_(True)
                o = _InklingTritonAttn.apply(qi, ki, vi, ri, pi, si, ds, de, is_sl, win, rel_ext)
                o.backward(do0)
                return o.detach(), qi.grad.detach()

            try:
                of, dqf = _step_fused()
                orol, dqrol = _step_rolled()
                fwd_err = float((of.float() - orol.float()).abs().max().item())
                bwd_err = float((dqf.float() - dqrol.float()).abs().max().item())
                ok_eq = math.isfinite(fwd_err) and math.isfinite(bwd_err) and fwd_err < 0.05 and bwd_err < 0.20
            except Exception:
                ok_eq = False
                fwd_err = bwd_err = float("nan")

            if not ok_eq:
                choice[idx_m] = 1
                timings[mode_key] = {"winner": "rolled", "reason": "fallback_eq", "fwd_err": fwd_err, "bwd_err": bwd_err}
                continue

            for _ in range(2):
                _step_fused()
                _step_rolled()
            torch.cuda.synchronize()

            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(4):
                _step_fused()
            e1.record()
            e1.synchronize()
            ms_fused = e0.elapsed_time(e1) / 4.0

            e0.record()
            for _ in range(4):
                _step_rolled()
            e1.record()
            e1.synchronize()
            ms_rolled = e0.elapsed_time(e1) / 4.0

            use_rol = int(ms_rolled < ms_fused * 0.98)
            choice[idx_m] = use_rol
            timings[mode_key] = {
                "winner": "rolled" if use_rol else "fused",
                "ms_fused": round(ms_fused, 3),
                "ms_rolled": round(ms_rolled, 3),
                "fwd_err": round(fwd_err, 6),
                "bwd_err": round(bwd_err, 6),
            }

    if use_ddp and torch.distributed.is_initialized():
        torch.distributed.broadcast(choice, src=0)
    _ATTN_BACKEND["sliding"] = "rolled" if int(choice[0].item()) == 1 else "fused"
    _ATTN_BACKEND["full"] = "rolled" if int(choice[1].item()) == 1 else "fused"
    timings["selected"] = dict(_ATTN_BACKEND)
    return timings


def inkling_attn_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj_w: torch.Tensor,
    sinks: torch.Tensor,
    cu_seqlens: torch.Tensor,
    is_sliding: bool,
    window: int,
    rel_ext: int,
) -> torch.Tensor:
    """Exact differentiable FP32 PyTorch reference matching `modeling_inkling2_loop.eager_attention_forward`."""
    N, H, hd = q.shape
    if N == 0:
        return q.new_empty((0, H, hd))
    KV = k.shape[1]
    rep = H // KV
    scale = hd ** -0.5
    rel_logits_all = F.linear(rel_states.float(), rel_proj_w.float())
    idx = torch.arange(N, device=q.device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg]
    qs = q.float()
    ks = k.float().repeat_interleave(rep, dim=1)
    vs = v.float().repeat_interleave(rep, dim=1)
    scores = torch.einsum("qhd,khd->hqk", qs, ks) * scale
    dist = idx[:, None] - idx[None, :]
    rl = rel_logits_all.permute(1, 0, 2)
    gather_idx = dist.clamp(0, rel_ext - 1).unsqueeze(0).expand(H, N, N)
    pos_bias = rl.gather(-1, gather_idx).masked_fill((dist < 0) | (dist >= rel_ext), 0.0)
    scores = scores + pos_bias
    invalid = (dist < 0) | (idx[None, :] < doc_start[:, None])
    if is_sliding:
        invalid = invalid | (dist >= window)
    scores = scores.masked_fill(invalid.unsqueeze(0), float("-inf"))
    s_col = sinks.float().transpose(0, 1).unsqueeze(-1)
    probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
    return torch.einsum("hqk,khd->qhd", probs, vs).to(q.dtype)


# ---------------------------------------------------------------------------- Block AttnRes & Cross-Pass Message Gate
def _block_attn_res_impl(normed_blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float):
    """`Inkling2LoopBlockAttentionResidual` over completed block states + unweighted-RMSNormed partial state."""
    p_norm = unweighted_rms_norm_f32(partial, eps)
    D = p_norm.shape[-1]
    scale = D ** -0.5
    states = [*normed_blocks, p_norm]
    if query.ndim == 1:
        qf = query.float() * scale
        scores = torch.stack([(s.float() * qf).sum(dim=-1) for s in states], dim=-1)
        probs = F.softmax(scores, dim=-1)
        out = probs[:, 0:1] * states[0].float()
        for k in range(1, len(states)):
            out = out + probs[:, k:k + 1] * states[k].float()
        return out
    q2 = query.squeeze(1).float() * scale
    scores = torch.stack([F.linear(s.float(), q2) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out + probs[:, :, k:k + 1] * states[k].float().unsqueeze(1)
    return out.unbind(1)


if _HAS_TRITON:
    @triton.jit
    def _ar_col(m, cols, j):
        return tl.sum(tl.where(cols[None, :] == j, m, 0.0), axis=1)

    @triton.jit
    def _ar_pick(T, k):
        base = T[0]
        for j in tl.static_range(1, len(T)):
            base = tl.where(k == j, T[j], base)
        return base

    @triton.jit
    def _ar_fwd_kernel(
        S, P, Qw, Out, Rstd, Probs,
        N, eps, scale,
        D: tl.constexpr, NB: tl.constexpr, NQ: tl.constexpr, KP: tl.constexpr, W: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        """`sr-71/d-inkling-attnres@7dc896e`: single-pass Block Attention Residual forward."""
        pid = tl.program_id(0)
        rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < N
        rbase = rows.to(tl.int64) * D
        cw = tl.arange(0, W)

        sc = tl.zeros([BLOCK_N, W], tl.float32)
        ss = tl.zeros([BLOCK_N], tl.float32)
        for d0 in range(0, D, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            cmask = cols < D
            x = tl.load(P + rbase[:, None] + cols[None, :], mask=rmask[:, None] & cmask[None, :], other=0.0).to(tl.float32)
            ss += tl.sum(x * x, axis=1)
            for q in tl.static_range(NQ):
                qv = tl.load(Qw + q * D + cols, mask=cmask, other=0.0).to(tl.float32)
                sc += tl.where(cw[None, :] == q * KP + NB, tl.sum(x * qv[None, :], axis=1)[:, None], 0.0)
        r = tl.rsqrt(ss / D + eps)
        sc = sc * r[:, None]
        for k in range(NB):
            sk = _ar_pick(S, k)
            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                cmask = cols < D
                x = tl.load(sk + rbase[:, None] + cols[None, :], mask=rmask[:, None] & cmask[None, :], other=0.0).to(tl.float32)
                for q in tl.static_range(NQ):
                    qv = tl.load(Qw + q * D + cols, mask=cmask, other=0.0).to(tl.float32)
                    sc += tl.where(cw[None, :] == q * KP + k, tl.sum(x * qv[None, :], axis=1)[:, None], 0.0)
        kcol = cw % KP
        valid = (kcol <= NB) & (cw < NQ * KP)
        sc = tl.where(valid[None, :], sc * scale, float("-inf"))
        pr = tl.zeros([BLOCK_N, W], tl.float32)
        for q in tl.static_range(NQ):
            seg = (cw >= q * KP) & (cw < q * KP + KP)
            mx = tl.max(tl.where(seg[None, :], sc, float("-inf")), axis=1)
            e = tl.where(seg[None, :], tl.exp(sc - mx[:, None]), 0.0)
            pr += e / tl.sum(e, axis=1)[:, None]
        tl.store(Rstd + rows, r, mask=rmask)
        tl.store(Probs + rows.to(tl.int64)[:, None] * W + cw[None, :], pr, mask=rmask[:, None])

        for d0 in range(0, D, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            cmask = cols < D
            m2 = rmask[:, None] & cmask[None, :]
            x = tl.load(P + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32) * r[:, None]
            acc0 = _ar_col(pr, cw, NB)[:, None] * x
            if NQ > 1:
                acc1 = _ar_col(pr, cw, KP + NB)[:, None] * x
                acc2 = _ar_col(pr, cw, 2 * KP + NB)[:, None] * x
            for k in range(NB):
                x = tl.load(_ar_pick(S, k) + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                acc0 += _ar_col(pr, cw, k)[:, None] * x
                if NQ > 1:
                    acc1 += _ar_col(pr, cw, KP + k)[:, None] * x
                    acc2 += _ar_col(pr, cw, 2 * KP + k)[:, None] * x
            optr = Out + rbase[:, None] + cols[None, :]
            tl.store(optr, acc0, mask=m2)
            if NQ > 1:
                tl.store(optr + N * D, acc1, mask=m2)
                tl.store(optr + 2 * N * D, acc2, mask=m2)

    @triton.jit
    def _ar_bwd_kernel(
        S, P, Qw, G, Rstd, Probs, dS, dP, dQpart,
        N, scale,
        D: tl.constexpr, NB: tl.constexpr, NQ: tl.constexpr, KP: tl.constexpr, W: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, TILES: tl.constexpr,
    ):
        """`sr-71/d-inkling-attnres@7dc896e`: deterministic atomic-free Block Attention Residual backward."""
        pid = tl.program_id(0)
        cw = tl.arange(0, W)
        kcol = cw % KP
        for tile in range(TILES):
            rows = (pid * TILES + tile) * BLOCK_N + tl.arange(0, BLOCK_N)
            rmask = rows < N
            rbase = rows.to(tl.int64) * D

            r = tl.load(Rstd + rows, mask=rmask, other=0.0)
            pr = tl.load(Probs + rows.to(tl.int64)[:, None] * W + cw[None, :], mask=rmask[:, None], other=0.0)

            dp = tl.zeros([BLOCK_N, W], tl.float32)
            sp = tl.zeros([BLOCK_N, W], tl.float32)
            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                cmask = cols < D
                m2 = rmask[:, None] & cmask[None, :]
                gptr = G + rbase[:, None] + cols[None, :]
                g0 = tl.load(gptr, mask=m2, other=0.0).to(tl.float32)
                if NQ > 1:
                    g1 = tl.load(gptr + N * D, mask=m2, other=0.0).to(tl.float32)
                    g2 = tl.load(gptr + 2 * N * D, mask=m2, other=0.0).to(tl.float32)
                x = tl.load(P + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32) * r[:, None]
                for q in tl.static_range(NQ):
                    qv = tl.load(Qw + q * D + cols, mask=cmask, other=0.0).to(tl.float32)
                    sp += tl.where(cw[None, :] == q * KP + NB, tl.sum(x * qv[None, :], axis=1)[:, None], 0.0)
                dp += tl.where(cw[None, :] == NB, tl.sum(g0 * x, axis=1)[:, None], 0.0)
                if NQ > 1:
                    dp += tl.where(cw[None, :] == KP + NB, tl.sum(g1 * x, axis=1)[:, None], 0.0)
                    dp += tl.where(cw[None, :] == 2 * KP + NB, tl.sum(g2 * x, axis=1)[:, None], 0.0)
                for k in range(NB):
                    x = tl.load(_ar_pick(S, k) + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                    dp += tl.where(cw[None, :] == k, tl.sum(g0 * x, axis=1)[:, None], 0.0)
                    if NQ > 1:
                        dp += tl.where(cw[None, :] == KP + k, tl.sum(g1 * x, axis=1)[:, None], 0.0)
                        dp += tl.where(cw[None, :] == 2 * KP + k, tl.sum(g2 * x, axis=1)[:, None], 0.0)

            t = tl.zeros([BLOCK_N, W], tl.float32)
            for q in tl.static_range(NQ):
                seg = (cw >= q * KP) & (cw < q * KP + KP)
                tq = tl.sum(tl.where(seg[None, :], pr * dp, 0.0), axis=1)
                t += tl.where(seg[None, :], tq[:, None], 0.0)
            ds = pr * (dp - t)
            c = tl.sum(tl.where(kcol[None, :] == NB, pr * dp + ds * sp * scale, 0.0), axis=1) / D

            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                cmask = cols < D
                m2 = rmask[:, None] & cmask[None, :]
                gptr = G + rbase[:, None] + cols[None, :]
                g0 = tl.load(gptr, mask=m2, other=0.0).to(tl.float32)
                q0 = tl.load(Qw + cols, mask=cmask, other=0.0).to(tl.float32) * scale
                if NQ > 1:
                    g1 = tl.load(gptr + N * D, mask=m2, other=0.0).to(tl.float32)
                    g2 = tl.load(gptr + 2 * N * D, mask=m2, other=0.0).to(tl.float32)
                    q1 = tl.load(Qw + D + cols, mask=cmask, other=0.0).to(tl.float32) * scale
                    q2 = tl.load(Qw + 2 * D + cols, mask=cmask, other=0.0).to(tl.float32) * scale
                x = tl.load(P + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32) * r[:, None]
                ds0 = _ar_col(ds, cw, NB)
                dx = _ar_col(pr, cw, NB)[:, None] * g0 + ds0[:, None] * q0[None, :]
                dq0 = tl.sum(ds0[:, None] * x, axis=0)
                if NQ > 1:
                    ds1 = _ar_col(ds, cw, KP + NB)
                    ds2 = _ar_col(ds, cw, 2 * KP + NB)
                    dx += _ar_col(pr, cw, KP + NB)[:, None] * g1 + ds1[:, None] * q1[None, :]
                    dx += _ar_col(pr, cw, 2 * KP + NB)[:, None] * g2 + ds2[:, None] * q2[None, :]
                    dq1 = tl.sum(ds1[:, None] * x, axis=0)
                    dq2 = tl.sum(ds2[:, None] * x, axis=0)
                dx = r[:, None] * (dx - x * c[:, None])
                tl.store(dP + rbase[:, None] + cols[None, :], dx.to(dP.dtype.element_ty), mask=m2)
                for k in range(NB):
                    x = tl.load(_ar_pick(S, k) + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                    ds0 = _ar_col(ds, cw, k)
                    dx = _ar_col(pr, cw, k)[:, None] * g0 + ds0[:, None] * q0[None, :]
                    dq0 += tl.sum(ds0[:, None] * x, axis=0)
                    if NQ > 1:
                        ds1 = _ar_col(ds, cw, KP + k)
                        ds2 = _ar_col(ds, cw, 2 * KP + k)
                        dx += _ar_col(pr, cw, KP + k)[:, None] * g1 + ds1[:, None] * q1[None, :]
                        dx += _ar_col(pr, cw, 2 * KP + k)[:, None] * g2 + ds2[:, None] * q2[None, :]
                        dq1 += tl.sum(ds1[:, None] * x, axis=0)
                        dq2 += tl.sum(ds2[:, None] * x, axis=0)
                    dsk = _ar_pick(dS, k)
                    tl.store(dsk + rbase[:, None] + cols[None, :], dx.to(dsk.dtype.element_ty), mask=m2)
                dqptr = dQpart + pid * NQ * D + cols
                dq0 += tl.load(dqptr, mask=cmask & (tile > 0), other=0.0)
                tl.store(dqptr, dq0, mask=cmask)
                if NQ > 1:
                    dq1 += tl.load(dqptr + D, mask=cmask & (tile > 0), other=0.0)
                    dq2 += tl.load(dqptr + 2 * D, mask=cmask & (tile > 0), other=0.0)
                    tl.store(dqptr + D, dq1, mask=cmask)
                    tl.store(dqptr + 2 * D, dq2, mask=cmask)


class _BlockAttnRes(torch.autograd.Function):
    FWD_CFG = (8, 64, 4)
    BWD_CFG = (8, 64, 4)
    BWD_TILES = 16

    @staticmethod
    def forward(ctx, query, partial, eps: float, *blocks):
        nq = 1 if query.ndim == 1 else query.shape[0]
        D = partial.shape[-1]
        N = partial.numel() // D
        partial_c = partial.contiguous()
        blocks_c = tuple(b.contiguous() for b in blocks)
        qw = query.float().reshape(nq, D).contiguous()
        nb = len(blocks_c)
        kp = max(2, triton.next_power_of_2(nb + 1))
        w = triton.next_power_of_2(nq * kp)
        out = torch.empty((nq, N, D), device=partial.device, dtype=torch.float32)
        rstd = torch.empty((N,), device=partial.device, dtype=torch.float32)
        probs = torch.empty((N, w), device=partial.device, dtype=torch.float32)
        bn, bd, nw = _BlockAttnRes.FWD_CFG
        scale = D ** -0.5
        _ar_fwd_kernel[(triton.cdiv(N, bn),)](
            blocks_c or (partial_c,), partial_c, qw, out, rstd, probs, N, eps, scale,
            D=D, NB=nb, NQ=nq, KP=kp, W=w, BLOCK_N=bn, BLOCK_D=bd, num_warps=nw,
        )
        ctx.save_for_backward(qw, partial_c, rstd, probs, *blocks_c)
        ctx.meta = (nq, kp, w, N, D, scale, query.shape, query.dtype)
        return out

    @staticmethod
    def backward(ctx, gout):
        qw, partial, rstd, probs, *blocks = ctx.saved_tensors
        nq, kp, w, N, D, scale, qshape, qdtype = ctx.meta
        g = gout.contiguous()
        bn, bd, nw = _BlockAttnRes.BWD_CFG
        grid = triton.cdiv(N, bn * _BlockAttnRes.BWD_TILES)
        d_blocks = tuple(torch.empty_like(b) for b in blocks)
        d_partial = torch.empty_like(partial)
        dq_part = torch.empty((grid, nq, D), device=partial.device, dtype=torch.float32)
        _ar_bwd_kernel[(grid,)](
            tuple(blocks) or (partial,), partial, qw, g, rstd, probs, d_blocks or (d_partial,), d_partial, dq_part,
            N, scale, D=D, NB=len(blocks), NQ=nq, KP=kp, W=w, BLOCK_N=bn, BLOCK_D=bd,
            TILES=_BlockAttnRes.BWD_TILES, num_warps=nw,
        )
        dq = (dq_part.sum(0) * scale).reshape(qshape).to(qdtype)
        return (dq, d_partial, None, *d_blocks)


def block_attn_res(normed_blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float):
    """Fused SM90 Triton `_BlockAttnRes` (`sr-71/d-inkling-attnres@7dc896e`) with exact CPU/fallback guard."""
    nq = 1 if query.ndim == 1 else (query.shape[0] if query.ndim == 3 and query.shape[1] == 1 else -1)
    if (
        not _HAS_TRITON
        or not (partial.is_cuda or _FORCE_TRITON_INTERPRET)
        or not normed_blocks
        or len(normed_blocks) > 8
        or partial.numel() == 0
        or nq not in (1, 3)
        or len({b.dtype for b in normed_blocks}) > 1
    ):
        return _block_attn_res_impl(normed_blocks, partial, query, eps)
    out = _BlockAttnRes.apply(query, partial, eps, *normed_blocks)
    if query.ndim == 1:
        return out[0]
    return out.unbind(0)


def message_attn_res_all(prev_normed_blocks: list[torch.Tensor], prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    """`Inkling2LoopMessageAttentionResidual` across all loop layers for one pass via single `[N, LQ, K] @ [N, K, D]` bmm."""
    p_norm = unweighted_rms_norm_f32(prev_hidden, eps)
    stack_states = torch.stack([*(s.float() for s in prev_normed_blocks), p_norm], dim=1)
    D = p_norm.shape[-1]
    L_loop, Q_num, _ = queries.shape
    qf = queries.float().reshape(L_loop * Q_num, D) * (D ** -0.5)
    scores = torch.matmul(stack_states, qf.t()).transpose(1, 2)
    probs = F.softmax(scores, dim=-1)
    out = torch.bmm(probs, stack_states).to(torch.bfloat16)
    return out.permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    hf, mf = h.float(), m.float()
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(torch.bfloat16)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(torch.bfloat16)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(torch.bfloat16)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


class MessageGate(nn.Module):
    """`Inkling2LoopMessageGate`: `(1 - tanh(W_forget(g))) * h + tanh(W_msg(g)) * m` with rank-`gate_rank` bottleneck."""

    def __init__(self, hidden: int, gate_rank: int, eps: float):
        super().__init__()
        self.eps = eps
        self.down_proj = nn.Linear(2 * hidden, gate_rank, bias=False)
        self.forget_gate_proj = nn.Linear(gate_rank, hidden, bias=False)
        self.message_gate_proj = nn.Linear(gate_rank, hidden, bias=False)

    def forward(self, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return _MSG_GATE(
            h, m, self.down_proj.weight, self.forget_gate_proj.weight, self.message_gate_proj.weight, self.eps
        )


# ------------------------------------------------------------------------------------------ Sublayer Kernels & CoreMoE
def _sliding_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_sconv_w: torch.Tensor,
    wv: torch.Tensor,
    v_sconv_w: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    q_raw = F.linear(q_in, wq.to(torch.bfloat16)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(torch.bfloat16))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(torch.bfloat16))
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    sinks = F.linear(q_in, wsink.to(torch.bfloat16)).float()
    rel_raw = F.linear(q_in, wrel.to(torch.bfloat16)).view(N, H, d_rel)
    rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks


def _full_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_static_w: torch.Tensor,
    k_wproj: torch.Tensor,
    wv: torch.Tensor,
    v_static_w: torch.Tensor,
    v_wproj: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    log_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(torch.bfloat16)).view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(q_in.dtype)

    k_raw = F.linear(k_in, wk.to(torch.bfloat16))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(torch.bfloat16))
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    sinks = F.linear(q_in, wsink.to(torch.bfloat16)).float()
    rel_raw = F.linear(q_in, wrel.to(torch.bfloat16)).view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(q_in.dtype)
    return q, k, v, rel_states, sinks


def _attn_out_and_sconv(
    attn_out: torch.Tensor,
    q_in: torch.Tensor,
    wo_gate: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
):
    N = q_in.shape[0]
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(torch.bfloat16)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(q_in.dtype)
    proj = F.linear(gated, wo.to(torch.bfloat16))
    return static_sconv(proj, pa_sconv_w, same1, same2, same3).float()


def _mlp_and_sconv(
    mlp_in_f32: torch.Tensor,
    ln_w: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    eps: float,
):
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(torch.bfloat16)
    gate = F.linear(h, wg.to(torch.bfloat16)).float()
    up = F.linear(h, wu.to(torch.bfloat16)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(torch.bfloat16)
    out = F.linear(act, wd.to(torch.bfloat16))
    return static_sconv(out, pm_sconv_w, same1, same2, same3).float()


def _apply_atom_bridge_qk(
    q_raw: torch.Tensor,
    k_conv: torch.Tensor,
    atom_pack: torch.Tensor | None,
    atom_q_vp: torch.Tensor | None,
    atom_k_vp: torch.Tensor | None,
    H: int,
    KV: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if atom_pack is None or atom_q_vp is None or atom_k_vp is None:
        return q_raw, k_conv
    N = q_raw.shape[0]
    G = H // KV
    a0, a_m1, b0, b_m1, b_m2 = atom_pack.float().unbind(0)
    aq = atom_q_vp.float().view(1, KV, G, 3, 1)
    dq_a = (aq[..., 0, :] * a0.unsqueeze(2)).reshape(N, H, 16)
    dq_b = (aq[..., 1, :] * b_m1.unsqueeze(2) + aq[..., 2, :] * b0.unsqueeze(2)).reshape(N, H, 16)
    q_out = torch.cat(
        (
            q_raw[..., :32],
            (q_raw[..., 32:48].float() + dq_a).to(q_raw.dtype),
            (q_raw[..., 48:64].float() + dq_b).to(q_raw.dtype),
        ),
        dim=-1,
    )
    ak = atom_k_vp.float().view(1, KV, 4, 1)
    dk_a = ak[..., 0, :] * a_m1 + ak[..., 1, :] * a0
    dk_b = ak[..., 2, :] * b_m2 + ak[..., 3, :] * b0
    k_out = torch.cat(
        (
            k_conv[..., :32],
            (k_conv[..., 32:48].float() + dk_a).to(k_conv.dtype),
            (k_conv[..., 48:64].float() + dk_b).to(k_conv.dtype),
        ),
        dim=-1,
    )
    return q_out, k_out


def _sliding_attn_pre_rope(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_sconv_w: torch.Tensor,
    wv: torch.Tensor,
    v_sconv_w: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    ve_tok: torch.Tensor | None,
    ve_gw: torch.Tensor | None,
    ve_gb: torch.Tensor | None,
    atom_pack: torch.Tensor | None,
    atom_q_vp: torch.Tensor | None,
    atom_k_vp: torch.Tensor | None,
    H: int,
    KV: int,
    hd: int,
    qk_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    q_raw = F.linear(q_in, wq.to(torch.bfloat16)).view(N, H, hd)
    k_raw = F.linear(k_in, wk.to(torch.bfloat16))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    q_raw, k_conv = _apply_atom_bridge_qk(q_raw, k_conv, atom_pack, atom_q_vp, atom_k_vp, H, KV)
    q = apply_rope(scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip), cos, sin)
    k = apply_rope(l2_clip(k_conv, qk_clip), cos, sin)

    v_raw = F.linear(v_in, wv.to(torch.bfloat16))
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    vf = unweighted_rms_norm_f32(v_conv, eps)
    if ve_tok is not None and ve_gw is not None and ve_gb is not None:
        g_logits = F.linear(v_in[:, :ve_gw.shape[1]].float(), ve_gw.float()) + ve_gb.float().squeeze(-1)
        ve_gate = 2.0 * torch.sigmoid(g_logits).unsqueeze(-1)
        vf = vf + ve_gate * ve_tok.float()
    v = vf.to(q_in.dtype)
    return q, k, v


def _full_attn_pre_rope(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_static_w: torch.Tensor,
    k_wproj: torch.Tensor,
    wv: torch.Tensor,
    v_static_w: torch.Tensor,
    v_wproj: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    log_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    ve_tok: torch.Tensor | None,
    ve_gw: torch.Tensor | None,
    ve_gb: torch.Tensor | None,
    atom_pack: torch.Tensor | None,
    atom_q_vp: torch.Tensor | None,
    atom_k_vp: torch.Tensor | None,
    H: int,
    KV: int,
    hd: int,
    qk_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(torch.bfloat16)).view(N, H, hd)
    k_raw = F.linear(k_in, wk.to(torch.bfloat16))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    q_raw, k_conv = _apply_atom_bridge_qk(q_raw, k_conv, atom_pack, atom_q_vp, atom_k_vp, H, KV)
    q_clip = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)
    q = (apply_rope(q_clip, cos, sin).float() * ls).to(q_in.dtype)
    k = apply_rope(l2_clip(k_conv, qk_clip), cos, sin)

    v_raw = F.linear(v_in, wv.to(torch.bfloat16))
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    vf = unweighted_rms_norm_f32(v_conv, eps)
    if ve_tok is not None and ve_gw is not None and ve_gb is not None:
        g_logits = F.linear(v_in[:, :ve_gw.shape[1]].float(), ve_gw.float()) + ve_gb.float().squeeze(-1)
        ve_gate = 2.0 * torch.sigmoid(g_logits).unsqueeze(-1)
        vf = vf + ve_gate * ve_tok.float()
    v = vf.to(q_in.dtype)
    return q, k, v


def _softcap_swiglu_chunked(gu_bf16: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    gate, up = gu_bf16.float().chunk(2, dim=-1)
    return (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(torch.bfloat16)


_BLOCK_AR = block_attn_res
_MSG_AR = message_attn_res_all
_MSG_GATE = _msg_gate_fn
_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_SLIDE_PRE_ROPE = _sliding_attn_pre_rope
_FULL_PRE_ROPE = _full_attn_pre_rope
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_SOFTCAP_SWIGLU = _softcap_swiglu_chunked


def compile_blocks(**kw):
    """Compile fixed-shape projection/norm/short-conv/gate/SwiGLU stages; FA3/Triton attn & grouped_mm run directly."""
    global _SLIDE_PRE, _FULL_PRE, _SLIDE_PRE_ROPE, _FULL_PRE_ROPE, _ATTN_POST, _MLP_POST, _MSG_GATE, _SOFTCAP_SWIGLU
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _SLIDE_PRE_ROPE = torch.compile(_sliding_attn_pre_rope, **kw)
    _FULL_PRE_ROPE = torch.compile(_full_attn_pre_rope, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)
    _SOFTCAP_SWIGLU = torch.compile(_softcap_swiglu_chunked, **kw)


def uncompile_blocks():
    """Restore eager sublayer functions before variable-length holdout evaluation."""
    global _SLIDE_PRE, _FULL_PRE, _SLIDE_PRE_ROPE, _FULL_PRE_ROPE, _ATTN_POST, _MLP_POST, _MSG_GATE, _SOFTCAP_SWIGLU
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _SLIDE_PRE_ROPE = _sliding_attn_pre_rope
    _FULL_PRE_ROPE = _full_attn_pre_rope
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MSG_GATE = _msg_gate_fn
    _SOFTCAP_SWIGLU = _softcap_swiglu_chunked


@contextlib.contextmanager
def eager_sublayers():
    """Temporarily run eager sublayers on variable-length eval windows without invalidating compiled hooks."""
    global _SLIDE_PRE, _FULL_PRE, _SLIDE_PRE_ROPE, _FULL_PRE_ROPE, _ATTN_POST, _MLP_POST, _MSG_GATE, _SOFTCAP_SWIGLU
    saved = (_SLIDE_PRE, _FULL_PRE, _SLIDE_PRE_ROPE, _FULL_PRE_ROPE, _ATTN_POST, _MLP_POST, _MSG_GATE, _SOFTCAP_SWIGLU)
    uncompile_blocks()
    try:
        yield
    finally:
        _SLIDE_PRE, _FULL_PRE, _SLIDE_PRE_ROPE, _FULL_PRE_ROPE, _ATTN_POST, _MLP_POST, _MSG_GATE, _SOFTCAP_SWIGLU = saved


class PassConditionedCoreMoE(nn.Module):
    """Shared + Routed Softcapped-SwiGLU MoE with pass-indexed sigmoid top-k routing & aux-loss-free bias.

    - Shared expert: `w_shared_gate_up: [2 * I_s, D]`, `w_shared_down: [D, I_s]` (2-D -> MuonH).
    - Routed experts: `w_routed_gate_up: [E, 2 * I_e, D]`, `w_routed_down: [E, D, I_e]` (3-D stack of 2-D slices -> MuonH).
    - Router: `router_weight: [P, E, D]` (AdamW), `expert_bias: [P, E]` buffer (updated post-step via DDP load counts).
    - Training forward uses native `F.grouped_mm` (`GroupedMmBackward0`); eval forward (`not self.training`) uses
      4096-chunked row-independent exact-zero-masked `F.linear` so `M.logits` has `0.0` ULP cross-row coupling.
    """

    EVAL_CHUNK = 4096

    def __init__(
        self,
        hidden: int,
        shared_inter: int,
        routed_inter: int,
        num_experts: int,
        top_k: int,
        routed_scale: float,
        n_router_passes: int,
        gate_cap: float,
        up_cap: float,
        sconv_router: bool = False,
    ):
        super().__init__()
        assert 1 <= top_k <= num_experts
        self.hidden = int(hidden)
        self.shared_inter = int(shared_inter)
        self.routed_inter = int(routed_inter)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.routed_scale = float(routed_scale)
        self.n_router_passes = max(1, int(n_router_passes))
        self.gate_cap = float(gate_cap)
        self.up_cap = float(up_cap)
        self.active_inter = self.shared_inter + self.top_k * self.routed_inter

        self.w_shared_gate_up = nn.Parameter(torch.empty(2 * self.shared_inter, self.hidden))
        self.w_shared_down = nn.Parameter(torch.empty(self.hidden, self.shared_inter))
        self.w_routed_gate_up = nn.Parameter(torch.empty(self.num_experts, 2 * self.routed_inter, self.hidden))
        self.w_routed_down = nn.Parameter(torch.empty(self.num_experts, self.hidden, self.routed_inter))
        self.router_weight = nn.Parameter(torch.empty(self.n_router_passes, self.num_experts, self.hidden))
        if sconv_router:
            self.router_lag = nn.Parameter(
                torch.zeros(self.n_router_passes, 3, self.num_experts, dtype=torch.float32)
            )
        else:
            self.register_parameter("router_lag", None)
        self.register_buffer(
            "expert_bias",
            torch.zeros(self.n_router_passes, self.num_experts, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "_expert_ids",
            torch.arange(self.num_experts, dtype=torch.long).unsqueeze(0),
            persistent=False,
        )
        self._last_counts: list[torch.Tensor | None] = [None] * self.n_router_passes
        self._eval_w_gu_cat: torch.Tensor | None = None
        self._eval_w_dn_cat: torch.Tensor | None = None

    def reset_last_counts(self):
        for i in range(self.n_router_passes):
            self._last_counts[i] = None

    def forward(
        self,
        mlp_in_f32: torch.Tensor,
        ln_w: torch.Tensor,
        pm_sconv_w: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        pass_idx: int,
        eps: float,
    ) -> torch.Tensor:
        h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(torch.bfloat16)
        N, D = h.shape
        E, K, I_e = self.num_experts, self.top_k, self.routed_inter

        # 1. Always-active shared expert
        gu_s = F.linear(h, self.w_shared_gate_up.to(torch.bfloat16))
        act_s = _SOFTCAP_SWIGLU(gu_s, self.gate_cap, self.up_cap)
        out_shared = F.linear(act_s, self.w_shared_down.to(torch.bfloat16))

        if N == 0:
            return static_sconv(out_shared, pm_sconv_w, same1, same2, same3).float()

        # 2. Pass-conditioned sigmoid top-k routing with causal 3-lag phrase filter & aux-loss-free bias
        p_idx = min(max(int(pass_idx), 0), self.n_router_passes - 1)
        rw = self.router_weight[p_idx]
        rb = self.expert_bias[p_idx]
        z_raw = F.linear(h.float(), rw.float())                                      # [N, E] fp32
        if self.router_lag is not None:
            rl = self.router_lag[p_idx].float()                                      # [3, E] fp32
            z = z_raw
            if N > 1:
                z = z + F.pad(z_raw[:-1] * same1, (0, 0, 1, 0)) * rl[0]
            if N > 2:
                z = z + F.pad(z_raw[:-2] * same2, (0, 0, 2, 0)) * rl[1]
            if N > 3:
                z = z + F.pad(z_raw[:-3] * same3, (0, 0, 3, 0)) * rl[2]
        else:
            z = z_raw
        scores = torch.sigmoid(z)                                                    # [N, E] fp32
        _, top_idx = torch.topk(scores + rb.unsqueeze(0), k=K, dim=-1)               # [N, K] int64
        top_raw = scores.gather(1, top_idx)                                          # [N, K] fp32
        top_w = (top_raw / (top_raw.sum(dim=-1, keepdim=True) + 1e-20)) * self.routed_scale

        if self.training and h.is_cuda:
            flat_idx = top_idx.reshape(-1)                                           # [N * K]
            counts_i32 = (flat_idx.unsqueeze(-1) == self._expert_ids).sum(dim=0, dtype=torch.int32)
            if torch.is_grad_enabled():
                self._last_counts[p_idx] = counts_i32.detach().to(torch.float32)
            offs = counts_i32.cumsum(dim=0, dtype=torch.int32)
            perm = torch.argsort(flat_idx, stable=True)
            perm_h = h.index_select(0, perm // K).contiguous()                       # [N * K, D] bf16

            w_gu_t = self.w_routed_gate_up.to(torch.bfloat16).transpose(-2, -1)      # [E, D, 2 * I_e]
            w_dn_t = self.w_routed_down.to(torch.bfloat16).transpose(-2, -1)         # [E, I_e, D]
            gu_r = F.grouped_mm(perm_h, w_gu_t, offs=offs)                           # [N * K, 2 * I_e] bf16
            act_r = _SOFTCAP_SWIGLU(gu_r, self.gate_cap, self.up_cap).contiguous()   # [N * K, I_e] bf16
            down_perm = F.grouped_mm(act_r, w_dn_t, offs=offs)                       # [N * K, D] bf16

            inv_perm = torch.empty_like(perm)
            inv_perm[perm] = torch.arange(perm.numel(), device=perm.device, dtype=perm.dtype)
            down_nk = down_perm.index_select(0, inv_perm).view(N, K, D)
            out_routed = (down_nk.float() * top_w.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
        elif self.training:
            # Differentiable CPU training fallback (for CPU smoke tests)
            flat_idx = top_idx.reshape(-1)
            counts_i32 = (flat_idx.unsqueeze(-1) == self._expert_ids).sum(dim=0, dtype=torch.int32)
            if torch.is_grad_enabled():
                self._last_counts[p_idx] = counts_i32.detach().to(torch.float32)
            w_gu_cat = self.w_routed_gate_up.to(torch.bfloat16).reshape(E * 2 * I_e, D)
            w_dn_cat = self.w_routed_down.to(torch.bfloat16).permute(1, 0, 2).reshape(D, E * I_e)
            gu_all = F.linear(h, w_gu_cat).view(N, E, 2 * I_e)
            gu_sel = gu_all.gather(1, top_idx.unsqueeze(-1).expand(-1, -1, 2 * I_e))
            act_sel = (_SOFTCAP_SWIGLU(gu_sel, self.gate_cap, self.up_cap).float() * top_w.unsqueeze(-1)).to(torch.bfloat16)
            act_full = torch.zeros((N, E, I_e), dtype=h.dtype, device=h.device).scatter(
                1, top_idx.unsqueeze(-1).expand(-1, -1, I_e), act_sel
            )
            out_routed = F.linear(act_full.view(N, E * I_e), w_dn_cat)
        else:
            # Row-independent 4096-chunked exact-zero-masked eval path: 0.0 ULP cross-token coupling!
            w_gu_cat = (
                self._eval_w_gu_cat
                if self._eval_w_gu_cat is not None
                else self.w_routed_gate_up.to(torch.bfloat16).reshape(E * 2 * I_e, D)
            )
            w_dn_cat = (
                self._eval_w_dn_cat
                if self._eval_w_dn_cat is not None
                else self.w_routed_down.to(torch.bfloat16).permute(1, 0, 2).reshape(D, E * I_e)
            )
            out_routed = torch.empty_like(out_shared)
            chunk = self.EVAL_CHUNK
            for s in range(0, N, chunk):
                m = min(chunk, N - s)
                hc = h[s:s + m]
                idx_c = top_idx[s:s + m]
                tw_c = top_w[s:s + m]
                gu_all = F.linear(hc, w_gu_cat).view(m, E, 2 * I_e)
                gu_sel = gu_all.gather(1, idx_c.unsqueeze(-1).expand(-1, -1, 2 * I_e))
                act_sel = (_SOFTCAP_SWIGLU(gu_sel, self.gate_cap, self.up_cap).float() * tw_c.unsqueeze(-1)).to(torch.bfloat16)
                act_full = hc.new_zeros((m, E, I_e))
                act_full.scatter_(1, idx_c.unsqueeze(-1).expand(-1, -1, I_e), act_sel)
                out_routed[s:s + m] = F.linear(act_full.view(m, E * I_e), w_dn_cat)

        out = (out_shared.float() + out_routed.float()).to(torch.bfloat16)
        return static_sconv(out, pm_sconv_w, same1, same2, same3).float()


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        self.is_sliding = ((layer_idx + 1) % 6 != 0)
        self.is_loop_layer = (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]
        self.attn_mode = str(c.get("attn_mode", "fa3_rope")).lower()
        self.use_ve = bool(c.get("use_ve", True))
        self.ve_gate_dim = int(c.get("ve_gate_dim", 32))

        moe_scope = str(c.get("moe_scope", "none")).lower()
        self.use_moe = (
            (moe_scope == "all")
            or (moe_scope == "core" and self.is_loop_layer)
        ) and int(c.get("moe_num_experts", 0)) > 0

        if layer_idx > 0:
            if self.is_sliding:
                self.attn_res_query = nn.Parameter(torch.zeros(D))
            else:
                self.attn_res_query = nn.Parameter(torch.zeros(3, 1, D))
        else:
            self.register_parameter("attn_res_query", None)
        self.mlp_res_query = nn.Parameter(torch.zeros(D))

        if self.is_sliding:
            self.input_layernorm = nn.Parameter(torch.ones(D))
        else:
            self.q_input_layernorm = nn.Parameter(torch.ones(D))
            self.k_input_layernorm = nn.Parameter(torch.ones(D))
            self.v_input_layernorm = nn.Parameter(torch.ones(D))
        self.post_attention_layernorm = nn.Parameter(torch.ones(D))

        self.q_proj = nn.Linear(D, H * hd, bias=False)
        self.q_scale = nn.Parameter(torch.ones(H * hd))
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        if self.is_sliding:
            self.k_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
        else:
            self.k_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.k_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
            self.v_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
        if self.use_ve:
            self.n_ve_passes = max(1, int(c["loop_num_passes"])) if self.is_loop_layer else 1
            self.ve_gate_w = nn.Parameter(torch.zeros(self.n_ve_passes, KV, self.ve_gate_dim))
            self.ve_gate_b = nn.Parameter(
                torch.full((self.n_ve_passes, KV, 1), float(c.get("ve_gate_bias_init", -2.0)))
            )
        else:
            self.n_ve_passes = 0
            self.register_parameter("ve_gate_w", None)
            self.register_parameter("ve_gate_b", None)

        self.use_atom_bridge = bool(c.get("use_atom_bridge", False)) and self.use_ve and hd >= 64
        if self.use_atom_bridge:
            self.n_atom_passes = max(1, int(c["loop_num_passes"])) if self.is_loop_layer else 1
            self.atom_q = nn.Parameter(torch.zeros(self.n_atom_passes, H, 3, dtype=torch.float32))
            self.atom_k = nn.Parameter(torch.zeros(self.n_atom_passes, KV, 4, dtype=torch.float32))
        else:
            self.n_atom_passes = 0
            self.register_parameter("atom_q", None)
            self.register_parameter("atom_k", None)

        self.o_gate_proj = nn.Linear(D, H * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        if self.attn_mode == "fa3_rope":
            self.sink_proj = None
            self.rel_linear = None
            self.register_parameter("rel_scale", None)
            self.rel_proj = None
        else:
            self.sink_proj = nn.Linear(D, H, bias=False)
            self.rel_linear = nn.Linear(D, H * d_rel, bias=False)
            self.rel_scale = nn.Parameter(torch.ones(H * d_rel))
            self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False)

        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))

        if self.use_moe:
            n_r_passes = int(c["loop_num_passes"]) if (self.is_loop_layer and c.get("moe_pass_router", True)) else 1
            self.moe = PassConditionedCoreMoE(
                hidden=D,
                shared_inter=int(c["moe_shared_inter"]),
                routed_inter=int(c["moe_routed_inter"]),
                num_experts=int(c["moe_num_experts"]),
                top_k=int(c["moe_top_k"]),
                routed_scale=float(c.get("moe_routed_scale", 2.0)),
                n_router_passes=n_r_passes,
                gate_cap=self.gate_cap,
                up_cap=self.up_cap,
                sconv_router=bool(c.get("moe_sconv_router", False)),
            )
            self.gate_proj = None
            self.up_proj = None
            self.down_proj = None
        else:
            self.moe = None
            self.gate_proj = nn.Linear(D, I, bias=False)
            self.up_proj = nn.Linear(D, I, bias=False)
            self.down_proj = nn.Linear(I, D, bias=False)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list[torch.Tensor],
        messages,
        meta,
        pass_idx: int = 0,
        ve_tok: torch.Tensor | None = None,
        atom_pack: torch.Tensor | None = None,
    ):
        (
            doc_start, doc_end, log_scale, same1, same2, same3,
            cu_seqlens, max_seqlen, cos_s, sin_s, cos_f, sin_f, attn_bounds,
        ) = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states
        if ve_tok is not None and self.ve_gate_w is not None and self.ve_gate_b is not None:
            vp = min(max(int(pass_idx), 0), self.n_ve_passes - 1) if self.is_loop_layer else 0
            ve_gw = self.ve_gate_w[vp]
            ve_gb = self.ve_gate_b[vp]
        else:
            ve_gw = ve_gb = None
        if atom_pack is not None and self.atom_q is not None and self.atom_k is not None:
            ap = min(max(int(pass_idx), 0), self.n_atom_passes - 1) if self.is_loop_layer else 0
            atom_q_vp = self.atom_q[ap]
            atom_k_vp = self.atom_k[ap]
        else:
            atom_q_vp = atom_k_vp = None

        if self.is_sliding:
            h_in = hidden_states if self.attn_res_query is None else _BLOCK_AR(
                normed_blocks, hidden_states, self.attn_res_query, self.eps
            )
            if messages is None:
                q_in = k_in = v_in = rms_norm_f32(h_in, self.input_layernorm, self.eps).to(dtype)
            else:
                qm, km, vm, mm = messages
                q_in = rms_norm_f32(self.q_msg_gate(h_in, qm), self.input_layernorm, self.eps).to(dtype)
                k_in = rms_norm_f32(self.k_msg_gate(h_in, km), self.input_layernorm, self.eps).to(dtype)
                v_in = rms_norm_f32(self.v_msg_gate(h_in, vm), self.input_layernorm, self.eps).to(dtype)
            if self.attn_mode == "fa3_rope":
                q, k, v = _SLIDE_PRE_ROPE(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv,
                    self.v_proj.weight, self.v_sconv,
                    cos_s, sin_s, same1, same2, same3,
                    ve_tok, ve_gw, ve_gb,
                    atom_pack, atom_q_vp, atom_k_vp,
                    self.H, self.KV, self.hd, self.qk_clip, self.eps,
                )
            else:
                q, k, v, rel_states, sinks = _SLIDE_PRE(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv,
                    self.v_proj.weight, self.v_sconv,
                    self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                    same1, same2, same3,
                    self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                )
        else:
            if self.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
            if messages is not None:
                qm, km, vm, mm = messages
                qh = self.q_msg_gate(qh, qm)
                kh = self.k_msg_gate(kh, km)
                vh = self.v_msg_gate(vh, vm)
            q_in = rms_norm_f32(qh, self.q_input_layernorm, self.eps).to(dtype)
            k_in = rms_norm_f32(kh, self.k_input_layernorm, self.eps).to(dtype)
            v_in = rms_norm_f32(vh, self.v_input_layernorm, self.eps).to(dtype)
            if self.attn_mode == "fa3_rope":
                q, k, v = _FULL_PRE_ROPE(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                    self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                    cos_f, sin_f, log_scale, same1, same2, same3,
                    ve_tok, ve_gw, ve_gb,
                    atom_pack, atom_q_vp, atom_k_vp,
                    self.H, self.KV, self.hd, self.qk_clip, self.eps,
                )
            else:
                q, k, v, rel_states, sinks = _FULL_PRE(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                    self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                    self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                    log_scale, same1, same2, same3,
                    self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                )

        if self.attn_mode == "fa3_rope":
            win_eff = int(self.window) if self.is_sliding else 0
            attn_out = _fa3_varlen_attn(q, k, v, cu_seqlens, int(max_seqlen), win_eff)
        else:
            mode_key = "sliding" if self.is_sliding else "full"
            if _can_use_fused_attn(q, rel_states) and _ATTN_BACKEND.get(mode_key, "fused") == "fused":
                if attn_bounds is not None:
                    kv_f, kv_b, qh_b = (attn_bounds[0], attn_bounds[1], attn_bounds[2]) if self.is_sliding else (attn_bounds[3], attn_bounds[4], attn_bounds[5])
                else:
                    kv_f = kv_b = qh_b = None
                attn_out = InklingAttnFused.apply(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                    kv_f, kv_b, qh_b,
                )
            elif _HAS_TRITON and (q.is_cuda or _FORCE_TRITON_INTERPRET) and q.shape[0] > 0:
                attn_out = _InklingTritonAttn.apply(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                )
            else:
                attn_out = inkling_attn_ref(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    cu_seqlens, self.is_sliding, self.window, self.rel_ext,
                )

        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3,
        )
        if self.is_block_boundary:
            normed_br = unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
        if messages is not None:
            m_in = self.mlp_msg_gate(m_in, messages[3])
        if self.use_moe:
            m_f32 = self.moe(
                m_in, self.post_attention_layernorm,
                self.post_mlp_sconv, same1, same2, same3, pass_idx, self.eps,
            )
        else:
            m_f32 = _MLP_POST(
                m_in, self.post_attention_layernorm,
                self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
            )
        return (residual + m_f32).to(dtype), normed_br


class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(c)
        assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_num_passes"] >= 1
        D = self.c["hidden"]
        num_loop = self.c["loop_end"] - self.c["loop_start"]
        self.use_ve = bool(self.c.get("use_ve", True))
        self.ve_num_slots = int(self.c.get("ve_num_slots", 4))
        self.embed = nn.Embedding(self.c["vocab"], D)
        if self.use_ve:
            self.ve_embed = nn.Embedding(
                self.c["vocab"],
                self.ve_num_slots * int(self.c["kv_heads"]) * int(self.c["head_dim"]),
            )
        else:
            self.ve_embed = None
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        self._surface_folded = False
        self._head_surface_folded = False

    def set_surface_rows(self, rows: torch.Tensor | None):
        if rows is not None and bool(self.c.get("use_surface_emb", False)):
            assert self.embed.weight.shape[1] % 8 == 0, "hidden must be divisible by 8 for SurfaceEmbedding"
            self.surface_rows = rows.to(device=self.embed.weight.device, dtype=torch.long)
            self._surface_folded = False
        else:
            self.surface_rows = None

    def set_head_surface_rows(self, rows: torch.Tensor | None):
        if rows is not None and bool(self.c.get("use_surface_head", False)):
            assert self.lm_head.weight.shape[1] % 8 == 0, "hidden must be divisible by 8 for SurfHead"
            self.head_surface_rows = rows.to(device=self.lm_head.weight.device, dtype=torch.long)
            self._head_surface_folded = False
        else:
            self.head_surface_rows = None

    @torch.no_grad()
    def zero_surface_non_owners_(self):
        """Zero unused non-owner morphological coordinates on `embed.weight` and `lm_head.weight`."""
        import lexical as LEX
        if self.surface_rows is not None and not self._surface_folded:
            LEX.zero_non_owner_(self.embed.weight, self.surface_rows)
        if self.head_surface_rows is not None and not self._head_surface_folded:
            LEX.zero_non_owner_(self.lm_head.weight, self.head_surface_rows)

    @torch.no_grad()
    def fold_head_surface_(self) -> float:
        """Bake `(1/2, 1/4, 1/8, 1/8)` morphological slices into `self.lm_head.weight` for 0.00ms static eval."""
        if self.head_surface_rows is None or self._head_surface_folded:
            return 0.0
        import lexical as LEX
        w = self.lm_head.weight
        pre = LEX.compose_vocab(w, self.head_surface_rows).detach().float()
        LEX.fold_surface_rows_(w, self.head_surface_rows)
        self._head_surface_folded = True
        self.c["use_surface_head"] = False
        post = w.detach().float()
        return float((pre - post).abs().max().item())

    def embed_lookup(self, ids: torch.Tensor) -> torch.Tensor:
        if self.surface_rows is not None and not self._surface_folded:
            flat = ids.reshape(-1)
            w = self.embed.weight
            d = w.shape[1]
            c1, c2, c3 = d // 2, (3 * d) // 4, (7 * d) // 8
            r = self.surface_rows.index_select(0, flat)
            out = torch.cat(
                [
                    F.embedding(flat, w[:, :c1]),
                    F.embedding(r[:, 0], w[:, c1:c2]),
                    F.embedding(r[:, 1], w[:, c2:c3]),
                    F.embedding(r[:, 2], w[:, c3:]),
                ],
                dim=-1,
            )
            return out.view(*ids.shape, d)
        return self.embed(ids)

    @torch.no_grad()
    def fold_surface_embedding_(self) -> float:
        """Bake `(1/2, 1/4, 1/8, 1/8)` morphological slices into `self.embed.weight` for 0.00ms static eval."""
        if self.surface_rows is None or self._surface_folded:
            return 0.0
        w = self.embed.weight
        V, d = w.shape
        test_ids = torch.arange(min(V, 4096), device=w.device, dtype=torch.long)
        pre = self.embed_lookup(test_ids).detach().float()
        c1, c2, c3 = d // 2, (3 * d) // 4, (7 * d) // 8
        src = w.detach().clone()
        for j, (a, b) in enumerate(((c1, c2), (c2, c3), (c3, d))):
            w[:, a:b].copy_(src.index_select(0, self.surface_rows[:, j])[:, a:b])
        self._surface_folded = True
        self.c["use_surface_emb"] = False
        post = self.embed(test_ids).detach().float()
        return float((pre - post).abs().max().item())

    @torch.no_grad()
    def init_weights(self, seed: int):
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
        if self.ve_embed is not None:
            self.ve_embed.weight.copy_(tn(self.ve_embed.weight.shape) * float(self.c.get("ve_init_std", 0.25)))

        ve_b_init = float(self.c.get("ve_gate_bias_init", -2.0))
        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if blk.use_moe and blk.moe is not None:
                moe = blk.moe
                in_scale = 1.0 / math.sqrt(D)
                down_scale = 1.0 / math.sqrt(moe.active_inter)
                moe.w_shared_gate_up.copy_(tn(moe.w_shared_gate_up.shape) * in_scale)
                moe.w_shared_down.copy_(tn(moe.w_shared_down.shape) * down_scale)
                moe.w_routed_gate_up.copy_(tn(moe.w_routed_gate_up.shape) * in_scale)
                moe.w_routed_down.copy_(tn(moe.w_routed_down.shape) * down_scale)
                moe.router_weight.copy_(tn(moe.router_weight.shape) * (0.01 * in_scale))
                moe.expert_bias.zero_()
                if moe.router_lag is not None:
                    moe.router_lag.zero_()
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
            if blk.ve_gate_w is not None:
                blk.ve_gate_w.zero_()
            if blk.ve_gate_b is not None:
                blk.ve_gate_b.fill_(ve_b_init)
            if blk.atom_q is not None and blk.atom_k is not None:
                blk.atom_q.zero_()
                blk.atom_k.zero_()
                G = blk.H // blk.KV
                aq_v = blk.atom_q.view(blk.n_atom_passes, blk.KV, G, 3)
                # Heads g in {0, 1}: 2-gram + 3-gram induction; g == 2 (when G >= 3): 1-token match; last g: pure semantic
                aq_v[:, :, 0, 0] = 0.35
                aq_v[:, :, 0, 1] = 0.25
                if G >= 2:
                    aq_v[:, :, 1, 0] = 0.35
                    aq_v[:, :, 1, 1] = 0.25
                if G >= 3:
                    aq_v[:, :, 2, 0] = 0.35
                blk.atom_k[:, :, 0] = 0.35
                blk.atom_k[:, :, 2] = 0.25
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_scale.fill_(1.0)
            if blk.rel_scale is not None:
                blk.rel_scale.fill_(1.0)
            blk.post_attn_sconv.copy_(tn(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn(blk.post_mlp_sconv.shape) * sconv_std)

    def moe_modules(self) -> list[PassConditionedCoreMoE]:
        return [blk.moe for blk in self.layers if blk.use_moe and blk.moe is not None]

    def reset_moe_counts(self):
        for moe in self.moe_modules():
            moe.reset_last_counts()

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        ve_emb = self.ve_embed.weight.numel() if self.ve_embed is not None else 0
        head = self.lm_head.weight.numel()
        non_emb = total - emb - ve_emb - head

        inactive_moe = 0
        inactive_loop_moe = 0
        loop_s, loop_e, n_passes = self.c["loop_start"], self.c["loop_end"], self.c["loop_num_passes"]
        for i, blk in enumerate(self.layers):
            if blk.use_moe and blk.moe is not None:
                moe = blk.moe
                inact = (moe.num_experts - moe.top_k) * (3 * moe.routed_inter * moe.hidden)
                inactive_moe += inact
                if loop_s <= i < loop_e:
                    inactive_loop_moe += inact

        active_non_emb = non_emb - inactive_moe
        loop_layer_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
        active_loop_params = loop_layer_params - inactive_loop_moe
        msg_gate_params = sum(
            p.numel()
            for blk in self.layers[loop_s:loop_e]
            for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate)
            for p in g.parameters()
        )
        logical_non_emb = (
            (non_emb - msg_gate_params - self.message_queries.numel())
            + max(0, n_passes - 1) * (loop_layer_params + self.message_queries.numel())
        )
        logical_active_non_emb = (
            (active_non_emb - msg_gate_params - self.message_queries.numel())
            + max(0, n_passes - 1) * (active_loop_params + self.message_queries.numel())
        )
        return dict(
            total_params=total,
            embed_params=emb,
            ve_embed_params=ve_emb,
            lm_head_params=head,
            embed_plus_head_params=emb + ve_emb + head,
            non_embed_params=non_emb,
            active_non_embed_params=active_non_emb,
            logical_non_embed_params=logical_non_emb,
            logical_active_non_embed_params=logical_active_non_emb,
            active_total_params=active_non_emb + emb + ve_emb + head,
            logical_total_params=logical_non_emb + emb + ve_emb + head,
        )

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes: int | None = None):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16."""
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        n_tok = int(ids.numel())
        if max_seqlen <= 0 and cu_seqlens.numel() >= 2:
            max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item()) if n_tok > 0 else 0
        doc_start, doc_end, doc_pos, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, n_tok, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        attn_mode = str(self.c.get("attn_mode", "fa3_rope")).lower()
        if attn_mode == "fa3_rope":
            hd = int(self.c["head_dim"])
            th_s = float(self.c.get("rope_theta_sliding", 10000.0))
            th_f = float(self.c.get("rope_theta_full", 500000.0))
            r_dim_s = int(self.c.get("rope_dim_sliding", hd))
            r_dim_f = int(self.c.get("rope_dim_full", 0))
            t_cap = max(int(max_seqlen), int(self.c.get("seq_len", 32768)), 1)
            pos64 = doc_pos.long()
            if r_dim_s > 0:
                tab_cs_s = get_rope_table(t_cap, r_dim_s, th_s, ids.device)
                cos_s = tab_cs_s[0].index_select(0, pos64)
                sin_s = tab_cs_s[1].index_select(0, pos64)
            else:
                cos_s = sin_s = None
            if r_dim_f > 0:
                if r_dim_f == r_dim_s and abs(th_f - th_s) < 1e-6:
                    cos_f, sin_f = cos_s, sin_s
                else:
                    tab_cs_f = get_rope_table(t_cap, r_dim_f, th_f, ids.device)
                    cos_f = tab_cs_f[0].index_select(0, pos64)
                    sin_f = tab_cs_f[1].index_select(0, pos64)
            else:
                cos_f = sin_f = None
            attn_bounds = None
        else:
            cos_s = sin_s = cos_f = sin_f = None
            attn_bounds = precompute_attn_bounds(
                doc_start, doc_end, n_tok, int(self.c["sliding_window_size"]), torch.is_grad_enabled()
            )
        meta = (
            doc_start, doc_end, log_scale, same1, same2, same3,
            cu_seqlens, int(max_seqlen), cos_s, sin_s, cos_f, sin_f, attn_bounds,
        )

        hidden_states = rms_norm(self.embed_lookup(ids), self.embed_norm, eps).to(torch.bfloat16)
        if self.use_ve and self.ve_embed is not None:
            KV, hd = int(self.c["kv_heads"]), int(self.c["head_dim"])
            ve_slots = (
                F.embedding(ids, self.ve_embed.weight)
                .to(torch.bfloat16)
                .view(n_tok, self.ve_num_slots, KV, hd)
                .unbind(1)
            )
            if bool(self.c.get("use_atom_bridge", False)) and hd >= 64:
                atom_slots = tuple(_build_atom_pack(vs, same1, same2, eps) for vs in ve_slots)
            else:
                atom_slots = None
        else:
            ve_slots = None
            atom_slots = None
        normed_blocks: list[torch.Tensor] = []

        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]
        use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_loop", True))
        ckpt_passes = int(self.c.get("ckpt_loop_passes", n_passes)) if use_ckpt else 0
        ckpt_coda = int(self.c.get("ckpt_coda_layers", 0)) if use_ckpt else 0

        # Prelude layers (executed once; slot 0)
        ve_pre = ve_slots[0] if ve_slots is not None else None
        at_pre = atom_slots[0] if atom_slots is not None else None
        ckpt_pre = use_ckpt and (ckpt_passes > 0)
        for blk in self.layers[:loop_start]:
            if ckpt_pre:
                new_h, nbr = grad_ckpt(
                    blk, hidden_states, normed_blocks, None, meta, 0, ve_pre, at_pre,
                    use_reentrant=False, preserve_rng_state=False,
                )
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0, ve_pre, at_pre)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)

        # First pass over looped core layers (pass_idx = 0; slot 1)
        s_p0 = min(1, len(ve_slots) - 1) if ve_slots is not None else 0
        ve_p0 = ve_slots[s_p0] if ve_slots is not None else None
        at_p0 = atom_slots[s_p0] if atom_slots is not None else None
        ckpt_p0 = use_ckpt and (0 < ckpt_passes)
        for blk in self.layers[loop_start:loop_end]:
            if ckpt_p0:
                new_h, nbr = grad_ckpt(
                    blk, hidden_states, normed_blocks, None, meta, 0, ve_p0, at_p0,
                    use_reentrant=False, preserve_rng_state=False,
                )
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0, ve_p0, at_p0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        # Subsequent passes restart from prelude output and receive cross-pass messages from previous pass
        for pass_idx in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            ckpt_pi = use_ckpt and (pass_idx < ckpt_passes)
            if ckpt_pi:
                all_msgs = grad_ckpt(
                    _MSG_AR, prev_blocks, prev_hidden, self.message_queries, eps,
                    use_reentrant=False, preserve_rng_state=False,
                )
            else:
                all_msgs = _MSG_AR(prev_blocks, prev_hidden, self.message_queries, eps)
            s_pi = min(1 + pass_idx, len(ve_slots) - 1) if ve_slots is not None else 0
            ve_pi = ve_slots[s_pi] if ve_slots is not None else None
            at_pi = atom_slots[s_pi] if atom_slots is not None else None
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs_i = all_msgs[li].unbind(0)
                if ckpt_pi:
                    new_h, nbr = grad_ckpt(
                        blk, hidden_states, normed_blocks, msgs_i, meta, pass_idx, ve_pi, at_pi,
                        use_reentrant=False, preserve_rng_state=False,
                    )
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, pass_idx, ve_pi, at_pi)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        # Post-loop coda layers (executed once; slot `ve_num_slots - 1`; selective ckpt `ckpt_coda_layers`)
        coda_layers = list(self.layers[loop_end:])
        ve_coda = ve_slots[-1] if ve_slots is not None else None
        at_coda = atom_slots[-1] if atom_slots is not None else None
        for ci, blk in enumerate(coda_layers):
            if ci < ckpt_coda:
                new_h, nbr = grad_ckpt(
                    blk, hidden_states, normed_blocks, None, meta, 0, ve_coda, at_coda,
                    use_reentrant=False, preserve_rng_state=False,
                )
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0, ve_coda, at_coda)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return rms_norm_f32(final_h, self.norm, eps).to(torch.bfloat16)


class _M:
    """Spec 8.2 stateless causal model wrapper."""

    def __init__(self, model: Inkling2Mini, tok, device: torch.device, context: int, num_passes: int | None = None):
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.num_passes = num_passes
        self._is_custom = isinstance(tok, CopyTikTok)

    def eval(self):
        self.model.eval()
        return self

    def tokenize(self, text: str):
        if self._is_custom:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def detokenize(self, ids):
        if self._is_custom:
            return self.tok.decode(ids)
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    def token_offsets(self, text: str):
        if self._is_custom:
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        self.model.eval()
        ids = ids.to(self.device, dtype=torch.long)
        squeeze_0 = (ids.ndim == 1)
        if squeeze_0:
            ids = ids.unsqueeze(0)
        B, T = ids.shape
        assert T <= self.context, f"T={T} exceeds context={self.context}"
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        h = self.model.hidden(ids.flatten(), cu, mx, num_passes=self.num_passes)
        W = self.model.lm_head.weight
        if self.model.head_surface_rows is not None and not self.model._head_surface_folded:
            import lexical as LEX
            W = LEX.compose_vocab(W, self.model.head_surface_rows)
        if W.dtype != torch.bfloat16:
            W = W.to(torch.bfloat16)
        use_sc = bool(self.model.c.get("use_softcap", False))
        n_rows = B * T
        if n_rows <= 4096:
            raw = h @ W.t()
            res = (softcap_logits(raw) if use_sc else raw).view(B, T, -1)
        else:
            out_dt = torch.float32 if use_sc else h.dtype
            out = torch.empty((n_rows, W.shape[0]), dtype=out_dt, device=h.device)
            Wt = W.t()
            for i in range(0, n_rows, 4096):
                sl = slice(i, i + 4096)
                if use_sc:
                    out[sl].copy_(softcap_logits(torch.mm(h[sl], Wt)))
                else:
                    torch.mm(h[sl], Wt, out=out[sl])
            res = out.view(B, T, -1)
        return res.squeeze(0) if squeeze_0 else res


@torch.no_grad()
def prepare_bf16_eval(model: Inkling2Mini) -> Inkling2Mini:
    """Pre-cast immutable BF16-consumed weights & MoE eval views on a dedicated static scorer."""
    if model.training:
        raise ValueError("prepare_bf16_eval expects model in eval() mode")
    if model.ve_embed is not None and model.ve_embed.weight.dtype != torch.bfloat16:
        model.ve_embed.weight = nn.Parameter(model.ve_embed.weight.detach().to(torch.bfloat16), requires_grad=False)
    lin_targets: list[nn.Linear] = [model.lm_head]
    for b in model.layers:
        lin_targets.extend(
            getattr(b, k)
            for k in ("q_proj", "k_proj", "v_proj", "sink_proj", "rel_linear", "o_gate_proj", "o_proj")
            if getattr(b, k) is not None
        )
        if not b.is_sliding:
            lin_targets.extend((b.k_sconv_proj, b.v_sconv_proj))
        if b.is_loop_layer:
            lin_targets.extend(
                getattr(b, k).down_proj
                for k in ("q_msg_gate", "k_msg_gate", "v_msg_gate", "mlp_msg_gate")
            )
        if b.use_moe and b.moe is not None:
            moe = b.moe
            for attr in ("w_shared_gate_up", "w_shared_down", "w_routed_gate_up", "w_routed_down"):
                p = getattr(moe, attr)
                if p.dtype != torch.bfloat16:
                    setattr(moe, attr, nn.Parameter(p.detach().to(torch.bfloat16), requires_grad=False))
            E, I_e, D = moe.num_experts, moe.routed_inter, moe.hidden
            moe._eval_w_gu_cat = moe.w_routed_gate_up.detach().reshape(E * 2 * I_e, D).contiguous()
            moe._eval_w_dn_cat = moe.w_routed_down.detach().permute(1, 0, 2).reshape(D, E * I_e).contiguous()
        else:
            lin_targets.extend((b.gate_proj, b.up_proj, b.down_proj))
    for m in lin_targets:
        if m.weight.dtype != torch.bfloat16:
            m.weight = nn.Parameter(m.weight.detach().to(torch.bfloat16), requires_grad=False)
    return model


def load(out_dir: str, device, num_passes: int | None = None):
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    mcfg = cfg["model"]
    dev = torch.device(device)
    model = Inkling2Mini(mcfg).to(dev)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev, weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.eval()
    prepare_bf16_eval(model)

    ct_path = os.path.join(out_dir, "copy_tiktok.json")
    ct_alt_path = os.path.join(out_dir, "custom_tok.json")
    hf_path = os.path.join(out_dir, "tokenizer.json")
    if os.path.isfile(ct_path):
        tok = CopyTikTok.load(ct_path)
    elif os.path.isfile(ct_alt_path):
        tok = CopyTikTok.load(ct_alt_path)
    elif os.path.isfile(hf_path):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(hf_path)
    else:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(resolve_tokenizer_path())

    return _M(model, tok, dev, int(mcfg["seq_len"]), num_passes=num_passes)
