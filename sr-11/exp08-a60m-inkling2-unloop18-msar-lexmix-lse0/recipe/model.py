"""Unlooped 18L Inkling 2 Mini (D=1024, 18 physical layers x 1 pass) + MSAR-12 + BoundaryLexMixV + ArgsLSE0 + CustomTikTok.

Group A (`sr-11/exp08-a60m-inkling2-unloop18-msar-lexmix-lse0`):
  Faithful full-width Inkling 2 Mini (`/opt/start/arch/inkling_2_mini`, Apache-2.0) unlooped to `18` unique physical
  layers (`loop_num_passes = 1`, `3` Block-AttnRes blocks of `6`, `15` sliding-1024 + `3` boundary-aligned full-32K
  layers at `[L3, L9, L15]`), integrated with Group D's exact-equivalence H100 kernel stack
  (`inkling_attn_fourier` `near=64, freqs=32` + Hopper FA3 `SPLIT_FAR`, `inkling_static_sconv`, `inkling_sconv`, `inkling_attnres`), plus:
    1. Boundary `MSAR-12` at `[L0, L6, L12]` (`<eos>`-isolated 12-tap block-source mixer) with unbroken FP32 residual highway (`reset_boundary=False`)
    2. `Full-32K`-only `BoundaryLexMixV` at `[L3, L9, L15]` (zero-init lexical V residual pre-`v_conv`)
    3. Per-layer `SublayerScale(attn=2.0, mlp=0.5)` + `<eos>`-isolated post-`embed_norm` `Smear`
    4. Compile-away `DualSurface` lexical decomposition (`embed` + independent `lm_head`, folded at export)
    5. Non-holdout `<tool_args>` `ArgsOnly-LSE0` `head_prior_bias` (`c + 8.0`, `linear_mb`) + optional repo-disjoint Empirical-Bayes post-logit `id_inv_tau[ids[t]]`
    6. Pure static `CustomTikTok` (`V = 32,768`) with dual-corpus `system_bodies` prefix macros (`sr-53`).
  Zero test-time adaptation (`test_time_adaptation = false`) and zero external memory modules.

Spec 8.2 interface: load(out_dir, device) -> M with tokenize / detokenize / token_offsets / bos_id / context / logits.
"""
import atexit
import base64
import json
import math
import os
import re
import shutil
import sys
import tempfile

# Force PID-isolated writable /tmp JIT + temp dirs (`=`, NOT `setdefault`) BEFORE `import torch` / `triton`
# so multi-worker `nanotb.score` (which spawns 8 GPU workers without setting RANK/LOCAL_RANK) and `torchrun`
# never hit fuse-overlayfs `TMPDIR` `EPERM` or concurrent Triton/Inductor write races.
_uid_env = os.getuid() if hasattr(os, "getuid") else 0
_init_pid = os.getpid()
_rk_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
_jit_root = f"/tmp/nanotb_jit_{_uid_env}_{_init_pid}_r{_rk_env}"
for _sub_dir, _env_key in (
    ("tmp", "TMPDIR"),
    ("tmp", "TEMP"),
    ("tmp", "TMP"),
    ("triton", "TRITON_CACHE_DIR"),
    ("inductor", "TORCHINDUCTOR_CACHE_DIR"),
    ("torch_ext", "TORCH_EXTENSIONS_DIR"),
):
    _dir_path = f"{_jit_root}/{_sub_dir}"
    os.makedirs(_dir_path, exist_ok=True)
    os.environ[_env_key] = _dir_path
tempfile.tempdir = f"{_jit_root}/tmp"


def _cleanup_jit_root():
    if os.getpid() == _init_pid:
        shutil.rmtree(_jit_root, ignore_errors=True)


atexit.register(_cleanup_jit_root)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

import inkling_attn_fourier as IAF
import inkling_attnres as IAR
import inkling_canond_swiglu as ICS
import inkling_hydra_msconv as IHM
import inkling_msar12 as IMS
import inkling_sconv as ISC
import inkling_split_band_attn as SBA
import inkling_static_sconv as ISS
import lexical as LEX

_HAS_TRITON = bool(ISS._HAS_TRITON)

BOS_ID, EOS_ID = 128000, 128001
SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"

# Lossless BPE pre-tokenization regex (`cat -n` gutter absorption + RFC-8259 JSON escape isolation)
ISO_HOMO_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)

DEFAULT_TOKENIZER_PATHS = (
    "/data/tokenizer/tokenizer.json",
    "/task/tokenizer/tokenizer.json",
)

CONFIG = dict(
    arch="inkling_2_mini",
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1024,
    inter=3072,
    layers=18,
    heads=16,
    kv_heads=4,
    head_dim=64,
    sliding_window_size=1024,
    full_attn_offset=3,
    d_rel=16,
    rel_extent=1024,
    fourier_rel_near=64,
    fourier_rel_freqs=32,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,     # 2 * sqrt(head_dim=64)
    rel_l2_clip_threshold=8.0,     # 2 * sqrt(d_rel=16)
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=6,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=0,
    loop_end=0,
    loop_num_passes=1,
    loop_gate_rank=32,
    eps=1e-6,
    seq_len=32768,
    checkpoint_loop=False,
    ckpt_start=0,
    ckpt_end=0,
    emb_drop=0.0,
    use_smear=True,
    smear_cap=0.20,
    smear_bias_init=-2.0,
    use_sublayer_scale=True,
    attn_scale_init=2.0,
    mlp_scale_init=0.5,
    use_head_prior_bias=True,
    indep_head=True,
    reset_boundary=False,
    use_hydra_source=False,
    use_boundary_msar=True,
    use_lexmix_v=True,
    lexmix_every=0,
    lexmix_gate_dim=32,
    lexmix_bias_init=-1.5,
    use_canon_d=False,
    canon_d_gain=3.0,
    use_q_canon=False,
    readout_mode="linear_mb",
    readout_softcap=30.0,
    use_id_inv_tau=False,
)


# ==============================================================================
# Custom Lossless BPE Tokenizer (CustomTikTok) & Transducer / Role Tables
# ==============================================================================
class CustomTikTok:
    """Lossless byte-level BPE tokenizer backed by tiktoken with O(N) bit-exact UTF-8 character offsets."""

    def __init__(
        self,
        pat_str: str,
        mergeable_ranks: dict,
        special_tokens: dict,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
        system_bodies=None,
    ):
        import tiktoken

        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.system_bodies = {str(k): int(v) for k, v in (system_bodies or {}).items()}
        self.special_tokens = dict(special_tokens)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(special_tokens.values()) if special_tokens else 0,
            max(self.system_bodies.values()) if self.system_bodies else 0,
            self.bos_id,
            self.eos_id,
        )
        self.vocab_size = max(int(vocab_size), max_id + 1)
        self._enc = tiktoken.Encoding(
            name="custom_tiktok",
            pat_str=pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        for body, idx in self.system_bodies.items():
            pb[idx] = body.encode("utf-8")
        self._header_ids = self._enc.encode(SYSTEM_HEADER, allowed_special="all")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        char_len = [-1] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                char_len[idx] = len(b.decode("utf-8"))
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len

    def _split_system(self, text: str):
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if self.system_bodies and text.startswith(SYSTEM_HEADER, start):
            start_body = start + len(SYSTEM_HEADER)
            end = text.find("<|eot_id|>", start_body, start_body + 32780)
            if end >= 0:
                idx = self.system_bodies.get(text[start_body:end])
                if idx is not None:
                    prefix = ([self.bos_id] if start else []) + self._header_ids + [idx]
                    return prefix, text[end:]
        return [], text

    def encode(self, text: str) -> list:
        prefix, rest = self._split_system(text)
        return prefix + self._enc.encode(rest, allowed_special="all")

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        if not texts:
            return []
        pref, rest = zip(*(self._split_system(text) for text in texts))
        tails = self._enc.encode_batch(list(rest), num_threads=max(1, int(num_threads)), allowed_special="all")
        return [p + t for p, t in zip(pref, tails)]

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
            "type": "custom_tiktok",
            "system_bodies": self.system_bodies,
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
            system_bodies=d.get("system_bodies"),
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
        )


_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")


def rfc8259_escape_bytes(b: bytes) -> bytes:
    """Exact RFC-8259 (`json.dumps`) byte-level string escaping homomorphism (`\\`, `\"`, `\n`, `\r`, `\t`)."""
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
    """Constructs escape-conjugate and canonical surface tables over `CustomTikTok`."""
    phi_train = np.full(vocab_size, -1, dtype=np.int64)
    bij_lut = np.full(vocab_size, -1, dtype=np.int64)
    canon_lut = np.arange(vocab_size, dtype=np.int64)
    stats = {"n_bij_pairs": 0, "n_sec_escape": 0, "n_gutter_trans": 0}
    if not isinstance(tok, CustomTikTok):
        return phi_train, bij_lut, canon_lut, stats

    specials_set = set(tok.special_tokens.values()) | set(tok.system_bodies.values())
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


def build_rfc8259_conjugate_table(tok, vocab_size: int):
    phi_train, bij_lut, _, _ = build_transducer_conjugate_tables(tok, vocab_size)
    src_list = [i for i in range(vocab_size) if bij_lut[i] > i]
    dst_list = [int(bij_lut[i]) for i in src_list]
    return phi_train, src_list, dst_list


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
    raise FileNotFoundError(f"Could not find tokenizer.json in candidates: {candidates}")


# ==============================================================================
# Norms, Activations & Document Indexing (Inkling 2 Mini)
# ==============================================================================
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps).to(x.dtype)


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps)


def unweighted_rms_norm_f32(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps)


def rms_norm_bf16(x: torch.Tensor, w: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    return rms_norm_f32(x, w, eps).to(out_dtype)


def unweighted_rms_norm_bf16(x: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    return unweighted_rms_norm_f32(x, eps).to(out_dtype)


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


def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids [B, T] -> cu_seqlens int32 over flattened B*T tokens (new doc at window start and after eos_id)."""
    B, T = ids_2d.shape
    N = B * T
    if N == 0:
        return torch.zeros(1, dtype=torch.int32, device=ids_2d.device), 0
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.reshape(-1)).reshape(-1).to(torch.int32)
    cu = torch.cat([pos, torch.tensor([N], dtype=torch.int32, device=ids_2d.device)])
    max_len = int((cu[1:] - cu[:-1]).max())
    return cu, max_len


def doc_boundaries_and_pos_np(ids_2d: np.ndarray, eos_id: int = EOS_ID):
    """Zero-GIL pure-NumPy causal document boundary builder bit-identical to `doc_boundaries`."""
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
    """Precompute per-token document bounds, log-position scale, and 3-lag same-document masks without host sync."""
    device = cu_seqlens.device
    idx = torch.arange(n_tokens, device=device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg].contiguous()
    doc_end = cu_seqlens[seg + 1].contiguous()
    # Transient per-forward tile-bound & far-band cache on local `doc_start` (reused across all layers in `hidden`).
    _pack: dict = {}
    doc_start._split_band_pack = _pack
    doc_start._sr48_pack = _pack
    doc_pos = idx - doc_start
    log_scale = 1.0 + alpha * torch.log(((doc_pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if n_tokens > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
    same2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if n_tokens > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
    same3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if n_tokens > 3 else idx.new_zeros((0, 1), dtype=torch.float32)
    return doc_start, doc_end, log_scale, same1, same2, same3


# ==============================================================================
# Group-D Exact-Equivalence Causal Short Convolutions & Attention Primitives
# ==============================================================================
static_sconv = ISS.static_sconv
static_sconv_ds = ISS.static_sconv_triton
canon_sconv_ds = ISS.canon_sconv_triton
dynamic_sconv = ISC.dynamic_sconv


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


# ==============================================================================
# Block Attention Residuals, Cross-Pass Message Gates & Inkling2Mini Trunk
# ==============================================================================
_BLOCK_AR = IAR.block_attn_res


def message_attn_res_all(prev_normed_blocks: list, prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    p_norm = unweighted_rms_norm_f32(prev_hidden, eps)
    states = [*prev_normed_blocks, p_norm]
    D = p_norm.shape[-1]
    L_loop, Q_num, _ = queries.shape
    qf = queries.float().reshape(L_loop * Q_num, D) * (D ** -0.5)
    scores = torch.stack([F.linear(s.float(), qf) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out + probs[:, :, k:k + 1] * states[k].float().unsqueeze(1)
    out_dt = torch.bfloat16 if prev_hidden.is_cuda else prev_hidden.dtype
    return out.to(out_dt).permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    hf, mf = h.float(), m.float()
    act_dt = torch.bfloat16 if h.is_cuda else h.dtype
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(act_dt)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(act_dt)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(act_dt)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


_MSG_GATE = _msg_gate_fn


class MessageGate(nn.Module):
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


def _sliding_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    x0: torch.Tensor | None,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    q_canon_w: torch.Tensor | None,
    wk: torch.Tensor,
    k_sconv_w: torch.Tensor,
    wv: torch.Tensor,
    v_sconv_w: torch.Tensor,
    w_lex: torch.Tensor | None,
    lex_gate_1d: torch.Tensor | None,
    lex_bias_1d: torch.Tensor | None,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    w_pack_pre: torch.Tensor | None,
    kv_sconv_pre: torch.Tensor | None,
    doc_start: torch.Tensor,
    same_qkv_in: bool,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    lex_gd: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    qh = H * hd
    kv_d = KV * hd
    rel_d = H * d_rel

    if same_qkv_in:
        w_pack = (
            w_pack_pre
            if (w_pack_pre is not None and w_pack_pre.dtype == dt)
            else torch.cat([wq, wk, wv, wsink, wrel], dim=0).to(dt)
        )
        packed = F.linear(q_in, w_pack)
        q_raw_2d = packed[:, :qh]
        k_raw = packed[:, qh:qh + kv_d]
        v_raw = packed[:, qh + kv_d:qh + 2 * kv_d]
        sinks = packed[:, qh + 2 * kv_d:qh + 2 * kv_d + H].float()
        rel_raw = packed[:, qh + 2 * kv_d + H:].view(N, H, d_rel)
    else:
        packed = None
        q_raw_2d = F.linear(q_in, wq.to(dt))
        k_raw = F.linear(k_in, wk.to(dt))
        v_raw = F.linear(v_in, wv.to(dt))
        sinks = F.linear(q_in, wsink.to(dt)).float()
        rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)

    if q_canon_w is not None:
        q_raw_2d = canon_sconv_ds(q_raw_2d, q_canon_w, doc_start)
    q = scaled_l2_clip(q_raw_2d.view(N, H, hd), q_scale.view(H, hd), qk_clip)

    if w_lex is not None and x0 is not None:
        ve = F.linear(x0, w_lex.to(dt)).view(N, KV, hd)
        sig = torch.sigmoid(
            F.linear(v_in[:, :lex_gd].float(), lex_gate_1d.view(KV, lex_gd).float(), lex_bias_1d.float())
        )
        v_raw = (
            (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1) * v_raw.view(N, KV, hd)
            + (2.0 * sig).to(dt).unsqueeze(-1) * ve
        ).reshape(N, kv_d)
        kv_raw = torch.cat([k_raw, v_raw], dim=-1)
    elif packed is not None:
        kv_raw = packed[:, qh:qh + 2 * kv_d]
    else:
        kv_raw = torch.cat([k_raw, v_raw], dim=-1)

    kv_w = kv_sconv_pre if kv_sconv_pre is not None else torch.cat([k_sconv_w, v_sconv_w], dim=2)
    kv_conv = static_sconv_ds(kv_raw, kv_w, doc_start)
    k = l2_clip(kv_conv[:, :kv_d].view(N, KV, hd), qk_clip)
    v = unweighted_rms_norm_f32(kv_conv[:, kv_d:].view(N, KV, hd), eps).to(dt)

    rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks


def _full_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    x0: torch.Tensor | None,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    q_canon_w: torch.Tensor | None,
    wk: torch.Tensor,
    k_static_w: torch.Tensor,
    k_wproj: torch.Tensor,
    wv: torch.Tensor,
    v_static_w: torch.Tensor,
    v_wproj: torch.Tensor,
    w_lex: torch.Tensor | None,
    lex_gate_1d: torch.Tensor | None,
    lex_bias_1d: torch.Tensor | None,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    w_qrs_pre: torch.Tensor | None,
    log_scale: torch.Tensor,
    doc_start: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    lex_gd: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    qh = H * hd
    kv_d = KV * hd
    ls = log_scale[:, None, None]

    w_qrs = (
        w_qrs_pre
        if (w_qrs_pre is not None and w_qrs_pre.dtype == dt)
        else torch.cat([wq, wsink, wrel], dim=0).to(dt)
    )
    qrs = F.linear(q_in, w_qrs)
    q_raw_2d = qrs[:, :qh]
    sinks = qrs[:, qh:qh + H].float()
    rel_raw = qrs[:, qh + H:].view(N, H, d_rel)

    if q_canon_w is not None:
        q_raw_2d = canon_sconv_ds(q_raw_2d, q_canon_w, doc_start)
    q = (scaled_l2_clip(q_raw_2d.view(N, H, hd), q_scale.view(H, hd), qk_clip).float() * ls).to(dt)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    if w_lex is not None and x0 is not None:
        ve = F.linear(x0, w_lex.to(dt)).view(N, KV, hd)
        sig = torch.sigmoid(
            F.linear(v_in[:, :lex_gd].float(), lex_gate_1d.view(KV, lex_gd).float(), lex_bias_1d.float())
        )
        v_raw = (
            (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1) * v_raw.view(N, KV, hd)
            + (2.0 * sig).to(dt).unsqueeze(-1) * ve
        ).reshape(N, kv_d)
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)
    return q, k, v, rel_states, sinks


def _attn_out_and_sconv(
    attn_out: torch.Tensor,
    q_in: torch.Tensor,
    wo_gate: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    post_attn_scale,
    doc_start: torch.Tensor,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
    out_f = static_sconv_ds(proj, pa_sconv_w, doc_start).float()
    if post_attn_scale is not None:
        out_f = out_f * post_attn_scale.float()
    return out_f


def _mlp_and_sconv(
    mlp_in: torch.Tensor,
    ln_w: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    w_gu_pre: torch.Tensor | None,
    canon_gate_w: torch.Tensor | None,
    canon_up_w: torch.Tensor | None,
    pm_sconv_w: torch.Tensor,
    post_mlp_scale,
    doc_start: torch.Tensor,
    canon_gain: float,
    gate_cap: float,
    up_cap: float,
    eps: float,
):
    dt = torch.bfloat16 if mlp_in.is_cuda else torch.float32
    h_mlp = rms_norm_f32(mlp_in, ln_w, eps).to(dt)
    I = wg.shape[0]
    w_gu = (
        w_gu_pre
        if (w_gu_pre is not None and w_gu_pre.dtype == dt)
        else torch.cat([wg, wu], dim=0).to(dt)
    )
    gu = F.linear(h_mlp, w_gu)
    if canon_gate_w is not None and canon_up_w is not None:
        act = ICS.canond_swiglu_packed(
            gu,
            canon_gate_w * canon_gain, canon_up_w * canon_gain,
            doc_start, gate_cap, up_cap,
        )
    else:
        gate = gu[:, :I].float()
        up = gu[:, I:].float()
        act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(dt)
    out = F.linear(act, wd.to(dt))
    out_f = static_sconv_ds(out, pm_sconv_w, doc_start).float()
    if post_mlp_scale is not None:
        out_f = out_f * post_mlp_scale.float()
    return out_f


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv


def compile_blocks(**kw):
    """Compile the fixed-shape dense projection/norm/short-conv/gate stages; Triton attention runs directly."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)


class HydraMSConvSource(nn.Module):
    """Pure `<eos>`-isolated `{4, 8, 12}`-tap multi-scale causal depthwise conv injecting 3 normed BlockAttnRes sources."""

    def __init__(self, hidden: int, eps: float):
        super().__init__()
        self.hidden = int(hidden)
        self.eps = float(eps)
        self.taps24 = nn.Parameter(torch.zeros(24, 1, hidden))
        self.ln_w = nn.Parameter(torch.ones(3, 1, hidden))

    @torch.no_grad()
    def init_weights(self, seed: int, sconv_std: float = 0.02):
        dev = self.taps24.device
        g_hy = torch.Generator(device=dev).manual_seed(int(seed) + 55555)
        z = torch.empty_like(self.taps24)
        nn.init.trunc_normal_(z, 0.0, 1.0, -3.0, 3.0, generator=g_hy)
        z.mul_(float(sconv_std))
        for off, K in ((0, 4), (4, 8), (12, 12)):
            z[off].fill_(1.0)
            for lag in range(1, K):
                z[off + lag].add_(0.5 ** lag)
        self.taps24.copy_(z)
        self.ln_w.fill_(1.0)

    def forward(self, x0: torch.Tensor, doc_start: torch.Tensor, out_dtype: torch.dtype) -> list[torch.Tensor]:
        raw3 = IHM.hydra_msconv(x0, self.taps24, doc_start)
        D = self.hidden
        return [
            rms_norm_bf16(raw3[:, 0:D], self.ln_w[0, 0], self.eps, out_dtype),
            rms_norm_bf16(raw3[:, D:2 * D], self.ln_w[1, 0], self.eps, out_dtype),
            rms_norm_bf16(raw3[:, 2 * D:3 * D], self.ln_w[2 * 1, 0], self.eps, out_dtype),
        ]


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        full_off = int(c.get("full_attn_offset", 3)) % 6
        self.is_sliding = (layer_idx % 6 != full_off)
        self.is_loop_layer = (int(c.get("loop_num_passes", 1)) > 1) and (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.reset_boundary = bool(c.get("reset_boundary", True))
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.fourier_rel_near = int(c.get("fourier_rel_near", 64))
        self.fourier_rel_freqs = int(c.get("fourier_rel_freqs", 32))
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]
        self.canon_gain = float(c.get("canon_d_gain", 3.0))

        lex_every = int(c.get("lexmix_every", 0))
        self.has_lexmix = bool(c.get("use_lexmix_v", False)) and (
            (not self.is_sliding) if lex_every <= 0 else (((layer_idx + 1) % lex_every) == 0)
        )
        self.lex_gd = max(1, min(D, int(c.get("lexmix_gate_dim", 32))))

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
        if bool(c.get("use_q_canon", False)):
            self.q_canon = nn.Parameter(torch.zeros(sconv, 1, H * hd))
        else:
            self.register_parameter("q_canon", None)
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        if self.has_lexmix:
            self.lexmix_proj = nn.Linear(D, KV * hd, bias=False)
            self.lexmix_gate_1d = nn.Parameter(torch.zeros(KV * self.lex_gd))
            self.lexmix_bias_1d = nn.Parameter(torch.full((KV,), float(c.get("lexmix_bias_init", -1.5))))
        else:
            self.lexmix_proj = None
            self.register_parameter("lexmix_gate_1d", None)
            self.register_parameter("lexmix_bias_1d", None)
        if self.is_sliding:
            self.k_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
        else:
            self.k_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.k_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
            self.v_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
        self.o_gate_proj = nn.Linear(D, H * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.sink_proj = nn.Linear(D, H, bias=False)
        self.rel_linear = nn.Linear(D, H * d_rel, bias=False)
        self.rel_scale = nn.Parameter(torch.ones(H * d_rel))
        self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False)

        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        if bool(c.get("use_sublayer_scale", True)):
            self.post_attn_scale = nn.Parameter(torch.full((D,), float(c.get("attn_scale_init", 2.0))))
            self.post_mlp_scale = nn.Parameter(torch.full((D,), float(c.get("mlp_scale_init", 0.5))))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)

        if bool(c.get("use_boundary_msar", False)) and self.is_block_boundary:
            self.msar_w12 = nn.Parameter(torch.zeros(12, 1, D))
        else:
            self.register_parameter("msar_w12", None)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)
        if bool(c.get("use_canon_d", False)):
            self.canon_gate_w = nn.Parameter(torch.zeros(sconv, 1, I))
            self.canon_up_w = nn.Parameter(torch.zeros(sconv, 1, I))
        else:
            self.register_parameter("canon_gate_w", None)
            self.register_parameter("canon_up_w", None)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

        self._w_slide_pack_bf16 = None
        self._kv_sconv_pair = None
        self._w_full_qrs_bf16 = None
        self._w_gu_bf16 = None

    @torch.no_grad()
    def clear_packed_buffers(self):
        self._w_slide_pack_bf16 = None
        self._kv_sconv_pair = None
        self._w_full_qrs_bf16 = None
        self._w_gu_bf16 = None

    @torch.no_grad()
    def refresh_packed_buffers(self):
        dev = self.q_proj.weight.device
        if dev.type != "cuda":
            self.clear_packed_buffers()
            return
        if self.is_sliding:
            self._w_slide_pack_bf16 = torch.cat(
                [self.q_proj.weight, self.k_proj.weight, self.v_proj.weight, self.sink_proj.weight, self.rel_linear.weight],
                dim=0,
            ).to(torch.bfloat16).contiguous()
            self._kv_sconv_pair = torch.cat([self.k_sconv, self.v_sconv], dim=2).contiguous()
            self._w_full_qrs_bf16 = None
        else:
            self._w_full_qrs_bf16 = torch.cat(
                [self.q_proj.weight, self.sink_proj.weight, self.rel_linear.weight], dim=0
            ).to(torch.bfloat16).contiguous()
            self._w_slide_pack_bf16 = None
            self._kv_sconv_pair = None
        self._w_gu_bf16 = torch.cat([self.gate_proj.weight, self.up_proj.weight], dim=0).to(torch.bfloat16).contiguous()

    def _pre(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, x0_lex = meta
        dtype = hidden_states.dtype
        w_lex = self.lexmix_proj.weight if self.lexmix_proj is not None else None
        if self.is_sliding:
            h_in = hidden_states if self.attn_res_query is None else _BLOCK_AR(
                normed_blocks, hidden_states, self.attn_res_query, self.eps
            )
            if messages is None:
                q_in = k_in = v_in = rms_norm_bf16(h_in, self.input_layernorm, self.eps, dtype)
            else:
                qm, km, vm, mm = messages
                q_in = rms_norm_bf16(self.q_msg_gate(h_in, qm), self.input_layernorm, self.eps, dtype)
                k_in = rms_norm_bf16(self.k_msg_gate(h_in, km), self.input_layernorm, self.eps, dtype)
                v_in = rms_norm_bf16(self.v_msg_gate(h_in, vm), self.input_layernorm, self.eps, dtype)
            q, k, v, rel_states, sinks = _SLIDE_PRE(
                q_in, k_in, v_in, x0_lex,
                self.q_proj.weight, self.q_scale, self.q_canon,
                self.k_proj.weight, self.k_sconv,
                self.v_proj.weight, self.v_sconv,
                w_lex, self.lexmix_gate_1d, self.lexmix_bias_1d,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                None if self.training else self._w_slide_pack_bf16,
                None if self.training else self._kv_sconv_pair,
                doc_start,
                messages is None,
                self.H, self.KV, self.hd, self.d_rel, self.lex_gd, self.qk_clip, self.rel_clip, self.eps,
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
            q_in = rms_norm_bf16(qh, self.q_input_layernorm, self.eps, dtype)
            k_in = rms_norm_bf16(kh, self.k_input_layernorm, self.eps, dtype)
            v_in = rms_norm_bf16(vh, self.v_input_layernorm, self.eps, dtype)
            q, k, v, rel_states, sinks = _FULL_PRE(
                q_in, k_in, v_in, x0_lex,
                self.q_proj.weight, self.q_scale, self.q_canon,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                w_lex, self.lexmix_gate_1d, self.lexmix_bias_1d,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                None if self.training else self._w_full_qrs_bf16,
                log_scale, doc_start, same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.lex_gd, self.qk_clip, self.rel_clip, self.eps,
            )
        return q, k, v, rel_states, sinks, q_in

    def _attn(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, rel_states: torch.Tensor, sinks: torch.Tensor, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, _ = meta
        if _HAS_TRITON and q.is_cuda:
            if self.fourier_rel_near > 0:
                return IAF.inkling_attn_fourier(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                    self.fourier_rel_near, self.fourier_rel_freqs,
                )
            return SBA.inkling_split_band_attn(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
            )
        w_rel = (
            IAF.projected_rel_proj(self.rel_proj.weight, self.fourier_rel_near, self.fourier_rel_freqs)
            if self.fourier_rel_near > 0
            else self.rel_proj.weight
        )
        return inkling_attn_ref(
            q, k, v, rel_states, w_rel, sinks,
            cu_seqlens, self.is_sliding, self.window, self.rel_ext,
        )

    def _post(
        self,
        attn_out: torch.Tensor,
        q_in: torch.Tensor,
        hidden_states: torch.Tensor,
        normed_blocks: list,
        messages,
        meta,
    ):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, _ = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states
        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, self.post_attn_scale, doc_start,
        )
        if self.is_block_boundary:
            br_src = IMS.msar12_conv(block_residual, self.msar_w12, doc_start) if self.msar_w12 is not None else block_residual
            normed_br = unweighted_rms_norm_bf16(br_src, self.eps, dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32 if self.reset_boundary else (block_residual.float() + a_f32)
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
        if messages is not None:
            m_in = self.mlp_msg_gate(m_in, messages[3])

        m_f32 = _MLP_POST(
            m_in, self.post_attention_layernorm,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
            None if self.training else self._w_gu_bf16,
            self.canon_gate_w, self.canon_up_w,
            self.post_mlp_sconv, self.post_mlp_scale, doc_start,
            self.canon_gain, self.gate_cap, self.up_cap, self.eps,
        )
        return (residual + m_f32).to(dtype), normed_br

    def forward_split_ckpt(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
        """Split checkpointing (`sr-71`): checkpoint `_pre` and `_post`, never replay `_attn` (`24` attn fwds vs `42`)."""
        q, k, v, rel_states, sinks, q_in = grad_ckpt(
            self._pre, hidden_states, normed_blocks, messages, meta, use_reentrant=False
        )
        attn_out = self._attn(q, k, v, rel_states, sinks, meta)
        return grad_ckpt(
            self._post, attn_out, q_in, hidden_states, normed_blocks, messages, meta, use_reentrant=False
        )

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
        q, k, v, rel_states, sinks, q_in = self._pre(hidden_states, normed_blocks, messages, meta)
        attn_out = self._attn(q, k, v, rel_states, sinks, meta)
        return self._post(attn_out, q_in, hidden_states, normed_blocks, messages, meta)


class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(CONFIG)
        self.c.update(c)
        assert self.c["loop_num_passes"] >= 1
        if self.c["loop_num_passes"] > 1:
            assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
            assert (
                self.c["loop_end"] > self.c["loop_start"]
                and self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
            )
        D = self.c["hidden"]
        num_loop = max(0, self.c["loop_end"] - self.c["loop_start"])
        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        if bool(self.c.get("use_smear", True)):
            self.smear_proj = nn.Parameter(torch.zeros(D))
            self.smear_bias = nn.Parameter(torch.full((1,), float(self.c.get("smear_bias_init", -2.0))))
        else:
            self.register_parameter("smear_proj", None)
            self.register_parameter("smear_bias", None)
        if bool(self.c.get("use_hydra_source", False)):
            self.hydra_source = HydraMSConvSource(D, float(self.c["eps"]))
        else:
            self.hydra_source = None
        self.use_lexmix_v = bool(self.c.get("use_lexmix_v", False))
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        if self.c["loop_num_passes"] > 1 and num_loop > 0:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)
        if bool(self.c.get("use_head_prior_bias", True)):
            self.register_buffer("head_prior_bias", torch.zeros(self.c["vocab"], dtype=torch.float32))
        else:
            self.register_buffer("head_prior_bias", None)
        if bool(self.c.get("use_id_inv_tau", False)):
            self.register_buffer("id_inv_tau", torch.ones(self.c["vocab"], dtype=torch.float32))
        else:
            self.register_buffer("id_inv_tau", None, persistent=False)
        self.register_buffer("logit_scale", torch.ones((), dtype=torch.float32))
        self.surface_rows = None
        self.head_surface_rows = None
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))

    @torch.no_grad()
    def clear_packed_buffers(self):
        for blk in self.layers:
            blk.clear_packed_buffers()

    @torch.no_grad()
    def refresh_packed_buffers(self):
        for blk in self.layers:
            blk.refresh_packed_buffers()

    def set_dropout(self, emb_p: float = 0.0):
        self.emb_drop_p = max(0.0, float(emb_p))

    def set_surface_rows(self, srows, head_srows=None):
        self.surface_rows = srows
        self.head_surface_rows = srows if head_srows is None else head_srows

    @torch.no_grad()
    def fold_dualsurf_and_bake_tau_(self, inv_tau: float = 1.0):
        if self.surface_rows is not None:
            LEX.fold_surface_rows_(self.embed.weight.data, self.surface_rows)
            self.surface_rows = None
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.lm_head.weight.data, self.head_surface_rows)
            self.head_surface_rows = None
        s = float(inv_tau)
        if abs(s - 1.0) > 1e-6:
            if str(self.c.get("readout_mode", "linear_mb")) == "tanh30":
                self.logit_scale.mul_(s)
            else:
                self.lm_head.weight.data.mul_(s)
                if self.head_prior_bias is not None:
                    self.head_prior_bias.data.mul_(s)

    @torch.no_grad()
    def init_weights(self, seed: int, indep_head: bool | None = None):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def tn(shape, gen=g):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=gen)

        D = self.c["hidden"]
        sconv_std = self.c.get("sconv_init_std", 0.02)
        use_indep_head = bool(self.c.get("indep_head", True)) if indep_head is None else bool(indep_head)
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        if use_indep_head:
            g_h = torch.Generator(device=self.embed.weight.device).manual_seed(seed + 10007)
            z_h = tn(self.lm_head.weight.shape, gen=g_h)
            self.lm_head.weight.copy_(z_h / math.sqrt(D))
        else:
            self.lm_head.weight.copy_(z / math.sqrt(D))

        self.embed_norm.fill_(1.0)
        if self.smear_proj is not None:
            self.smear_proj.zero_()
            self.smear_bias.fill_(float(self.c.get("smear_bias_init", -2.0)))
        if self.hydra_source is not None:
            self.hydra_source.init_weights(seed, sconv_std)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()
        if self.head_prior_bias is not None:
            self.head_prior_bias.zero_()
        if self.id_inv_tau is not None:
            self.id_inv_tau.fill_(1.0)
        self.logit_scale.fill_(1.0)

        a_init = float(self.c.get("attn_scale_init", 2.0))
        m_init = float(self.c.get("mlp_scale_init", 0.5))
        lex_b_init = float(self.c.get("lexmix_bias_init", -1.5))
        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear) and (m is not blk.lexmix_proj):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if blk.lexmix_proj is not None:
                g_lex = torch.Generator(device=self.embed.weight.device).manual_seed(seed + 77777 + blk.layer_idx)
                z_lex = tn(blk.lexmix_proj.weight.shape, gen=g_lex)
                blk.lexmix_proj.weight.copy_(z_lex / math.sqrt(blk.lexmix_proj.weight.shape[1]))
                blk.lexmix_gate_1d.zero_()
                blk.lexmix_bias_1d.fill_(lex_b_init)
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
            if blk.q_canon is not None:
                blk.q_canon.zero_()
            blk.rel_scale.fill_(1.0)
            blk.post_attn_sconv.copy_(tn(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn(blk.post_mlp_sconv.shape) * sconv_std)
            if blk.post_attn_scale is not None:
                blk.post_attn_scale.fill_(a_init)
            if blk.post_mlp_scale is not None:
                blk.post_mlp_scale.fill_(m_init)
            if blk.msar_w12 is not None:
                blk.msar_w12.zero_()
                for r in range(1, 12):
                    blk.msar_w12[r].fill_(0.5 ** r)
            if blk.canon_gate_w is not None:
                blk.canon_gate_w.zero_()
                blk.canon_up_w.zero_()

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        non_emb = total - emb - head
        loop_s, loop_e, n_passes = self.c["loop_start"], self.c["loop_end"], self.c["loop_num_passes"]
        if n_passes > 1 and loop_e > loop_s:
            loop_layer_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
            msg_gate_params = sum(
                p.numel()
                for blk in self.layers[loop_s:loop_e]
                if blk.is_loop_layer
                for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate)
                for p in g.parameters()
            )
            mq_num = self.message_queries.numel() if self.message_queries is not None else 0
            logical_non_emb = (
                (non_emb - msg_gate_params - mq_num)
                + max(0, n_passes - 1) * (loop_layer_params + mq_num)
            )
        else:
            logical_non_emb = non_emb
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head,
            embed_plus_head_params=emb + head,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
            logical_non_embed_activations=logical_non_emb,
        )

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16 (CUDA) or fp32 (CPU)."""
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, ids.numel(), self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )

        if self.surface_rows is not None:
            x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
            x_emb = self.embed(ids)
        if self.training and self.emb_drop_p > 0.0:
            x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)
        work_dt = torch.bfloat16 if x_emb.is_cuda else torch.float32
        hidden_states = rms_norm_f32(x_emb, self.embed_norm, eps)
        if self.smear_proj is not None and hidden_states.shape[0] > 0:
            smear_cap = float(self.c.get("smear_cap", 0.20))
            g_sm = smear_cap * torch.sigmoid(
                F.linear(hidden_states.to(work_dt), self.smear_proj.unsqueeze(0).to(work_dt)).float()
                + self.smear_bias.float()
            )
            if hidden_states.shape[0] > 1:
                prev = F.pad(hidden_states[:-1] * same1, (0, 0, 1, 0))
            else:
                prev = torch.zeros_like(hidden_states)
            hidden_states = (1.0 - g_sm) * hidden_states + g_sm * prev
        hidden_states = hidden_states.to(work_dt)
        x0_lex = hidden_states if self.use_lexmix_v else None
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, x0_lex)
        normed_blocks: list = (
            self.hydra_source(hidden_states, doc_start, work_dt)
            if self.hydra_source is not None
            else []
        )

        if n_passes == 1:
            ckpt_s = int(self.c.get("ckpt_start", 0))
            ckpt_e = int(self.c.get("ckpt_end", 0))
            full_ckpt = bool(self.c.get("checkpoint_loop", False))
            use_ckpt = torch.is_grad_enabled() and (full_ckpt or ckpt_e > ckpt_s)
            c_lo = ckpt_s if ckpt_e > ckpt_s else (0 if full_ckpt else len(self.layers))
            c_hi = ckpt_e if ckpt_e > ckpt_s else (len(self.layers) if full_ckpt else 0)
            for li, blk in enumerate(self.layers):
                if use_ckpt and (c_lo <= li < c_hi):
                    new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, None, meta)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h
        else:
            loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]
            for blk in self.layers[:loop_start]:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

            pre_loop_hidden = hidden_states
            pre_loop_blocks = list(normed_blocks)
            num_pre_loop_blocks = len(pre_loop_blocks)
            use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_loop", True))

            for blk in self.layers[loop_start:loop_end]:
                if use_ckpt:
                    new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, None, meta)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

            for _ in range(1, n_passes):
                prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
                prev_hidden = hidden_states
                hidden_states = pre_loop_hidden
                normed_blocks = list(pre_loop_blocks)
                all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
                for li, blk in enumerate(self.layers[loop_start:loop_end]):
                    msgs_i = all_msgs[li].unbind(0)
                    if use_ckpt:
                        new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, msgs_i, meta)
                    else:
                        new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta)
                    if nbr is not None:
                        normed_blocks = [*normed_blocks, nbr]
                    hidden_states = new_h

            for blk in self.layers[loop_end:]:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        out_dt = torch.bfloat16 if hidden_states.is_cuda else torch.float32
        h_final = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return rms_norm_bf16(h_final, self.norm, eps, out_dt)


# ==============================================================================
# Spec 8.2 Inference Wrapper & Meta-Device Checkpoint Loader
# ==============================================================================
class _M:
    """Spec 8.2 pure static causal LM wrapper (zero cross-window or cross-session state)."""

    def __init__(self, model: Inkling2Mini, tok, device: torch.device, context: int, num_passes=None):
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.num_passes = num_passes
        self._is_custom = isinstance(tok, CustomTikTok)
        self._readout_mode = str(model.c.get("readout_mode", "linear_mb"))
        self._softcap = float(model.c.get("readout_softcap", 30.0))
        w = (
            LEX.compose_vocab(model.lm_head.weight.detach(), model.head_surface_rows)
            if model.head_surface_rows is not None
            else model.lm_head.weight.detach()
        )
        self._head_bf16 = w.to(torch.bfloat16).contiguous() if self.device.type == "cuda" else None
        b = model.head_prior_bias.detach() if model.head_prior_bias is not None else None
        self._bias_fp32 = b.to(device=self.device, dtype=torch.float32).contiguous() if b is not None else None
        id_tau = (
            model.id_inv_tau.detach()
            if (model.id_inv_tau is not None and model.id_inv_tau.numel() > 0)
            else None
        )
        if id_tau is not None and float((id_tau.float() - 1.0).abs().max().item()) <= 1e-6:
            id_tau = None
        self._id_inv_tau = id_tau.to(device=self.device, dtype=torch.float32).contiguous() if id_tau is not None else None

    def eval(self):
        self.model.eval()
        return self

    def tokenize(self, text: str):
        if self._is_custom:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def token_offsets(self, text: str):
        if self._is_custom:
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    def detokenize(self, ids):
        if self._is_custom:
            return self.tok.decode(ids)
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        if B * T == 0:
            return torch.empty((B, T, int(self.model.c["vocab"])), dtype=torch.float32, device=self.device)
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        flat_ids = ids.reshape(-1)
        h = self.model.hidden(flat_ids, cu, mx, num_passes=self.num_passes)
        N = h.shape[0]
        lscale = float(self.model.logit_scale.item())
        use_tanh = (self._readout_mode == "tanh30")
        cap = self._softcap
        inv_cap = 1.0 / cap
        post_tau = self._id_inv_tau.index_select(0, flat_ids) if self._id_inv_tau is not None else None

        if self._head_bf16 is not None and h.dtype == torch.bfloat16:
            V = self._head_bf16.shape[0]
            W_t = self._head_bf16.t()
            out_2d = torch.empty((N, V), device=h.device, dtype=torch.float32)
            chunk = 8192
            for i in range(0, N, chunk):
                m = min(chunk, N - i)
                sl = out_2d[i:i + m]
                torch.mm(h[i:i + m], W_t, out_dtype=torch.float32, out=sl)
                if use_tanh:
                    sl.mul_(inv_cap).tanh_().mul_(cap)
                if self._bias_fp32 is not None:
                    sl.add_(self._bias_fp32)
                if abs(lscale - 1.0) > 1e-6:
                    sl.mul_(lscale)
                if post_tau is not None:
                    sl.mul_(post_tau[i:i + m].unsqueeze(-1))
            return out_2d.view(B, T, V)

        W = (
            LEX.compose_vocab(self.model.lm_head.weight, self.model.head_surface_rows).float()
            if self.model.head_surface_rows is not None
            else self.model.lm_head.weight.float()
        )
        raw = F.linear(h.float(), W)
        if use_tanh:
            raw = cap * torch.tanh(raw * inv_cap)
        if self._bias_fp32 is not None:
            raw = raw + self._bias_fp32.to(raw.device)
        if abs(lscale - 1.0) > 1e-6:
            raw = raw * lscale
        if post_tau is not None:
            raw = raw * post_tau.to(raw.device).unsqueeze(-1)
        return raw.view(B, T, -1)


_BF16_PRECAST_SUFFIXES = (
    ".q_proj.weight",
    ".k_proj.weight",
    ".v_proj.weight",
    ".lexmix_proj.weight",
    ".sink_proj.weight",
    ".rel_linear.weight",
    ".o_gate_proj.weight",
    ".o_proj.weight",
    ".gate_proj.weight",
    ".up_proj.weight",
    ".down_proj.weight",
)


def load(out_dir: str, device, num_passes=None):
    dev = torch.device(device)
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CustomTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)

    with torch.device("meta"):
        model = Inkling2Mini(cfg["model"])
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev, weights_only=True)
    if "logit_scale" not in sd:
        sd["logit_scale"] = torch.ones((), device=dev, dtype=torch.float32)
    if bool(cfg["model"].get("use_id_inv_tau", False)) and "id_inv_tau" not in sd:
        sd["id_inv_tau"] = torch.ones(int(cfg["model"]["vocab"]), device=dev, dtype=torch.float32)
    if dev.type == "cuda":
        for k, v in list(sd.items()):
            if k.endswith(_BF16_PRECAST_SUFFIXES) and v.dtype == torch.float32:
                sd[k] = v.to(torch.bfloat16)
    model.load_state_dict(sd, strict=True, assign=True)
    model.eval()
    model.refresh_packed_buffers()
    return _M(model, tok, dev, int(cfg["model"]["seq_len"]), num_passes=num_passes)
