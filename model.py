"""Pure-Static Scaled D=1024 Inkling 2 Mini Trunk + Group D SM90 6-Kernel Stack + Split-Attention Loop Checkpointing
+ IsoHomoCopyTikTok (with SystemBodyMacro) + Compile-Away DualSurface + Meta-Device Fast Load (zero TTA, zero copy/pointer add-ons).

Architecture starts faithfully from `/opt/start/arch/inkling_2_mini/` (owner directive 2026-12-02 08:00 UTC):
  - 12 physical layers with a weight-shared 6-layer core looped 3x (`3 + 6x3 + 3 = 24` logical visits),
  - 5:1 sliding-window-1024 : full-32K attention (`layers 5, 11` full -> 4 global visits `5, 11, 17, 23` + 20 local visits),
  - Causal 4-tap `<eos>`-isolated short convolutions (`static_sconv` on sliding K/V + post-attn/MLP; `dynamic_sconv` on full K/V),
  - Input-conditioned 1,024-tap relative-lag bias (`d_rel = 16 -> rel_extent = 1024`) + learned attention sinks + L2 QK/Rel clip,
  - Block Attention Residual (`n_layers_per_attn_res_block = 3`) + Cross-Pass `MessageGate` (`rank = 32`),
  - Group D exact-equivalence drop-ins: `docmeta`, `ordered_mix`, `inkling_attnres`, `inkling_sconv`, `inkling_attn_fused`
    (with step-cached `precompute_step_bounds`), and Split-Attention Loop Checkpointing (`42 -> 24` attention fwds/step).
"""
import base64
import contextlib
import json
import math
import os
import re
import sys

_SUBMISSION_DIR = os.path.dirname(os.path.abspath(__file__))
if _SUBMISSION_DIR not in sys.path:
    sys.path.insert(0, _SUBMISSION_DIR)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_ckpt

import docmeta as _docmeta_mod
import inkling_attn_fused as _attn_fused_mod
from inkling_attn_fourier import projected_rel_proj as _projected_rel_proj
try:
    from inkling_attn_fourier import inkling_attn_fourier as _attn_fourier_fn
    from inkling_split_band_attn import inkling_split_band_attn as _attn_split_fn
except ImportError:
    _attn_fourier_fn = None
    _attn_split_fn = None
import inkling_attnres as _attnres_mod
import inkling_canond_swiglu as _canond_swiglu_mod
import inkling_msar12 as _msar12_mod
import inkling_sconv as _sconv_mod
import inkling_static_sconv as _static_sconv_mod
import ordered_mix as _ordered_mix_mod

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
    "/data/tokenizer/tokenizer.json",
    "/task/tokenizer/tokenizer.json",
)

SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"

CONFIG = dict(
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
    swa_period=6,
    full_attn_offset=3,
    d_rel=16,
    rel_extent=1024,
    fourier_rel_near=64,
    fourier_rel_freqs=32,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,
    rel_l2_clip_threshold=8.0,
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=3,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=3,
    loop_end=18,
    loop_num_passes=1,
    loop_gate_rank=32,
    checkpoint_loop=False,
    loop_ckpt_mode="none",
    use_smear=True,
    sublayer_scale=False,
    attn_scale_init=2.0,
    mlp_scale_init=0.5,
    mlp_down_radius_scale=1.0,
    use_boundary_msar=False,
    use_canon_d=False,
    x0_mlp_anchor=False,
    x0_mlp_init=0.08,
    ar_reset_boundary=True,
    head_bias_mode="none",  # "none" | "fixed_lse0" | "learn_lse0"
    logit_softcap_mode="none",  # "none" | "pre_tanh30" | "pre_tanh20" | "post_asym23"
    post_inv_tau=1.0,
    post_bias_delta=0.0,
    id_inv_tau_mode="none",  # "none" | "post_logit"
    use_xsa_full=False,
    ngram_inject="none",  # "none" | "source"
    ngram_canon=True,
    ngram_rows=16384,
    ngram_dim=64,
    ngram_heads=2,
    ngram_init_std=0.01,
    ngram_proj_std=0.02,
    ngram_drop=0.10,
    indep_head=False,
    emb_sqrtD=False,
    use_pve6=False,
    pve_layers=(1, 3, 5, 7, 9, 11),
    pve_gate_dim=32,
    dense_ve_mode="none",
    eps=1e-6,
    seq_len=32768,
)


# --------------------------------------------------------------------------------------------- Tokenizer & Lexical LUTs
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
        for body, idx in self.system_bodies.items():
            pb[idx] = body.encode("utf-8")
        self._header_ids = self._enc.encode(SYSTEM_HEADER, allowed_special="all")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        char_len = [-1] * self.vocab_size
        ps = [None] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                s = b.decode("utf-8")
                ps[idx] = s
                char_len[idx] = len(s)
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len
        self.ps = ps

    def _split_system(self, text: str):
        if not self.system_bodies:
            return [], text
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if text.startswith(SYSTEM_HEADER, start):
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
        if not self.system_bodies:
            return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")
        pref, rest = zip(*(self._split_system(t) for t in texts))
        tails = self._enc.encode_batch(list(rest), num_threads=max(1, int(num_threads)), allowed_special="all")
        return [p + t for p, t in zip(pref, tails)]

    def decode(self, ids) -> str:
        n = len(ids)
        if n == 0:
            return ""
        ps = self.ps
        if n == 1:
            s0 = ps[int(ids[0])]
            if s0 is not None:
                return s0
        elif n == 2:
            s0 = ps[int(ids[0])]
            if s0 is not None:
                s1 = ps[int(ids[1])]
                if s1 is not None:
                    return s0 + s1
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
            "system_bodies": self.system_bodies,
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
            system_bodies=d.get("system_bodies"),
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


# --------------------------------------------------------------------------------------------- Document Boundaries
def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    B, T = ids_2d.shape
    N = B * T
    dev = ids_2d.device
    if N == 0:
        return torch.zeros(1, dtype=torch.int32, device=dev), 0
    starts = torch.zeros(B, T, dtype=torch.bool, device=dev)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.reshape(-1)).reshape(-1).to(torch.int32)
    cu = torch.cat([pos, torch.tensor([N], dtype=torch.int32, device=dev)])
    max_len = int((cu[1:] - cu[:-1]).max())
    return cu, max_len


def doc_boundaries_and_pos(ids_2d, eos_id: int = EOS_ID):
    """ids [B, T] -> (cu_seqlens int32, max_len int, pos_ids long [B*T], doc_keep bool [B*T])."""
    B, T = ids_2d.shape
    N = B * T
    dev = ids_2d.device
    if N == 0:
        return (
            torch.zeros(1, dtype=torch.int32, device=dev),
            0,
            torch.zeros(0, dtype=torch.long, device=dev),
            torch.zeros(0, dtype=torch.bool, device=dev),
        )
    starts = torch.zeros(B, T, dtype=torch.bool, device=dev)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    s_flat = starts.reshape(-1)
    pos_starts = torch.nonzero(s_flat).reshape(-1)
    cu = torch.cat([pos_starts.to(torch.int32), torch.tensor([N], dtype=torch.int32, device=dev)])
    max_len = int((cu[1:] - cu[:-1]).max())
    seg_id = torch.cumsum(s_flat.to(torch.long), dim=0) - 1
    pos_ids = torch.arange(N, dtype=torch.long, device=dev) - pos_starts[seg_id]
    doc_keep = ~s_flat
    return cu, max_len, pos_ids, doc_keep


def doc_boundaries_and_pos_np(ids_2d: np.ndarray, eos_id: int = EOS_ID):
    """Zero-GIL pure-NumPy causal document boundary builder bit-identical to `doc_boundaries_and_pos`."""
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
    if n_tokens == 0:
        z_i = torch.zeros(0, dtype=torch.int32, device=cu_seqlens.device)
        z_f = torch.zeros(0, dtype=torch.float32, device=cu_seqlens.device)
        z_s = torch.zeros((0, 1), dtype=torch.float32, device=cu_seqlens.device)
        return z_i, z_i, z_f, z_s, z_s, z_s
    return _docmeta_mod.build_doc_meta(cu_seqlens, n_tokens, n_floor, alpha)


# --------------------------------------------------------------------------------------------- Norms, Clips & Convs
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


def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    if x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1":
        return _static_sconv_mod.static_sconv(x, w3, same1, same2, same3)
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if xf.shape[0] > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if xf.shape[0] > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    return ((y + xf) * (1.0 / math.sqrt(5.0))).to(x.dtype)


def dynamic_sconv_cpu(
    x: torch.Tensor,
    dyn_in: torch.Tensor,
    static_w3: torch.Tensor,
    w_proj: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
):
    N, C = x.shape
    hd = C // num_heads
    xf = x.float()
    dt = dyn_in.dtype
    dyn_w = F.linear(dyn_in, w_proj.to(dt)).float().view(N, num_heads, 1, 4)
    st_w = static_w3.squeeze(1).float().T.view(1, num_heads, hd, 4)
    w = (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)
    y = xf * w[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + xf) * (1.0 / 3.0)).to(x.dtype)


def dynamic_sconv(
    x: torch.Tensor,
    dyn_in: torch.Tensor,
    static_w3: torch.Tensor,
    w_proj: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
):
    if x.is_cuda or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1":
        return _sconv_mod.dynamic_sconv(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads)
    return dynamic_sconv_cpu(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads)


# --------------------------------------------------------------------------------------------- Attention & AttnRes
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


_BLOCK_AR = _attnres_mod.block_attn_res


def message_attn_res_all(prev_normed_blocks: list[torch.Tensor], prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    out = _ordered_mix_mod.message_attn_res_all(prev_normed_blocks, prev_hidden, queries, eps)
    return out if prev_hidden.dtype == torch.bfloat16 else out.to(prev_hidden.dtype)


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    hf, mf = h.float(), m.float()
    dt = torch.bfloat16 if (h.is_cuda or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1") else torch.float32
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(dt)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(dt)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(dt)).float()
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


# --------------------------------------------------------------------------------------------- Block Stages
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
    ve_add: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    if q_in is k_in and q_in is v_in:
        q_dim = H * hd
        kv_dim = KV * hd
        rel_dim = H * d_rel
        w_cat = torch.cat((wq.to(dt), wk.to(dt), wv.to(dt), wsink.to(dt), wrel.to(dt)), dim=0)
        q_raw_2d, k_raw, v_raw, sinks_dt, rel_raw_2d = F.linear(q_in, w_cat).split(
            (q_dim, kv_dim, kv_dim, H, rel_dim), dim=-1
        )
        q_raw = q_raw_2d.reshape(N, H, hd)
        sinks = sinks_dt.float()
        rel_raw = rel_raw_2d.reshape(N, H, d_rel)
    else:
        q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
        k_raw = F.linear(k_in, wk.to(dt))
        v_raw = F.linear(v_in, wv.to(dt))
        sinks = F.linear(q_in, wsink.to(dt)).float()
        rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    if ve_add is not None:
        v_conv = v_conv.float() + ve_add
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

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
    ve_add: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    ls = log_scale[:, None, None]
    q_dim = H * hd
    rel_dim = H * d_rel
    wq_cat = torch.cat((wq.to(dt), wsink.to(dt), wrel.to(dt)), dim=0)
    q_raw_2d, sinks_dt, rel_raw_2d = F.linear(q_in, wq_cat).split((q_dim, H, rel_dim), dim=-1)
    q_raw = q_raw_2d.reshape(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(dt)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    if ve_add is not None:
        v_conv = v_conv.float() + ve_add
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = sinks_dt.float()
    rel_raw = rel_raw_2d.reshape(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)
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
    pa_scale: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
    res = static_sconv(proj, pa_sconv_w, same1, same2, same3).float()
    return res * pa_scale.float() if pa_scale is not None else res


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
    act_dt: torch.dtype = torch.bfloat16,
    pm_scale: torch.Tensor | None = None,
    canond_wg: torch.Tensor | None = None,
    canond_wu: torch.Tensor | None = None,
    doc_start: torch.Tensor | None = None,
    x0_bf16: torch.Tensor | None = None,
    x0_mlp_gate: torch.Tensor | None = None,
):
    if x0_bf16 is not None and x0_mlp_gate is not None:
        mlp_in_f32 = mlp_in_f32 + x0_mlp_gate.float() * x0_bf16.float()
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(act_dt)
    gate_raw = F.linear(h, wg.to(act_dt))
    up_raw = F.linear(h, wu.to(act_dt))
    if canond_wg is not None and canond_wu is not None and doc_start is not None:
        act = _canond_swiglu_mod.canond_swiglu(
            gate_raw, up_raw, canond_wg, canond_wu, doc_start, gate_cap, up_cap
        )
    else:
        gate = gate_raw.float()
        up = up_raw.float()
        act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(act_dt)
    out = F.linear(act, wd.to(act_dt))
    res = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return res * pm_scale.float() if pm_scale is not None else res


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv


def compile_blocks(**kw):
    """Compile the fixed-shape dense projection/norm/short-conv/gate stages; Triton kernels run directly."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)


@contextlib.contextmanager
def uncompiled_blocks():
    """Temporarily restore eager block stages during variable-length eval/calibration to prevent inductor recompiles."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
    saved = (_SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE)
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MSG_GATE = _msg_gate_fn
    try:
        yield
    finally:
        _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE = saved


class CanonHydraNgramMemory(nn.Module):
    """Canonical-Surface Hydra hashed {2,3}-gram depth source (NextTransformer, arXiv:2603.15031; sr-39 #3e42bd1).
    Strictly causal and `<eos>`-isolated via `(same1, same2)`; zero extra eval latency (<0.1ms)."""

    _HASH_A2 = (1000003, 1000033, 1000037, 1000039)
    _HASH_B2 = (91815541, 15485863, 32452843, 49979687)
    _HASH_A3 = (1000081, 1000099, 1000117, 1000121)
    _HASH_B3 = (67867967, 86028121, 104395301, 122949823)
    _HASH_C3 = (141650939, 160481183, 179424673, 198491317)

    def __init__(
        self,
        vocab: int,
        hidden: int,
        rows: int = 16384,
        dim: int = 64,
        heads: int = 2,
        use_canon: bool = True,
        drop_p: float = 0.10,
    ):
        super().__init__()
        self.vocab = int(vocab)
        self.hidden = int(hidden)
        self.rows = int(rows)
        self.dim = int(dim)
        self.heads = int(heads)
        self.use_canon = bool(use_canon)
        self.drop_p = float(drop_p)
        if self.use_canon:
            self.register_buffer("canon_lut", torch.arange(self.vocab, dtype=torch.int32))
        else:
            self.canon_lut = None
        self.tables_2 = nn.ParameterList([nn.Parameter(torch.empty(self.rows, self.dim)) for _ in range(self.heads)])
        self.tables_3 = nn.ParameterList([nn.Parameter(torch.empty(self.rows, self.dim)) for _ in range(self.heads)])
        self.proj = nn.Linear(2 * self.dim, self.hidden, bias=False)

    def forward(
        self,
        ids_flat: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        dt: torch.dtype,
    ) -> torch.Tensor:
        N = int(ids_flat.numel())
        c = self.canon_lut[ids_flat].to(torch.int64) if self.use_canon else ids_flat.to(torch.int64)
        p1 = torch.zeros_like(c)
        p2 = torch.zeros_like(c)
        if N > 1:
            s1 = same1.view(-1) > 0.5
            p1[1:] = torch.where(s1, c[:-1], p1[1:])
        if N > 2:
            s2 = same2.view(-1) > 0.5
            p2[2:] = torch.where(s2, c[:-2], p2[2:])
        r = self.rows
        e2 = None
        e3 = None
        for hi in range(self.heads):
            h2 = ((c * self._HASH_A2[hi] + p1 * self._HASH_B2[hi]) & 0x7FFFFFFF) % r
            h3 = ((c * self._HASH_A3[hi] + p1 * self._HASH_B3[hi] + p2 * self._HASH_C3[hi]) & 0x7FFFFFFF) % r
            t2 = F.embedding(h2, self.tables_2[hi])
            t3 = F.embedding(h3, self.tables_3[hi])
            e2 = t2 if e2 is None else (e2 + t2)
            e3 = t3 if e3 is None else (e3 + t3)
        scale = 1.0 / math.sqrt(float(max(1, self.heads)))
        cat = torch.cat((e2 * scale, e3 * scale), dim=-1).to(dt)
        if self.training and self.drop_p > 0.0:
            cat = F.dropout(cat, p=self.drop_p, training=True)
        return F.linear(cat, self.proj.weight.to(dt))


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        swa_period = max(1, int(c.get("swa_period", 6)))
        raw_full_off = int(c.get("full_attn_offset", -1))
        full_off = (swa_period - 1) if raw_full_off < 0 else (raw_full_off % swa_period)
        self.is_sliding = ((layer_idx % swa_period) != full_off)
        self.use_xsa = bool(c.get("use_xsa_full", False)) and (not self.is_sliding)
        self.is_loop_layer = (int(c["loop_num_passes"]) > 1) and (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.ar_reset_boundary = bool(c.get("ar_reset_boundary", True))
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.fourier_rel_near = int(c.get("fourier_rel_near", 0))
        self.fourier_rel_freqs = int(c.get("fourier_rel_freqs", 32))
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]

        has_ngram_src = str(c.get("ngram_inject", "none")) == "source"
        if layer_idx > 0 or has_ngram_src:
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
        self.o_gate_proj = nn.Linear(D, H * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.sink_proj = nn.Linear(D, H, bias=False)
        self.rel_linear = nn.Linear(D, H * d_rel, bias=False)
        self.rel_scale = nn.Parameter(torch.ones(H * d_rel))
        self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False)

        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.use_sublayer_scale = bool(c.get("sublayer_scale", False))
        if self.use_sublayer_scale:
            self.post_attn_scale = nn.Parameter(torch.full((D,), float(c.get("attn_scale_init", 2.0))))
            self.post_mlp_scale = nn.Parameter(torch.full((D,), float(c.get("mlp_scale_init", 0.5))))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)

        self.use_boundary_msar = bool(c.get("use_boundary_msar", False)) and self.is_block_boundary
        if self.use_boundary_msar:
            self.msar_w12 = nn.Parameter(torch.zeros(12, 1, D))
        else:
            self.register_parameter("msar_w12", None)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)
        self.use_canon_d = bool(c.get("use_canon_d", False))
        if self.use_canon_d:
            assert int(sconv) == 4, f"Fused Canon-D requires sconv_kernel_size=4, got {sconv}"
            self.mlp_gate_sconv = nn.Parameter(torch.zeros(sconv, 1, I))
            self.mlp_up_sconv = nn.Parameter(torch.zeros(sconv, 1, I))
        else:
            self.register_parameter("mlp_gate_sconv", None)
            self.register_parameter("mlp_up_sconv", None)
        self.use_x0_mlp_anchor = bool(c.get("x0_mlp_anchor", False))
        if self.use_x0_mlp_anchor:
            self.x0_mlp_gate = nn.Parameter(torch.full((1,), float(c.get("x0_mlp_init", 0.08))))
        else:
            self.register_parameter("x0_mlp_gate", None)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

        # Optional Dense Value Residual from x0 (DenseVE-b3, exp11a -0.02987 [2/2] + exp11c scalar gate [2/2])
        dense_ve_mode = str(c.get("dense_ve_mode", "none"))
        if dense_ve_mode == "b3":
            self.has_dense_ve = (layer_idx % 3 == 0) or (not self.is_sliding)
        elif dense_ve_mode == "b4":
            self.has_dense_ve = (layer_idx % 4 == 0) or (not self.is_sliding)
        elif dense_ve_mode == "all":
            self.has_dense_ve = True
        elif dense_ve_mode == "full":
            self.has_dense_ve = not self.is_sliding
        else:
            self.has_dense_ve = False
        if self.has_dense_ve:
            self.ve_proj = nn.Linear(D, KV * hd, bias=False)
            self.ve_gate_bias = nn.Parameter(torch.zeros(KV))
        else:
            self.ve_proj = None
            self.register_parameter("ve_gate_bias", None)

        # Optional Pass-Cached, Pass-Gated Untied Value Embeddings (PVE-6, sr-45 #c63f964)
        pve_layers = set(int(x) for x in c.get("pve_layers", (1, 3, 5, 7, 9, 11)))
        self.has_pve = (not self.has_dense_ve) and bool(c.get("use_pve6", False)) and (layer_idx in pve_layers)
        self.pve_gate_dim = int(c.get("pve_gate_dim", 32))
        if self.has_pve:
            n_p = int(c["loop_num_passes"]) if self.is_loop_layer else 1
            self.ve_embed = nn.Embedding(int(c["vocab"]), KV * hd)
            self.ve_gates = nn.Parameter(torch.zeros(n_p, KV, self.pve_gate_dim))
        else:
            self.ve_embed = None
            self.register_parameter("ve_gates", None)

    def _compute_ve_add(self, v_in: torch.Tensor, ve_tok: torch.Tensor | None, pass_idx: int):
        if ve_tok is None:
            return None
        if self.has_dense_ve:
            ve = F.linear(ve_tok, self.ve_proj.weight.to(ve_tok.dtype)).view(-1, self.KV, self.hd).float()
            g = torch.tanh(self.ve_gate_bias.float()).view(1, self.KV, 1)
            return ve * g
        if not self.has_pve:
            return None
        p = min(int(pass_idx), self.ve_gates.shape[0] - 1)
        gate = 2.0 * torch.sigmoid(
            F.linear(v_in[:, : self.pve_gate_dim].float(), self.ve_gates[p].float())
        )  # [N, KV]
        return ve_tok.float().view(-1, self.KV, self.hd) * gate.unsqueeze(-1)

    def forward_pre(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list[torch.Tensor],
        messages,
        meta,
        ve_tok: torch.Tensor | None = None,
        pass_idx: int = 0,
    ):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, _, _ = meta
        dtype = hidden_states.dtype
        if self.is_sliding:
            h_in = hidden_states if self.attn_res_query is None else _BLOCK_AR(
                normed_blocks, hidden_states, self.attn_res_query, self.eps
            )
            if messages is None:
                q_in = k_in = v_in = rms_norm_f32(h_in, self.input_layernorm, self.eps).to(dtype)
            else:
                qm, km, vm, _ = messages
                q_in = rms_norm_f32(self.q_msg_gate(h_in, qm), self.input_layernorm, self.eps).to(dtype)
                k_in = rms_norm_f32(self.k_msg_gate(h_in, km), self.input_layernorm, self.eps).to(dtype)
                v_in = rms_norm_f32(self.v_msg_gate(h_in, vm), self.input_layernorm, self.eps).to(dtype)
            ve_add = self._compute_ve_add(v_in, ve_tok, pass_idx)
            q, k, v, rel_states, sinks = _SLIDE_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv,
                self.v_proj.weight, self.v_sconv,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                ve_add,
            )
        else:
            if self.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
            if messages is not None:
                qm, km, vm, _ = messages
                qh = self.q_msg_gate(qh, qm)
                kh = self.k_msg_gate(kh, km)
                vh = self.v_msg_gate(vh, vm)
            q_in = rms_norm_f32(qh, self.q_input_layernorm, self.eps).to(dtype)
            k_in = rms_norm_f32(kh, self.k_input_layernorm, self.eps).to(dtype)
            v_in = rms_norm_f32(vh, self.v_input_layernorm, self.eps).to(dtype)
            ve_add = self._compute_ve_add(v_in, ve_tok, pass_idx)
            q, k, v, rel_states, sinks = _FULL_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                log_scale, same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                ve_add,
            )
        return q, k, v, rel_states, sinks, q_in

    def forward_attn(self, q, k, v, rel_states, sinks, meta):
        doc_start, doc_end, _, _, _, _, cu_seqlens, sl_bounds, fl_bounds = meta
        if q.is_cuda:
            if self.fourier_rel_near > 0 and _attn_fourier_fn is not None:
                out = _attn_fourier_fn(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                    self.fourier_rel_near, self.fourier_rel_freqs,
                )
            elif _attn_split_fn is not None and sl_bounds is None:
                out = _attn_split_fn(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                )
            else:
                bounds = sl_bounds if self.is_sliding else fl_bounds
                out = _attn_fused_mod.inkling_attn_fused(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                    bounds=bounds,
                )
        else:
            w_rel = (
                _projected_rel_proj(self.rel_proj.weight, self.fourier_rel_near, self.fourier_rel_freqs)
                if self.fourier_rel_near > 0
                else self.rel_proj.weight
            )
            out = inkling_attn_ref(
                q, k, v, rel_states, w_rel, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
            )
        if self.use_xsa:
            g = self.H // self.KV
            y_g = out.float().view(-1, self.KV, g, self.hd)
            vn = F.normalize(v.float(), dim=-1, eps=1e-6).unsqueeze(2)
            out = (y_g - (y_g * vn).sum(dim=-1, keepdim=True) * vn).view_as(out).to(out.dtype)
        return out

    def forward_post(self, attn_out, q_in, hidden_states, normed_blocks: list[torch.Tensor], messages, meta, x0_bf16: torch.Tensor | None = None):
        doc_start, _, _, same1, same2, same3, _, _, _ = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states
        pa_sc = self.post_attn_scale if self.use_sublayer_scale else None
        pm_sc = self.post_mlp_scale if self.use_sublayer_scale else None
        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3, pa_sc,
        )
        if self.is_block_boundary:
            normed_br = unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
            if self.use_boundary_msar:
                u_msar = _msar12_mod.msar12_conv(normed_br, self.msar_w12, doc_start)
                normed_br_msar = unweighted_rms_norm_f32(u_msar, self.eps).to(dtype)
                mlp_blocks = [*normed_blocks, normed_br, normed_br_msar]
                ret_nbr = (normed_br, normed_br_msar)
            else:
                mlp_blocks = [*normed_blocks, normed_br]
                ret_nbr = normed_br
            residual = a_f32 if self.ar_reset_boundary else (block_residual.float() + a_f32)
        else:
            ret_nbr = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
        if messages is not None:
            m_in = self.mlp_msg_gate(m_in, messages[3])
        m_f32 = _MLP_POST(
            m_in, self.post_attention_layernorm,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
            self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps, dtype, pm_sc,
            self.mlp_gate_sconv, self.mlp_up_sconv, doc_start if self.use_canon_d else None,
            x0_bf16 if self.use_x0_mlp_anchor else None, self.x0_mlp_gate,
        )
        return (residual + m_f32).to(dtype), ret_nbr

    def forward(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list[torch.Tensor],
        messages,
        meta,
        ve_tok: torch.Tensor | None = None,
        pass_idx: int = 0,
        x0_bf16: torch.Tensor | None = None,
    ):
        q, k, v, rel_states, sinks, q_in = self.forward_pre(
            hidden_states, normed_blocks, messages, meta, ve_tok=ve_tok, pass_idx=pass_idx
        )
        attn_out = self.forward_attn(q, k, v, rel_states, sinks, meta)
        return self.forward_post(attn_out, q_in, hidden_states, normed_blocks, messages, meta, x0_bf16=x0_bf16)

    def forward_split_ckpt(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list[torch.Tensor],
        messages,
        meta,
        ve_tok: torch.Tensor | None = None,
        pass_idx: int = 0,
        x0_bf16: torch.Tensor | None = None,
    ):
        """Split-Attention Loop Checkpointing (sr-71 #398079d, nanotb/311):
        checkpoint(pre) -> fused_attn (uncheckpointed) -> checkpoint(post), cutting attn fwds/step from 42 -> 24."""
        q, k, v, rel_states, sinks, q_in = _torch_ckpt(
            self.forward_pre, hidden_states, normed_blocks, messages, meta, ve_tok, pass_idx,
            use_reentrant=False,
        )
        attn_out = self.forward_attn(q, k, v, rel_states, sinks, meta)
        return _torch_ckpt(
            self.forward_post, attn_out, q_in, hidden_states, normed_blocks, messages, meta, x0_bf16,
            use_reentrant=False,
        )


# --------------------------------------------------------------------------------------------- Inkling2Mini Trunk
class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG, init_weights: bool = False, seed: int = 1337):
        super().__init__()
        merged = dict(CONFIG)
        merged.update(c or {})
        self.c = merged
        assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_num_passes"] >= 1
        D = int(self.c["hidden"])
        V = int(self.c["vocab"])
        num_loop = self.c["loop_end"] - self.c["loop_start"]
        self.embed = nn.Embedding(V, D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.use_smear = bool(self.c.get("use_smear", False))
        if self.use_smear:
            self.smear_proj = nn.Parameter(torch.zeros(D))
            self.smear_bias = nn.Parameter(torch.full((1,), -2.0))
        else:
            self.register_parameter("smear_proj", None)
            self.register_parameter("smear_bias", None)
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(int(self.c["layers"]))])
        if int(self.c["loop_num_passes"]) > 1:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)

        self.head_bias_mode = str(self.c.get("head_bias_mode", "none"))
        self.logit_softcap_mode = str(self.c.get("logit_softcap_mode", "none"))
        if self.head_bias_mode == "fixed_lse0":
            self.register_buffer("head_bias", torch.zeros(V, dtype=torch.float32))
        elif self.head_bias_mode == "learn_lse0":
            self.head_bias = nn.Parameter(torch.zeros(V, dtype=torch.float32))
        else:
            self.head_bias = None

        self.id_inv_tau_mode = str(self.c.get("id_inv_tau_mode", "none"))
        if self.id_inv_tau_mode == "post_logit":
            self.register_buffer("id_inv_tau", torch.ones(V, dtype=torch.float32))
        else:
            self.id_inv_tau = None

        self.ngram_inject = str(self.c.get("ngram_inject", "none"))
        if self.ngram_inject == "source":
            self.hydra_ngram = CanonHydraNgramMemory(
                vocab=V,
                hidden=D,
                rows=int(self.c.get("ngram_rows", 16384)),
                dim=int(self.c.get("ngram_dim", 64)),
                heads=int(self.c.get("ngram_heads", 2)),
                use_canon=bool(self.c.get("ngram_canon", True)),
                drop_p=float(self.c.get("ngram_drop", 0.10)),
            )
        else:
            self.hydra_ngram = None

        self._emb_surf_owners = None
        self._head_surf_owners = None
        self._ws_dirty = True
        self.loop_ckpt_mode = (
            str(self.c.get("loop_ckpt_mode", "split"))
            if self.c.get("checkpoint_loop", True)
            else "none"
        )
        if init_weights:
            self.init_weights(seed)

    @torch.no_grad()
    def set_head_bias_(self, vec_1d: torch.Tensor):
        if self.head_bias is not None:
            self.head_bias.copy_(torch.as_tensor(vec_1d, dtype=self.head_bias.dtype, device=self.head_bias.device))

    @torch.no_grad()
    def set_id_inv_tau_(self, vec_1d: torch.Tensor):
        if self.id_inv_tau is not None:
            self.id_inv_tau.copy_(torch.as_tensor(vec_1d, dtype=self.id_inv_tau.dtype, device=self.id_inv_tau.device))

    @torch.no_grad()
    def set_ngram_canon_lut_(self, lut_1d: torch.Tensor):
        if self.hydra_ngram is not None and self.hydra_ngram.canon_lut is not None:
            self.hydra_ngram.canon_lut.copy_(
                torch.as_tensor(lut_1d, dtype=torch.int32, device=self.hydra_ngram.canon_lut.device)
            )

    def set_surface_owners(self, emb_owners_4v=None, head_owners_4v=None):
        """Enables compile-away 4-channel morphological DualSurface on embed and/or lm_head."""
        dev = self.embed.weight.device
        if emb_owners_4v is not None:
            self._emb_surf_owners = torch.as_tensor(emb_owners_4v, dtype=torch.long, device=dev).contiguous()
        else:
            self._emb_surf_owners = None
        if head_owners_4v is not None:
            self._head_surf_owners = torch.as_tensor(head_owners_4v, dtype=torch.long, device=dev).contiguous()
        else:
            self._head_surf_owners = None

    def effective_lm_head_weight(self, dtype=None):
        W = self.lm_head.weight
        if self._head_surf_owners is not None:
            _, D = W.shape
            d0, d1, d2 = D // 2, D // 4, D // 8
            c1, c2 = d0 + d1, d0 + d1 + d2
            own = self._head_surf_owners
            W = torch.cat((
                W[:, :d0],
                W[own[1], d0:c1],
                W[own[2], c1:c2],
                W[own[3], c2:D],
            ), dim=-1)
        return W.to(dtype) if dtype is not None else W

    @torch.no_grad()
    def fold_surface_weights_(self):
        """Bit-exactly folds DualSurface owner tables into standard dense embed.weight & lm_head.weight (0.000s eval cost)."""
        if self._emb_surf_owners is not None:
            W = self.embed.weight.data
            D = W.shape[1]
            d0, d1, d2 = D // 2, D // 4, D // 8
            c1, c2 = d0 + d1, d0 + d1 + d2
            own = self._emb_surf_owners
            W[:, d0:c1].copy_(W[own[1], d0:c1])
            W[:, c1:c2].copy_(W[own[2], c1:c2])
            W[:, c2:D].copy_(W[own[3], c2:D])
            self._emb_surf_owners = None
        if self._head_surf_owners is not None:
            W = self.lm_head.weight.data
            D = W.shape[1]
            d0, d1, d2 = D // 2, D // 4, D // 8
            c1, c2 = d0 + d1, d0 + d1 + d2
            own = self._head_surf_owners
            W[:, d0:c1].copy_(W[own[1], d0:c1])
            W[:, c1:c2].copy_(W[own[2], c1:c2])
            W[:, c2:D].copy_(W[own[3], c2:D])
            self._head_surf_owners = None
        self._ws_dirty = True

    def mark_weights_dirty(self):
        self._ws_dirty = True

    @torch.no_grad()
    def reset_parameters(self, seed: int = 1337):
        self.init_weights(seed)

    @torch.no_grad()
    def init_weights(self, seed: int = 1337):
        # Use CPU generator so multi-rank / CPU-vs-GPU initializations are deterministic for identical seeds
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        dev = self.embed.weight.device

        def tn(shape):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)
            return t.to(dev)

        D = int(self.c["hidden"])
        sconv_std = float(self.c.get("sconv_init_std", 0.02))
        z_emb = tn(self.embed.weight.shape)
        emb_div = math.sqrt(D) if bool(self.c.get("emb_sqrtD", False)) else float(D)
        self.embed.weight.copy_(z_emb / emb_div)
        if bool(self.c.get("indep_head", False)):
            g_h = torch.Generator(device="cpu").manual_seed(int(seed) + 1000003)
            t_h = torch.empty(self.lm_head.weight.shape, dtype=torch.float32)
            nn.init.trunc_normal_(t_h, 0.0, 1.0, -3.0, 3.0, generator=g_h)
            self.lm_head.weight.copy_(t_h.to(dev) / math.sqrt(D))
        else:
            self.lm_head.weight.copy_(z_emb / math.sqrt(D))

        self.embed_norm.fill_(1.0)
        if self.use_smear:
            self.smear_proj.zero_()
            self.smear_bias.fill_(-2.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()

        down_r = float(self.c.get("mlp_down_radius_scale", 1.0))
        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if down_r != 1.0:
                blk.down_proj.weight.mul_(down_r)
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
            if blk.use_sublayer_scale:
                blk.post_attn_scale.fill_(float(self.c.get("attn_scale_init", 2.0)))
                blk.post_mlp_scale.fill_(float(self.c.get("mlp_scale_init", 0.5)))
            if blk.use_boundary_msar:
                blk.msar_w12.zero_()
                for r in range(1, 12):
                    blk.msar_w12[r].fill_(0.5 ** r)
            if blk.use_canon_d:
                blk.mlp_gate_sconv.zero_()
                blk.mlp_up_sconv.zero_()
            if blk.use_x0_mlp_anchor:
                blk.x0_mlp_gate.fill_(float(self.c.get("x0_mlp_init", 0.08)))
            if blk.has_dense_ve:
                blk.ve_proj.weight.mul_(0.5)
                blk.ve_gate_bias.zero_()
            if blk.has_pve:
                blk.ve_embed.weight.zero_()
                blk.ve_gates.zero_()
        if self.hydra_ngram is not None:
            ng_std = float(self.c.get("ngram_init_std", 0.01))
            ng_pstd = float(self.c.get("ngram_proj_std", 0.02))
            for t in self.hydra_ngram.tables_2:
                t.copy_(tn(t.shape) * ng_std)
            for t in self.hydra_ngram.tables_3:
                t.copy_(tn(t.shape) * ng_std)
            self.hydra_ngram.proj.weight.copy_(tn(self.hydra_ngram.proj.weight.shape) * ng_pstd)
        if self.head_bias is not None:
            self.head_bias.zero_()
        if self.id_inv_tau is not None:
            self.id_inv_tau.fill_(1.0)
        self._ws_dirty = True

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel() + sum(
            blk.ve_embed.weight.numel() for blk in self.layers if blk.has_pve
        )
        head = self.lm_head.weight.numel()
        non_emb = total - emb - head
        loop_s, loop_e, n_passes = self.c["loop_start"], self.c["loop_end"], int(self.c["loop_num_passes"])
        loop_layer_params = sum(
            p.numel()
            for blk in self.layers[loop_s:loop_e]
            for n, p in blk.named_parameters()
            if not n.startswith("ve_embed.")
        )
        msg_gate_params = sum(
            p.numel()
            for blk in self.layers[loop_s:loop_e]
            if blk.is_loop_layer
            for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate)
            for p in g.parameters()
        )
        mq_numel = self.message_queries.numel() if self.message_queries is not None else 0
        logical_non_emb = (
            (non_emb - msg_gate_params - mq_numel)
            + max(0, n_passes - 1) * (loop_layer_params + mq_numel)
        )
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head,
            embed_plus_head_params=emb + head,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
            logical_non_embed_activations=logical_non_emb,
        )

    def _embed_lookup(self, ids_flat: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        if self._emb_surf_owners is not None:
            W_e = self.embed.weight
            D_e = W_e.shape[1]
            d0, d1, d2 = D_e // 2, D_e // 4, D_e // 8
            c1, c2 = d0 + d1, d0 + d1 + d2
            own = self._emb_surf_owners
            return torch.cat((
                F.embedding(ids_flat, W_e[:, :d0]),
                F.embedding(own[1, ids_flat], W_e[:, d0:c1]),
                F.embedding(own[2, ids_flat], W_e[:, c1:c2]),
                F.embedding(own[3, ids_flat], W_e[:, c2:D_e]),
            ), dim=-1).to(dt)
        return self.embed(ids_flat).to(dt)

    def hidden(
        self,
        ids_flat: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int = 0,
        num_passes: int | None = None,
        neftune_eta: float = 0.0,
        tok_drop_p: float = 0.0,
        tok_drop_mask=None,
        emb_drop_p: float = 0.0,
    ):
        """ids_flat [N] -> final-normed hidden states [N, D] in bf16 (CUDA) or fp32 (CPU)."""
        N = ids_flat.numel()
        use_bf16 = ids_flat.is_cuda or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
        dt = torch.bfloat16 if use_bf16 else torch.float32
        if N == 0:
            return torch.empty((0, int(self.c["hidden"])), dtype=dt, device=ids_flat.device)

        n_passes = int(self.c["loop_num_passes"]) if num_passes is None else int(num_passes)
        eps = float(self.c["eps"])
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, N, int(self.c["log_scaling_n_floor"]), float(self.c["log_scaling_alpha"])
        )
        use_fourier_cuda = ids_flat.is_cuda and int(self.c.get("fourier_rel_near", 0)) > 0 and (_attn_fourier_fn is not None)
        if ids_flat.is_cuda and (not use_fourier_cuda):
            sl_bounds, fl_bounds = _attn_fused_mod.precompute_step_bounds(
                doc_start, doc_end, N, int(self.c["sliding_window_size"]),
                need_bwd=torch.is_grad_enabled(),
                rel_ext=int(self.c["rel_extent"]),
                cu_seqlens=cu_seqlens,
            )
        else:
            sl_bounds = fl_bounds = None
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, sl_bounds, fl_bounds)

        raw = self._embed_lookup(ids_flat, dt)
        if self.training:
            if tok_drop_p > 0.0 and tok_drop_mask is not None:
                drop = tok_drop_mask & (torch.rand((N,), device=raw.device) < tok_drop_p)
                keep_nc = tok_drop_mask & (~drop)
                inv_k = 1.0 / max(1e-4, 1.0 - tok_drop_p)
                scale = torch.where(drop, 0.0, torch.where(keep_nc, inv_k, 1.0)).to(dt).unsqueeze(-1)
                raw = raw * scale
            if neftune_eta > 0.0:
                rms = raw.detach().float().pow(2).mean().add(1e-6).sqrt()
                noise = (torch.rand_like(raw) * 2.0 - 1.0) * (neftune_eta * rms).to(dt)
                raw = raw + noise
            if emb_drop_p > 0.0:
                raw = F.dropout(raw, p=float(emb_drop_p), training=True)

        x0 = rms_norm(raw, self.embed_norm, eps).to(dt)
        hidden_states = x0
        if self.use_smear and N > 1:
            g_sm = 0.20 * torch.sigmoid(
                (hidden_states.float() @ self.smear_proj.float()).unsqueeze(-1) + self.smear_bias.float()
            )
            prev_h = F.pad(hidden_states[:-1].float() * same1, (0, 0, 1, 0))
            hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(dt)
        if self.hydra_ngram is not None:
            hydra_raw = self.hydra_ngram(ids_flat, same1, same2, dt)
            normed_blocks: list[torch.Tensor] = [unweighted_rms_norm_f32(hydra_raw, eps).to(dt)]
        else:
            normed_blocks: list[torch.Tensor] = []

        # DenseVE-b3 (`x0` value residual) or Pass-cached PVE-6 token value lookups
        ve_cache = [
            x0 if blk.has_dense_ve else (blk.ve_embed(ids_flat).to(dt) if blk.has_pve else None)
            for blk in self.layers
        ]

        loop_start, loop_end = int(self.c["loop_start"]), int(self.c["loop_end"])

        def _append_nbr(blocks_list, nbr_val):
            if nbr_val is None:
                return blocks_list
            if isinstance(nbr_val, tuple):
                return [*blocks_list, nbr_val[0], nbr_val[1]]
            return [*blocks_list, nbr_val]

        # Prelude layers (executed once)
        for li in range(0, loop_start):
            blk = self.layers[li]
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_tok=ve_cache[li], pass_idx=0, x0_bf16=x0)
            normed_blocks = _append_nbr(normed_blocks, nbr)
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)
        ckpt_mode = self.loop_ckpt_mode if torch.is_grad_enabled() else "none"

        def _run_loop_blk(blk: Block, h_cur, nb_cur, msgs_cur, ve_t, p_idx: int):
            if ckpt_mode == "split":
                return blk.forward_split_ckpt(h_cur, nb_cur, msgs_cur, meta, ve_tok=ve_t, pass_idx=p_idx, x0_bf16=x0)
            if ckpt_mode == "full":
                return _torch_ckpt(blk, h_cur, nb_cur, msgs_cur, meta, ve_t, p_idx, x0, use_reentrant=False)
            return blk(h_cur, nb_cur, msgs_cur, meta, ve_tok=ve_t, pass_idx=p_idx, x0_bf16=x0)

        # First pass over looped core layers
        for li in range(loop_start, loop_end):
            blk = self.layers[li]
            new_h, nbr = _run_loop_blk(blk, hidden_states, normed_blocks, None, ve_cache[li], 0)
            normed_blocks = _append_nbr(normed_blocks, nbr)
            hidden_states = new_h

        # Subsequent passes restart from prelude output and receive cross-pass messages from previous pass
        for p_idx in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1 :]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
            for off_l, li in enumerate(range(loop_start, loop_end)):
                blk = self.layers[li]
                msgs_i = all_msgs[off_l].unbind(0)
                new_h, nbr = _run_loop_blk(blk, hidden_states, normed_blocks, msgs_i, ve_cache[li], p_idx)
                normed_blocks = _append_nbr(normed_blocks, nbr)
                hidden_states = new_h

        # Post-loop layers (executed once)
        for li in range(loop_end, len(self.layers)):
            blk = self.layers[li]
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_tok=ve_cache[li], pass_idx=0, x0_bf16=x0)
            normed_blocks = _append_nbr(normed_blocks, nbr)
            hidden_states = new_h

        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return rms_norm_f32(final_h, self.norm, eps).to(dt)

    @staticmethod
    def apply_base_softcap_logits(
        raw_w: torch.Tensor,
        head_bias: torch.Tensor | None,
        softcap_mode: str,
    ) -> torch.Tensor:
        """Exact FP32 base logits (softcap + head_bias) matching FusedDenseBF16CE."""
        x = raw_w.float()
        hb = head_bias.float() if head_bias is not None else None
        m = str(softcap_mode or "none").lower().strip()
        if m == "pre_tanh30":
            z = 30.0 * torch.tanh(x * (1.0 / 30.0))
            return (z + hb) if hb is not None else z
        if m == "pre_tanh20":
            z = 20.0 * torch.tanh(x * (1.0 / 20.0))
            return (z + hb) if hb is not None else z
        if m == "post_asym23":
            raw = (x + hb) if hb is not None else x
            return 23.0 * torch.sigmoid(((raw + 5.0) * (1.0 / 7.5)).clamp(-80.0, 80.0))
        return (x + hb) if hb is not None else x

    def apply_calibrated_logits(
        self,
        raw_w: torch.Tensor,
        prev_ids: torch.Tensor | None = None,
        include_id_inv_tau: bool = True,
    ) -> torch.Tensor:
        """Exact FP32 post-softcap calibrated logits (base -> post_inv_tau + post_bias_delta -> id_inv_tau)."""
        hb = self.head_bias.float() if self.head_bias is not None else None
        logits = self.apply_base_softcap_logits(raw_w, hb, self.logit_softcap_mode)
        post_it = float(self.c.get("post_inv_tau", 1.0))
        post_bd = float(self.c.get("post_bias_delta", 0.0))
        if post_it != 1.0:
            logits = logits * post_it
        if post_bd != 0.0 and hb is not None:
            logits = logits + post_bd * hb
        if include_id_inv_tau and self.id_inv_tau is not None and prev_ids is not None:
            logits = logits * self.id_inv_tau.index_select(0, prev_ids).float().unsqueeze(-1)
        return logits

    def set_post_cal_(self, post_inv_tau: float, post_bias_delta: float = 0.0):
        self.c["post_inv_tau"] = float(post_inv_tau)
        self.c["post_bias_delta"] = float(post_bias_delta)

    def prepare_bf16_eval(self):
        """Cast nn.Linear weights to BF16 on CUDA for zero-copy eval, strictly excluding FP32 rel_proj."""
        if self.embed.weight.device.type != "cuda":
            return self
        with torch.no_grad():
            for name, mod in self.named_modules():
                if isinstance(mod, nn.Linear) and not name.endswith("rel_proj"):
                    if mod.weight.dtype != torch.bfloat16:
                        mod.weight.data = mod.weight.data.to(torch.bfloat16)
        return self

    def forward(self, ids_2d: torch.Tensor, num_passes: int | None = None) -> torch.Tensor:
        B, T = ids_2d.shape
        ids_flat = ids_2d.reshape(-1)
        cu, mx = doc_boundaries(ids_2d, eos_id=int(self.c.get("eos_id", EOS_ID)))
        h = self.hidden(ids_flat, cu, mx, num_passes=num_passes)
        W = self.effective_lm_head_weight(h.dtype)
        logits = self.apply_calibrated_logits(h @ W.t(), prev_ids=ids_flat, include_id_inv_tau=True)
        return logits.view(B, T, -1)


# Alias for external harnesses expecting `MHGAU` or `Inkling2Mini`
MHGAU = Inkling2Mini


# --------------------------------------------------------------------------------------------- Spec 8.2 Eval Wrapper
class _M:
    """Pure static causal model wrapper for nanotb.score (strictly stateless, zero TTA)."""

    def __init__(self, model: Inkling2Mini, tok, device, context: int, num_passes: int | None = None):
        self.model, self.tok, self.device = model, tok, torch.device(device)
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.num_passes = num_passes
        self._is_custom = isinstance(tok, CopyTikTok)
        self._W_cache = None
        self._W_cache_dt = None
        self._b_cache = None
        self._b_cache_dt = None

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

    @torch.inference_mode(False)
    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        if ids.is_inference():
            ids = ids.clone()
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        ids_flat = ids.reshape(-1)
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        h = self.model.hidden(ids_flat, cu, mx, num_passes=self.num_passes)
        if self._W_cache is None or self._W_cache_dt != h.dtype:
            self._W_cache = self.model.effective_lm_head_weight(h.dtype).contiguous()
            self._W_cache_dt = h.dtype
        W_t = self._W_cache.t()
        sc_mode = str(self.model.logit_softcap_mode or "none").lower().strip()
        post_it = float(self.model.c.get("post_inv_tau", 1.0))
        post_bd = float(self.model.c.get("post_bias_delta", 0.0))
        has_id_s = self.model.id_inv_tau is not None
        out = torch.empty(B * T, self._W_cache.shape[0], dtype=h.dtype, device=self.device)

        if sc_mode == "none" and post_it == 1.0 and post_bd == 0.0:
            if self.model.head_bias is not None:
                if self._b_cache is None or self._b_cache_dt != h.dtype:
                    self._b_cache = self.model.head_bias.to(h.dtype).contiguous()
                    self._b_cache_dt = h.dtype
                b = self._b_cache
            else:
                b = None
            id_sc = self.model.id_inv_tau.index_select(0, ids_flat).to(h.dtype).unsqueeze(-1) if has_id_s else None
            # Native-BF16 scoring logits (sr-54 #e29c1f6): nanotb.bpb upcasts in 2048-row chunks; halves HBM bandwidth
            for i in range(0, B * T, 4096):
                j = min(B * T, i + 4096)
                if b is not None:
                    torch.addmm(b, h[i:j], W_t, out=out[i:j])
                else:
                    torch.mm(h[i:j], W_t, out=out[i:j])
                if id_sc is not None:
                    out[i:j].mul_(id_sc[i:j])
            return out.view(B, T, -1)

        # Exact FP32 post-softcap + post-calibration path in bounded 2048-row chunks (0.0 parity vs train/cal)
        for i in range(0, B * T, 2048):
            j = min(B * T, i + 2048)
            raw_w = torch.mm(h[i:j], W_t)
            lg = self.model.apply_calibrated_logits(
                raw_w,
                prev_ids=ids_flat[i:j] if has_id_s else None,
                include_id_inv_tau=has_id_s,
            )
            out[i:j].copy_(lg.to(h.dtype))
        return out.view(B, T, -1)


class _EnsembleM:
    """Pure-static strictly causal stateless Hybrid Linear + PoE ensemble wrapper for nanotb.score.
    Blends K heterogeneous Inkling 2 Mini members in bounded 2048-row FP32 chunks:
      lp_lin = log(sum_k w_k * p_k)
      lp_poe = log_softmax(sum_k w_k * log p_k)
      lp_mix = log((1 - beta_geo) * exp(lp_lin) + beta_geo * exp(lp_poe))
    Zero test-time adaptation, zero cross-call state, < 3.5 GiB peak VRAM at T=32,768.
    """

    def __init__(
        self,
        members: list,
        weights: list,
        beta_geo: float,
        tau_ens: float,
        tok,
        device,
        context: int,
        ens_id_inv_tau: torch.Tensor | None = None,
    ):
        self.members = list(members)
        w = [max(1e-8, float(x)) for x in weights]
        s = sum(w)
        self.weights = [x / s for x in w]
        self.log_weights = [math.log(x) for x in self.weights]
        self.beta_geo = max(0.0, min(1.0, float(beta_geo)))
        self.tau_ens = max(0.25, float(tau_ens))
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.eos_id = int(self.members[0].eos_id)
        self.context = int(context)
        self._is_custom = isinstance(tok, CopyTikTok)
        self.ens_id_inv_tau = (
            ens_id_inv_tau.to(device=self.device, dtype=torch.float32).contiguous()
            if ens_id_inv_tau is not None
            else None
        )

    def eval(self):
        for m in self.members:
            m.eval()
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

    @torch.inference_mode(False)
    @torch.no_grad()
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.is_inference():
            ids = ids.clone()
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        ids_flat = ids.reshape(-1)
        N = ids_flat.numel()
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)

        # 1. Run each member's trunk once to get compact hidden states [N, D_k] (<= 96 MB each)
        h_list = []
        wt_list = []
        for m in self.members:
            hk = m.model.hidden(ids_flat, cu, mx, num_passes=m.num_passes)
            if m._W_cache is None or m._W_cache_dt != hk.dtype:
                m._W_cache = m.model.effective_lm_head_weight(hk.dtype).contiguous()
                m._W_cache_dt = hk.dtype
            h_list.append(hk)
            wt_list.append(m._W_cache.t())

        V = int(self.members[0]._W_cache.shape[0])
        out_dt = h_list[0].dtype
        out = torch.empty(N, V, dtype=out_dt, device=self.device)
        use_lin = self.beta_geo < 1.0 - 1e-7
        use_poe = self.beta_geo > 1e-7
        log_1m_b = math.log(max(1e-12, 1.0 - self.beta_geo)) if (use_lin and use_poe) else 0.0
        log_b = math.log(max(1e-12, self.beta_geo)) if (use_lin and use_poe) else 0.0
        inv_tau = 1.0 / self.tau_ens

        # 2. Blend member log-probs in bounded 2048-row FP32 chunks (zero memory spike at 32K)
        for i in range(0, N, 2048):
            j = min(N, i + 2048)
            ids_c = ids_flat[i:j]
            lp_lin = None
            poe_acc = None
            for k, m in enumerate(self.members):
                raw_w = torch.mm(h_list[k][i:j], wt_list[k])
                has_id_s = m.model.id_inv_tau is not None
                z_k = m.model.apply_calibrated_logits(
                    raw_w,
                    prev_ids=ids_c if has_id_s else None,
                    include_id_inv_tau=has_id_s,
                )
                lp_k = F.log_softmax(z_k, dim=-1)
                if use_poe:
                    wk = self.weights[k]
                    if poe_acc is None:
                        poe_acc = lp_k * wk
                    else:
                        poe_acc.add_(lp_k, alpha=wk)
                if use_lin:
                    lp_w = lp_k + self.log_weights[k]
                    if lp_lin is None:
                        lp_lin = lp_w
                    else:
                        torch.logaddexp(lp_lin, lp_w, out=lp_lin)
            if use_lin and use_poe:
                lp_poe = F.log_softmax(poe_acc, dim=-1)
                lp_mix = torch.logaddexp(lp_lin + log_1m_b, lp_poe + log_b)
            elif use_poe:
                lp_mix = F.log_softmax(poe_acc, dim=-1)
            else:
                lp_mix = lp_lin
            if abs(inv_tau - 1.0) > 1e-6:
                lp_mix = lp_mix * inv_tau
            if self.ens_id_inv_tau is not None:
                lp_mix = lp_mix * self.ens_id_inv_tau.index_select(0, ids_c).unsqueeze(-1)
            out[i:j].copy_(lp_mix.to(out_dt))
        return out.view(B, T, V)


def _load_single_member(mcfg: dict, ckpt_path: str, tok, device, num_passes: int | None = None) -> _M:
    with torch.device("meta"):
        model = Inkling2Mini(mcfg, init_weights=False)
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(sd, assign=True)
    model.prepare_bf16_eval()
    model.eval()
    model.requires_grad_(False)
    return _M(model, tok, device, int(mcfg["seq_len"]), num_passes=num_passes)


def load(out_dir: str, device, num_passes: int | None = None):
    """Meta-device zero-init-allocation fast loader supporting both single-model and K-member ensembles."""
    device = torch.device(device)
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)

    members_cfg = cfg.get("members")
    if members_cfg and len(members_cfg) >= 2:
        loaded = []
        weights = []
        ctx = int(cfg.get("context", members_cfg[0]["model"]["seq_len"]))
        for mc in members_cfg:
            ckpt_p = os.path.join(out_dir, mc["checkpoint"])
            loaded.append(_load_single_member(mc["model"], ckpt_p, tok, device, num_passes=num_passes))
            weights.append(float(mc.get("weight", 1.0)))
        beta_geo = float(cfg.get("beta_geo", 0.45))
        tau_ens = float(cfg.get("tau_ens", 1.0))
        ens_tau_vec = None
        ens_tau_file = cfg.get("ens_id_inv_tau_file")
        if ens_tau_file:
            ens_tau_path = os.path.join(out_dir, ens_tau_file)
            if os.path.isfile(ens_tau_path):
                ens_tau_vec = torch.load(ens_tau_path, map_location=device, weights_only=True)
        return _EnsembleM(loaded, weights, beta_geo, tau_ens, tok, device, ctx, ens_id_inv_tau=ens_tau_vec)
    if members_cfg and len(members_cfg) == 1:
        mc = members_cfg[0]
        return _load_single_member(mc["model"], os.path.join(out_dir, mc["checkpoint"]), tok, device, num_passes=num_passes)

    return _load_single_member(cfg["model"], os.path.join(out_dir, "model.pt"), tok, device, num_passes=num_passes)
