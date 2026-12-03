"""Pure-Static Unlooped `Wide-12L x D=1536` Inkling 2 Mini Trunk + Group D SM90 Kernel Stack
+ Orthonormal DCT-II `Fourier-FA3` + `HoloDual` (`L0` 8-Rate EMA) + `CanonHydraNgramMemory` (`source`) + `DenseVE-b3_9`
+ `IsoHomoCopyTikTok` (`SystemBodyMacro`) + Compile-Away `DualSurface` + Meta-Device Fast Load (`0` TTA, `0` copy/pointer add-ons).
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
import inkling_attn_fourier as _attn_fourier_mod
import inkling_attn_fused as _attn_fused_mod
import inkling_attnres as _attnres_mod
import inkling_holo_ema as _holo_ema_mod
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
    full_attn_offset=-1,
    d_rel=16,
    rel_extent=1024,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,
    rel_l2_clip_threshold=8.0,
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=6,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=6,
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
    head_bias_mode="none",  # "none" | "fixed_lse0" | "learn_lse0"
    use_fourier_attn=True,
    fourier_near=64,
    fourier_nfreq=32,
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
    ar_reset_boundary=True,
    use_pack_gemm=True,
    use_holo_dual=False,
    use_id_inv_tau=False,
    id_inv_tau_mode="post_logit",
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
class _LinearEdge(torch.autograd.Function):
    """Forward-only WGMMA projection pack edge (`sr-53@4b982dfd`): preserves exact BF16/FP32 backward fan-in."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, y: torch.Tensor):
        ctx.save_for_backward(x, w)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, w = ctx.saved_tensors
        dy_2d = dy.reshape(-1, dy.shape[-1])
        x_2d = x.reshape(-1, x.shape[-1])
        return (dy_2d @ w).view_as(x), dy_2d.t() @ x_2d, None


def _packed(x: torch.Tensor, *ws: torch.Tensor, eval_w_cat: torch.Tensor | None = None):
    in_dt = x.dtype
    sizes = [int(w.shape[0]) for w in ws]
    if not torch.is_grad_enabled():
        if eval_w_cat is not None and eval_w_cat.dtype == in_dt:
            return F.linear(x, eval_w_cat).split(sizes, dim=-1)
        ws_c = [w if w.dtype == in_dt else w.to(in_dt) for w in ws]
        return F.linear(x, torch.cat(ws_c, dim=0)).split(sizes, dim=-1)
    ws_c = [w if w.dtype == in_dt else w.to(in_dt) for w in ws]
    with torch.no_grad():
        p = F.linear(x, torch.cat(ws_c, dim=0))
    return tuple(_LinearEdge.apply(x, w, y) for w, y in zip(ws_c, p.split(sizes, dim=-1)))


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
    use_pack: bool = True,
    eval_qkv_cat: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    if use_pack and (q_in is k_in) and (q_in is v_in):
        q_raw, k_raw, v_raw, sink_raw, rel_raw = _packed(
            q_in, wq, wk, wv, wsink, wrel, eval_w_cat=eval_qkv_cat
        )
        q = scaled_l2_clip(q_raw.reshape(N, H, hd), q_scale.view(H, hd), qk_clip)
        kv_conv = static_sconv(
            torch.cat((k_raw, v_raw), dim=-1),
            torch.cat((k_sconv_w, v_sconv_w), dim=-1),
            same1, same2, same3,
        )
        k_conv, v_conv = kv_conv.split(KV * hd, dim=-1)
        k = l2_clip(k_conv.reshape(N, KV, hd), qk_clip)
        v_c = v_conv.reshape(N, KV, hd)
        if ve_add is not None:
            v_c = v_c.float() + ve_add
        v = unweighted_rms_norm_f32(v_c, eps).to(dt)
        sinks = sink_raw.float()
        rel_states = scaled_l2_clip(rel_raw.reshape(N, H, d_rel), rel_scale.view(H, d_rel), rel_clip)
        return q, k, v, rel_states, sinks

    q_raw = F.linear(q_in, wq if wq.dtype == dt else wq.to(dt)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk if wk.dtype == dt else wk.to(dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv if wv.dtype == dt else wv.to(dt))
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    if ve_add is not None:
        v_conv = v_conv.float() + ve_add
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = F.linear(q_in, wsink if wsink.dtype == dt else wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel if wrel.dtype == dt else wrel.to(dt)).view(N, H, d_rel)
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
    use_pack: bool = True,
    eval_qsr_cat: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    ls = log_scale[:, None, None]
    if use_pack:
        q_raw, sink_raw, rel_raw = _packed(q_in, wq, wsink, wrel, eval_w_cat=eval_qsr_cat)
        q = (scaled_l2_clip(q_raw.reshape(N, H, hd), q_scale.view(H, hd), qk_clip).float() * ls).to(dt)
        sinks = sink_raw.float()
        rel_states = (scaled_l2_clip(rel_raw.reshape(N, H, d_rel), rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)
    else:
        q_raw = F.linear(q_in, wq if wq.dtype == dt else wq.to(dt)).view(N, H, hd)
        q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(dt)
        sinks = F.linear(q_in, wsink if wsink.dtype == dt else wsink.to(dt)).float()
        rel_raw = F.linear(q_in, wrel if wrel.dtype == dt else wrel.to(dt)).view(N, H, d_rel)
        rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)

    k_raw = F.linear(k_in, wk if wk.dtype == dt else wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv if wv.dtype == dt else wv.to(dt))
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    if ve_add is not None:
        v_conv = v_conv.float() + ve_add
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)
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
    gate = torch.sigmoid(F.linear(q_in, wo_gate if wo_gate.dtype == dt else wo_gate.to(dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
    proj = F.linear(gated, wo if wo.dtype == dt else wo.to(dt))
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
    use_pack: bool = True,
    eval_gu_cat: torch.Tensor | None = None,
):
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(act_dt)
    if use_pack:
        g_bf, u_bf = _packed(h, wg, wu, eval_w_cat=eval_gu_cat)
        gate, up = g_bf.float(), u_bf.float()
    else:
        gate = F.linear(h, wg if wg.dtype == act_dt else wg.to(act_dt)).float()
        up = F.linear(h, wu if wu.dtype == act_dt else wu.to(act_dt)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(act_dt)
    out = F.linear(act, wd if wd.dtype == act_dt else wd.to(act_dt))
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
    """Run variable-length holdout evaluation on eager projections + Triton kernels without Inductor recompiles."""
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
        raw_cat = torch.cat((e2 * scale, e3 * scale), dim=-1)
        cat = unweighted_rms_norm_f32(raw_cat, 1e-6).to(dt)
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
        self.use_fourier_attn = bool(c.get("use_fourier_attn", True))
        self.fourier_near = int(c.get("fourier_near", 64))
        self.fourier_nfreq = int(c.get("fourier_nfreq", 32))
        self.use_xsa = bool(c.get("use_xsa_full", False)) and (not self.is_sliding)
        self.is_loop_layer = (int(c["loop_num_passes"]) > 1) and (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.ar_reset_boundary = bool(c.get("ar_reset_boundary", True))
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]
        self.use_pack = bool(c.get("use_pack_gemm", True))
        self.use_holo_dual = bool(c.get("use_holo_dual", False)) and (layer_idx == 0)
        if self.use_holo_dual:
            self.holo_projs = nn.ModuleList([nn.Linear(D, D, bias=False) for _ in range(4)])
            self.holo_gate = nn.Parameter(torch.zeros(D))
        else:
            self.holo_projs = None
            self.register_parameter("holo_gate", None)
        self._eval_qkv_cat = None
        self._eval_qsr_cat = None
        self._eval_gu_cat = None
        self._eval_holo_cat = None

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

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

        # Optional Dense Value Residual from x0 (DenseVE-b3, exp11a -0.02987 [2/2] + exp11c scalar gate [2/2])
        dense_ve_mode = str(c.get("dense_ve_mode", "none"))
        if dense_ve_mode == "b3":
            self.has_dense_ve = (layer_idx % 3 == 0) or (not self.is_sliding)
        elif dense_ve_mode == "b3_9":
            self.has_dense_ve = (layer_idx % 3 == 0) or (layer_idx % 6 == 5) or (not self.is_sliding)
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
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, _, _, _ = meta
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
            use_eval_pack = (not self.training) and (not torch.is_grad_enabled())
            q, k, v, rel_states, sinks = _SLIDE_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv,
                self.v_proj.weight, self.v_sconv,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                ve_add, self.use_pack, self._eval_qkv_cat if use_eval_pack else None,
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
            use_eval_pack = (not self.training) and (not torch.is_grad_enabled())
            q, k, v, rel_states, sinks = _FULL_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                log_scale, same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                ve_add, self.use_pack, self._eval_qsr_cat if use_eval_pack else None,
            )
        return q, k, v, rel_states, sinks, q_in

    def forward_attn(self, q, k, v, rel_states, sinks, meta):
        doc_start, doc_end, _, _, _, _, cu_seqlens, sl_bounds, fl_bounds, fmeta = meta
        if self.use_fourier_attn:
            if q.is_cuda:
                out = _attn_fourier_mod.inkling_attn_fourier(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, cu_seqlens, self.is_sliding, self.window, self.rel_ext,
                    fmeta=fmeta,
                )
            else:
                P_eff = _attn_fourier_mod.projected_rel_proj(
                    self.rel_proj.weight, self.rel_ext, self.window, self.is_sliding,
                    near=self.fourier_near, nfreq=self.fourier_nfreq,
                )
                out = inkling_attn_ref(
                    q, k, v, rel_states, P_eff, sinks,
                    cu_seqlens, self.is_sliding, self.window, self.rel_ext,
                )
        elif q.is_cuda:
            bounds = sl_bounds if self.is_sliding else fl_bounds
            out = _attn_fused_mod.inkling_attn_fused(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                bounds=bounds,
            )
        else:
            out = inkling_attn_ref(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
            )
        if self.use_xsa:
            g = self.H // self.KV
            y_g = out.float().view(-1, self.KV, g, self.hd)
            vn = F.normalize(v.float(), dim=-1, eps=1e-6).unsqueeze(2)
            out = (y_g - (y_g * vn).sum(dim=-1, keepdim=True) * vn).view_as(out).to(out.dtype)
        return out

    def forward_post(self, attn_out, q_in, hidden_states, normed_blocks: list[torch.Tensor], messages, meta):
        _, _, _, same1, same2, same3, _, _, _, _ = meta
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
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32 if self.ar_reset_boundary else (block_residual.float() + a_f32)
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
        if messages is not None:
            m_in = self.mlp_msg_gate(m_in, messages[3])
        use_eval_pack = (not self.training) and (not torch.is_grad_enabled())
        m_f32 = _MLP_POST(
            m_in, self.post_attention_layernorm,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
            self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps, dtype, pm_sc,
            self.use_pack, self._eval_gu_cat if use_eval_pack else None,
        )
        return (residual + m_f32).to(dtype), normed_br

    def forward(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list[torch.Tensor],
        messages,
        meta,
        ve_tok: torch.Tensor | None = None,
        pass_idx: int = 0,
    ):
        q, k, v, rel_states, sinks, q_in = self.forward_pre(
            hidden_states, normed_blocks, messages, meta, ve_tok=ve_tok, pass_idx=pass_idx
        )
        attn_out = self.forward_attn(q, k, v, rel_states, sinks, meta)
        return self.forward_post(attn_out, q_in, hidden_states, normed_blocks, messages, meta)

    def forward_split_ckpt(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list[torch.Tensor],
        messages,
        meta,
        ve_tok: torch.Tensor | None = None,
        pass_idx: int = 0,
    ):
        """Split-Attention Loop Checkpointing (sr-71 #398079d, nanotb/311):
        checkpoint(pre) -> fused_attn (uncheckpointed) -> checkpoint(post), cutting attn fwds/step from 42 -> 24."""
        q, k, v, rel_states, sinks, q_in = _torch_ckpt(
            self.forward_pre, hidden_states, normed_blocks, messages, meta, ve_tok, pass_idx,
            use_reentrant=False,
        )
        attn_out = self.forward_attn(q, k, v, rel_states, sinks, meta)
        return _torch_ckpt(
            self.forward_post, attn_out, q_in, hidden_states, normed_blocks, messages, meta,
            use_reentrant=False,
        )


# --------------------------------------------------------------------------------------------- Inkling2Mini Trunk
class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG, init_weights: bool = False, seed: int = 1337):
        super().__init__()
        merged = dict(CONFIG)
        merged.update(c or {})
        L_tot = int(merged["layers"])
        if int(merged["loop_num_passes"]) <= 1:
            merged["loop_end"] = min(int(merged["loop_end"]), L_tot)
            merged["loop_start"] = min(int(merged["loop_start"]), int(merged["loop_end"]))
            if merged["loop_start"] <= 0:
                merged["loop_start"] = min(int(merged["n_layers_per_attn_res_block"]), L_tot)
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
        if self.head_bias_mode == "fixed_lse0":
            self.register_buffer("head_bias", torch.zeros(V, dtype=torch.float32))
        elif self.head_bias_mode == "learn_lse0":
            self.head_bias = nn.Parameter(torch.zeros(V, dtype=torch.float32))
        else:
            self.head_bias = None

        self.use_id_inv_tau = bool(self.c.get("use_id_inv_tau", False))
        self.id_inv_tau_mode = str(self.c.get("id_inv_tau_mode", "post_logit"))
        if self.use_id_inv_tau:
            self.register_buffer("id_inv_tau", torch.ones(V, dtype=torch.float32), persistent=True)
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
            self._ws_dirty = True

    @torch.no_grad()
    def set_id_inv_tau_(self, vec_1d: torch.Tensor):
        if self.id_inv_tau is not None:
            self.id_inv_tau.copy_(torch.as_tensor(vec_1d, dtype=self.id_inv_tau.dtype, device=self.id_inv_tau.device))
            self._ws_dirty = True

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
            holo_set = set(blk.holo_projs) if blk.holo_projs is not None else set()
            for m in blk.modules():
                if m in holo_set:
                    continue
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if blk.holo_projs is not None:
                blk.holo_gate.zero_()
                for hk, hm in enumerate(blk.holo_projs):
                    g_h = torch.Generator(device="cpu").manual_seed(int(seed) + 9091 + hk)
                    ht = torch.empty(hm.weight.shape, dtype=torch.float32)
                    nn.init.trunc_normal_(ht, 0.0, 1.0, -3.0, 3.0, generator=g_h)
                    hm.weight.copy_(ht.to(dev) / math.sqrt(4.0 * hm.weight.shape[1]))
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
            if blk.has_dense_ve:
                blk.ve_proj.weight.mul_(0.5)
                blk.ve_gate_bias.zero_()
            if blk.has_pve:
                blk.ve_embed.weight.zero_()
                blk.ve_gates.zero_()
        if self.hydra_ngram is not None:
            ng_std = float(self.c.get("ngram_init_std", 0.01))
            ng_pstd = float(self.c.get("ngram_proj_std", 0.0))
            if ng_pstd <= 0.0:
                ng_pstd = 1.0 / math.sqrt(float(self.hydra_ngram.proj.weight.shape[1]))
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

    @torch.no_grad()
    def prepare_cuda_eval(self):
        """Score-time BF16 Linear precast strictly excluding FP32 `rel_proj` and `lm_head` (`sr-63@c577e13d`)
        plus pre-concatenated packed WGMMA eval weights (`0` runtime `.to(bf16)` or `torch.cat` allocations)."""
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear) and (m is not self.lm_head) and (not name.endswith("rel_proj")):
                m.weight = nn.Parameter(m.weight.detach().to(torch.bfloat16).contiguous(), requires_grad=False)
        for blk in self.layers:
            if blk.use_pack:
                if blk.is_sliding:
                    blk._eval_qkv_cat = torch.cat(
                        (
                            blk.q_proj.weight.detach().to(torch.bfloat16),
                            blk.k_proj.weight.detach().to(torch.bfloat16),
                            blk.v_proj.weight.detach().to(torch.bfloat16),
                            blk.sink_proj.weight.detach().to(torch.bfloat16),
                            blk.rel_linear.weight.detach().to(torch.bfloat16),
                        ),
                        dim=0,
                    ).contiguous()
                else:
                    blk._eval_qsr_cat = torch.cat(
                        (
                            blk.q_proj.weight.detach().to(torch.bfloat16),
                            blk.sink_proj.weight.detach().to(torch.bfloat16),
                            blk.rel_linear.weight.detach().to(torch.bfloat16),
                        ),
                        dim=0,
                    ).contiguous()
                blk._eval_gu_cat = torch.cat(
                    (
                        blk.gate_proj.weight.detach().to(torch.bfloat16),
                        blk.up_proj.weight.detach().to(torch.bfloat16),
                    ),
                    dim=0,
                ).contiguous()
            if blk.holo_projs is not None:
                blk._eval_holo_cat = torch.cat(
                    [hm.weight.detach().to(torch.bfloat16) for hm in blk.holo_projs], dim=1
                ).contiguous()
        self._ws_dirty = True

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
        if ids_flat.is_cuda:
            if bool(self.c.get("use_fourier_attn", True)):
                fnear = int(self.c.get("fourier_near", 64))
                fnfreq = int(self.c.get("fourier_nfreq", 32))
                _attn_fourier_mod.FourierCfg.NEAR = fnear
                _attn_fourier_mod.FourierCfg.NFREQ = fnfreq
                fmeta = _attn_fourier_mod.precompute_fourier_step_meta(
                    doc_start, doc_end, cu_seqlens, N,
                    int(self.c["sliding_window_size"]),
                    int(self.c["rel_extent"]),
                    int(self.c["kv_heads"]),
                    int(self.c["head_dim"]),
                    dt,
                    need_bwd=torch.is_grad_enabled(),
                    near=fnear,
                    nfreq=fnfreq,
                )
                sl_bounds = fmeta.get("sl_bounds")
                fl_bounds = fmeta.get("fl_bounds")
            else:
                fmeta = None
                sl_bounds, fl_bounds = _attn_fused_mod.precompute_step_bounds(
                    doc_start, doc_end, N, int(self.c["sliding_window_size"]),
                    need_bwd=torch.is_grad_enabled(),
                    rel_ext=int(self.c["rel_extent"]),
                    cu_seqlens=cu_seqlens,
                )
        else:
            sl_bounds = fl_bounds = fmeta = None
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, sl_bounds, fl_bounds, fmeta)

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
        normed_blocks: list[torch.Tensor] = []
        b0 = self.layers[0]
        if b0.holo_projs is not None:
            hb = _holo_ema_mod.holo_ema_bank(hidden_states, doc_start, doc_end, cu_seqlens)
            in_dt = hb.dtype
            if (not self.training) and (not torch.is_grad_enabled()) and (b0._eval_holo_cat is not None) and (b0._eval_holo_cat.dtype == in_dt):
                w_holo = b0._eval_holo_cat
            else:
                w_holo = torch.cat(
                    [hm.weight if hm.weight.dtype == in_dt else hm.weight.to(in_dt) for hm in b0.holo_projs], dim=1
                )
            hp = F.linear(hb, w_holo).float()
            hidden_states = (hidden_states.float() + b0.holo_gate.float() * hp).to(dt)
            normed_blocks.append(unweighted_rms_norm_f32(hp, eps).to(dt))
        if self.hydra_ngram is not None:
            hydra_raw = self.hydra_ngram(ids_flat, same1, same2, dt)
            normed_blocks.append(unweighted_rms_norm_f32(hydra_raw, eps).to(dt))

        # DenseVE-b3 (`x0` value residual) or Pass-cached PVE-6 token value lookups
        ve_cache = [
            x0 if blk.has_dense_ve else (blk.ve_embed(ids_flat).to(dt) if blk.has_pve else None)
            for blk in self.layers
        ]

        loop_start, loop_end = int(self.c["loop_start"]), int(self.c["loop_end"])

        # Prelude layers (executed once)
        for li in range(0, loop_start):
            blk = self.layers[li]
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_tok=ve_cache[li], pass_idx=0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)
        ckpt_mode = self.loop_ckpt_mode if torch.is_grad_enabled() else "none"

        def _run_loop_blk(blk: Block, h_cur, nb_cur, msgs_cur, ve_t, p_idx: int):
            if ckpt_mode == "split":
                return blk.forward_split_ckpt(h_cur, nb_cur, msgs_cur, meta, ve_tok=ve_t, pass_idx=p_idx)
            if ckpt_mode == "full":
                return _torch_ckpt(blk, h_cur, nb_cur, msgs_cur, meta, ve_t, p_idx, use_reentrant=False)
            return blk(h_cur, nb_cur, msgs_cur, meta, ve_tok=ve_t, pass_idx=p_idx)

        # First pass over looped core layers
        for li in range(loop_start, loop_end):
            blk = self.layers[li]
            new_h, nbr = _run_loop_blk(blk, hidden_states, normed_blocks, None, ve_cache[li], 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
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
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        # Post-loop layers (executed once)
        for li in range(loop_end, len(self.layers)):
            blk = self.layers[li]
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_tok=ve_cache[li], pass_idx=0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return rms_norm_f32(final_h, self.norm, eps).to(dt)

    def forward(self, ids_2d: torch.Tensor, num_passes: int | None = None) -> torch.Tensor:
        B, T = ids_2d.shape
        cu, mx = doc_boundaries(ids_2d, eos_id=int(self.c.get("eos_id", EOS_ID)))
        ids_flat = ids_2d.reshape(-1)
        h = self.hidden(ids_flat, cu, mx, num_passes=num_passes)
        W = self.effective_lm_head_weight(h.dtype)
        logits = (h @ W.t()).float()
        if self.head_bias is not None:
            logits = logits + self.head_bias.float()
        if self.id_inv_tau is not None and self.id_inv_tau_mode == "post_logit":
            logits = logits * self.id_inv_tau.index_select(0, ids_flat).float().unsqueeze(-1)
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
        self._b_nonzero = False
        self._id_tau_cache = None
        self._id_tau_active = False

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
            return torch.empty((B, 0, int(self.model.c["vocab"])), dtype=torch.float32, device=self.device)
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        ids_flat = ids.reshape(-1)
        h = self.model.hidden(ids_flat, cu, mx, num_passes=self.num_passes)
        if self.model._ws_dirty:
            self._W_cache = None
            self._b_cache = None
            self._id_tau_cache = None
            self.model._ws_dirty = False
        if self._W_cache is None or self._W_cache_dt != h.dtype:
            self._W_cache = self.model.effective_lm_head_weight(h.dtype).contiguous()
            self._W_cache_dt = h.dtype
        W_t = self._W_cache.t()
        V = int(self._W_cache.shape[0])
        if self.model.head_bias is not None:
            if self._b_cache is None or self._b_cache_dt != torch.float32:
                self._b_cache = self.model.head_bias.to(dtype=torch.float32, device=self.device).contiguous()
                self._b_cache_dt = torch.float32
                self._b_nonzero = bool((self._b_cache.abs().max() > 0).item())
            b = self._b_cache if self._b_nonzero else None
        else:
            b = None
        id_tau = None
        if self.model.id_inv_tau is not None and self.model.id_inv_tau_mode == "post_logit":
            if self._id_tau_cache is None:
                t_buf = self.model.id_inv_tau.to(dtype=torch.float32, device=self.device).contiguous()
                self._id_tau_active = bool(((t_buf - 1.0).abs().max() > 1e-7).item())
                self._id_tau_cache = t_buf
            if self._id_tau_active:
                id_tau = self._id_tau_cache
        # Exact FP32 readout accumulator + FP32 head_bias + optional post_logit id_inv_tau[ids_flat]
        out = torch.empty((B * T, V), dtype=torch.float32, device=self.device)
        for i in range(0, B * T, 4096):
            j = min(i + 4096, B * T)
            if h.dtype == torch.float32:
                if b is not None:
                    torch.addmm(b, h[i:j], W_t, out=out[i:j])
                else:
                    torch.mm(h[i:j], W_t, out=out[i:j])
            else:
                try:
                    torch.mm(h[i:j], W_t, out=out[i:j], out_dtype=torch.float32)
                except (TypeError, RuntimeError):
                    out[i:j].copy_((h[i:j] @ W_t).float())
                if b is not None:
                    out[i:j].add_(b)
            if id_tau is not None:
                out[i:j].mul_(id_tau.index_select(0, ids_flat[i:j]).unsqueeze(-1))
        return out.view(B, T, V)


def load(out_dir: str, device, num_passes: int | None = None):
    """Meta-device zero-init-allocation fast loader (`sr-54/static-meta-load@3670bc09`, -5.46s off score_seconds)."""
    device = torch.device(device)
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with torch.device("meta"):
        model = Inkling2Mini(cfg["model"], init_weights=False)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=device, weights_only=True)
    model.load_state_dict(sd, assign=True)
    for name, ten in list(model.named_parameters()) + list(model.named_buffers()):
        if ten is not None and ten.is_meta:
            raise RuntimeError(f"Unmaterialized meta tensor after load_state_dict: {name}")
    model.eval()
    if device.type == "cuda":
        model.prepare_cuda_eval()
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)
    return _M(model, tok, device, cfg["model"]["seq_len"], num_passes=num_passes)
