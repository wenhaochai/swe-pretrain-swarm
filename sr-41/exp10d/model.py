"""Pure-Static Scaled D=1024 Inkling 2 Mini Trunk + Group D SM90 6-Kernel Stack + Split-Attention Loop Checkpointing
+ IsoHomoCopyTikTok (with SystemBodyMacro) + Compile-Away DualSurface + Meta-Device Fast Load (zero TTA, pure static causal LM).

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
import json
import math
import os
import re
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_ckpt

import docmeta as _docmeta_mod
import inkling_attn_fused as _attn_fused_mod
import inkling_attnres as _attnres_mod
import inkling_sconv as _sconv_mod
import inkling_static_sconv as _static_sconv_mod
import ordered_mix as _ordered_mix_mod
try:
    import inkling_attn_fourier as _attn_fourier_mod
except Exception:
    _attn_fourier_mod = None
try:
    import inkling_attnres_v2 as _AR2
except Exception:
    _AR2 = None
try:
    from inkling_holo_ema import holo_ema_bank as _holo_ema_bank
except Exception:
    _holo_ema_bank = None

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
    sliding_window_pattern=6,
    full_attn_offset=-1,
    full_attn_min_layer=1,
    d_rel=16,
    rel_extent=1024,
    fourier_rel_near=0,
    fourier_rel_freqs=32,
    ar_reset_boundary=True,
    use_id_inv_tau=False,
    id_inv_tau_mode="post_logit",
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
    loop_end=15,
    loop_num_passes=1,
    loop_gate_rank=32,
    checkpoint_loop=False,
    loop_ckpt_mode="none",
    use_smear=True,
    sublayer_scale=True,
    attn_scale_init=2.0,
    mlp_scale_init=0.5,
    mlp_down_radius_scale=0.408248290463863,
    mlp_x0_scale=0.0,
    mlp_x0_learnable=False,
    use_xsa_full=False,
    head_bias_learn=False,
    lexmix_mode="none",
    lexmix_gate_dim=32,
    lexmix_gate_bias=-1.5,
    use_dense_ve=False,
    use_holo_dual=False,
    use_hydra_msconv_src=False,
    hydra_msconv_widths=(4, 8, 12),
    use_ngram_mem_src=False,
    ngram_orders=(2, 3),
    ngram_heads=2,
    ngram_rows=65536,
    ngram_head_dim=64,
    indep_head=False,
    emb_sqrtD=False,
    use_pve6=False,
    pve_layers=(1, 3, 5, 7, 9, 11),
    pve_gate_dim=32,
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
    x0: torch.Tensor | None = None,
    w_lex: torch.Tensor | None = None,
    g_lex_w: torch.Tensor | None = None,
    g_lex_b: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    if w_lex is not None:
        ve_lex = F.linear(x0, w_lex.to(dt)).view(N, KV, hd)
        gd = g_lex_w.shape[-1]
        sig = torch.sigmoid(F.linear(v_in[:, :gd].float(), g_lex_w[0].float(), g_lex_b.float()))
        g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
        g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
        v_raw = (g_vr * v_raw.view(N, KV, hd) + g_ve * ve_lex).reshape(N, KV * hd)
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    if ve_add is not None:
        v_conv = v_conv.float() + ve_add
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = F.linear(q_in, wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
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
    x0: torch.Tensor | None = None,
    w_lex: torch.Tensor | None = None,
    g_lex_w: torch.Tensor | None = None,
    g_lex_b: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(dt)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    if w_lex is not None:
        ve_lex = F.linear(x0, w_lex.to(dt)).view(N, KV, hd)
        gd = g_lex_w.shape[-1]
        sig = torch.sigmoid(F.linear(v_in[:, :gd].float(), g_lex_w[0].float(), g_lex_b.float()))
        g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
        g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
        v_raw = (g_vr * v_raw.view(N, KV, hd) + g_ve * ve_lex).reshape(N, KV * hd)
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    if ve_add is not None:
        v_conv = v_conv.float() + ve_add
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = F.linear(q_in, wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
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
):
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(act_dt)
    gate = F.linear(h, wg.to(act_dt)).float()
    up = F.linear(h, wu.to(act_dt)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(act_dt)
    out = F.linear(act, wd.to(act_dt))
    res = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return res * pm_scale.float() if pm_scale is not None else res


def _mlp_and_sconv_normed(
    h_normed: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    pm_scale: torch.Tensor | None = None,
):
    act_dt = h_normed.dtype
    gate = F.linear(h_normed, wg.to(act_dt)).float()
    up = F.linear(h_normed, wu.to(act_dt)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(act_dt)
    out = F.linear(act, wd.to(act_dt))
    res = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return res * pm_scale.float() if pm_scale is not None else res


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_MLP_POST_NORMED = _mlp_and_sconv_normed


def compile_blocks(**kw):
    """Compile the fixed-shape dense projection/norm/short-conv/gate stages; Triton kernels run directly."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MLP_POST_NORMED = torch.compile(_mlp_and_sconv_normed, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        pat = max(1, int(c.get("sliding_window_pattern", 6)))
        f_off = int(c.get("full_attn_offset", -1))
        if f_off < 0:
            self.is_sliding = ((layer_idx + 1) % pat != 0)
        else:
            f_min = int(c.get("full_attn_min_layer", 1))
            self.is_sliding = not ((layer_idx >= f_min) and ((layer_idx % pat) == (f_off % pat)))
        self.use_xsa = bool(c.get("use_xsa_full", False)) and (not self.is_sliding)
        self.is_loop_layer = (int(c["loop_num_passes"]) > 1) and (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.ar_reset_boundary = bool(c.get("ar_reset_boundary", True))
        self.fourier_rel_near = int(c.get("fourier_rel_near", 0))
        self.fourier_rel_freqs = int(c.get("fourier_rel_freqs", 32))
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]
        self.use_holo_dual = bool(c.get("use_holo_dual", False)) and (layer_idx == 0)
        if self.use_holo_dual:
            self.holo_projs = nn.ModuleList([nn.Linear(D, D, bias=False) for _ in range(4)])
            self.holo_gate = nn.Parameter(torch.zeros(D))
        else:
            self.holo_projs = None
            self.register_parameter("holo_gate", None)
        self._eval_holo_cat = None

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

        self.mlp_x0_scale = float(c.get("mlp_x0_scale", 0.0))
        self.mlp_x0_learnable = bool(c.get("mlp_x0_learnable", False))
        self.use_mlp_x0 = (self.mlp_x0_scale != 0.0) or self.mlp_x0_learnable
        if self.mlp_x0_learnable:
            self.mlp_x0_gate = nn.Parameter(torch.full((1,), self.mlp_x0_scale, dtype=torch.float32))
        else:
            self.register_parameter("mlp_x0_gate", None)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

        # Optional Pass-Cached, Pass-Gated Untied Value Embeddings (PVE-6, sr-45 #c63f964)
        pve_layers = set(int(x) for x in c.get("pve_layers", (1, 3, 5, 7, 9, 11)))
        self.has_pve = bool(c.get("use_pve6", False)) and (layer_idx in pve_layers)
        self.pve_gate_dim = int(c.get("pve_gate_dim", 32))
        if self.has_pve:
            n_p = int(c["loop_num_passes"]) if self.is_loop_layer else 1
            self.ve_embed = nn.Embedding(int(c["vocab"]), KV * hd)
            self.ve_gates = nn.Parameter(torch.zeros(n_p, KV, self.pve_gate_dim))
        else:
            self.ve_embed = None
            self.register_parameter("ve_gates", None)

        # Optional pre-v_sconv complementary x0 LexMixV (nanotb/351 sr-46 + sr-57 Screen D)
        lm_mode = str(c.get("lexmix_mode", "none"))
        self.has_lexmix = (lm_mode == "all") or (lm_mode == "full" and (not self.is_sliding))
        self.lexmix_gate_dim = min(int(c.get("lexmix_gate_dim", 32)), D)
        self.lexmix_gate_bias = float(c.get("lexmix_gate_bias", -1.5))
        if self.has_lexmix:
            self.lexmix_proj = nn.Linear(D, KV * hd, bias=False)
            self.lexmix_gate_w = nn.Parameter(torch.zeros(1, KV, self.lexmix_gate_dim))
            self.lexmix_gate_b = nn.Parameter(torch.full((KV,), self.lexmix_gate_bias))
        else:
            self.lexmix_proj = None
            self.register_parameter("lexmix_gate_w", None)
            self.register_parameter("lexmix_gate_b", None)

        # Optional Block-Boundary + Full-Attn DenseVE (Value Residual Learning, Zhou et al. 2024)
        self.has_dense_ve = bool(c.get("use_dense_ve", False)) and (self.is_block_boundary or (not self.is_sliding))
        if self.has_dense_ve:
            self.dense_ve_proj = nn.Linear(D, KV * hd, bias=False)
            self.dense_ve_gate_b = nn.Parameter(torch.zeros(KV))
        else:
            self.dense_ve_proj = None
            self.register_parameter("dense_ve_gate_b", None)

    def _compute_ve_add(
        self,
        v_in: torch.Tensor,
        ve_tok: torch.Tensor | None,
        pass_idx: int,
        x0: torch.Tensor | None = None,
    ):
        out = None
        if ve_tok is not None and self.has_pve:
            p = min(int(pass_idx), self.ve_gates.shape[0] - 1)
            gate = 2.0 * torch.sigmoid(
                F.linear(v_in[:, : self.pve_gate_dim].float(), self.ve_gates[p].float())
            )  # [N, KV]
            out = ve_tok.float().view(-1, self.KV, self.hd) * gate.unsqueeze(-1)
        if self.has_dense_ve and x0 is not None:
            dve = F.linear(
                x0.to(self.dense_ve_proj.weight.dtype), self.dense_ve_proj.weight
            ).float().view(-1, self.KV, self.hd)
            dve = dve * torch.tanh(self.dense_ve_gate_b.float()).view(1, self.KV, 1)
            out = dve if out is None else (out + dve)
        return out

    def forward_pre(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list[torch.Tensor],
        messages,
        meta,
        ve_tok: torch.Tensor | None = None,
        pass_idx: int = 0,
        x0: torch.Tensor | None = None,
    ):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, _, _ = meta
        dtype = hidden_states.dtype
        w_lex = self.lexmix_proj.weight if self.has_lexmix else None
        g_lex_w = self.lexmix_gate_w if self.has_lexmix else None
        g_lex_b = self.lexmix_gate_b if self.has_lexmix else None
        if self.is_sliding:
            if messages is None and _AR2 is not None:
                q_in = k_in = v_in = _AR2.block_attn_res_rms_norm(
                    normed_blocks, hidden_states, self.attn_res_query, self.input_layernorm, self.eps, dtype
                )
            else:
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
            ve_add = self._compute_ve_add(v_in, ve_tok, pass_idx, x0=x0)
            q, k, v, rel_states, sinks = _SLIDE_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv,
                self.v_proj.weight, self.v_sconv,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                ve_add, x0, w_lex, g_lex_w, g_lex_b,
            )
        else:
            if messages is None and _AR2 is not None:
                q_in, k_in, v_in = _AR2.block_attn_res_rms_norm_3way(
                    normed_blocks, hidden_states, self.attn_res_query,
                    self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm,
                    self.eps, dtype,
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
            ve_add = self._compute_ve_add(v_in, ve_tok, pass_idx, x0=x0)
            q, k, v, rel_states, sinks = _FULL_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                log_scale, same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                ve_add, x0, w_lex, g_lex_w, g_lex_b,
            )
        return q, k, v, rel_states, sinks, q_in

    def forward_attn(self, q, k, v, rel_states, sinks, meta):
        doc_start, doc_end, _, _, _, _, cu_seqlens, sl_bounds, fl_bounds = meta
        if q.is_cuda:
            if (
                self.fourier_rel_near > 0
                and _attn_fourier_mod is not None
                and getattr(_attn_fourier_mod, "inkling_attn_fourier", None) is not None
            ):
                out = _attn_fourier_mod.inkling_attn_fourier(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                    self.fourier_rel_near, self.fourier_rel_freqs,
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
                _attn_fourier_mod.projected_rel_proj(
                    self.rel_proj.weight, self.fourier_rel_near, self.fourier_rel_freqs
                )
                if (self.fourier_rel_near > 0 and _attn_fourier_mod is not None)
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

    def forward_post(
        self, attn_out, q_in, hidden_states, normed_blocks: list[torch.Tensor], messages, meta,
        x0: torch.Tensor | None = None,
    ):
        _, _, _, same1, same2, same3, _, _, _ = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states
        pa_sc = self.post_attn_scale if self.use_sublayer_scale else None
        pm_sc = self.post_mlp_scale if self.use_sublayer_scale else None
        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3, pa_sc,
        )
        if self.is_block_boundary:
            if _AR2 is not None:
                normed_br = _AR2.unweighted_rms_norm_bf16(block_residual, self.eps, dtype)
            else:
                normed_br = unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32 if self.ar_reset_boundary else (block_residual.float() + a_f32)
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        if messages is None and (not self.use_mlp_x0) and _AR2 is not None:
            m_h = _AR2.block_attn_res_rms_norm(
                mlp_blocks, residual, self.mlp_res_query, self.post_attention_layernorm, self.eps, dtype
            )
            m_f32 = _MLP_POST_NORMED(
                m_h,
                self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, pm_sc,
            )
        else:
            m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
            if self.use_mlp_x0 and x0 is not None:
                g_x0 = self.mlp_x0_gate.float() if self.mlp_x0_gate is not None else self.mlp_x0_scale
                m_in = m_in + g_x0 * x0.float()
            if messages is not None:
                m_in = self.mlp_msg_gate(m_in, messages[3])
            m_f32 = _MLP_POST(
                m_in, self.post_attention_layernorm,
                self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps, dtype, pm_sc,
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
        x0: torch.Tensor | None = None,
    ):
        q, k, v, rel_states, sinks, q_in = self.forward_pre(
            hidden_states, normed_blocks, messages, meta, ve_tok=ve_tok, pass_idx=pass_idx, x0=x0
        )
        attn_out = self.forward_attn(q, k, v, rel_states, sinks, meta)
        return self.forward_post(attn_out, q_in, hidden_states, normed_blocks, messages, meta, x0=x0)

    def forward_split_ckpt(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list[torch.Tensor],
        messages,
        meta,
        ve_tok: torch.Tensor | None = None,
        pass_idx: int = 0,
        x0: torch.Tensor | None = None,
    ):
        """Split-Attention Loop Checkpointing (sr-71 #398079d, nanotb/311):
        checkpoint(pre) -> fused_attn (uncheckpointed) -> checkpoint(post), cutting attn fwds/step from 42 -> 24."""
        q, k, v, rel_states, sinks, q_in = _torch_ckpt(
            self.forward_pre, hidden_states, normed_blocks, messages, meta, ve_tok, pass_idx, x0,
            use_reentrant=False,
        )
        attn_out = self.forward_attn(q, k, v, rel_states, sinks, meta)
        return _torch_ckpt(
            self.forward_post, attn_out, q_in, hidden_states, normed_blocks, messages, meta, x0,
            use_reentrant=False,
        )


# --------------------------------------------------------------------------------------------- Inkling2Mini Trunk
class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG, init_weights: bool = False, seed: int = 1337):
        super().__init__()
        merged = dict(CONFIG)
        merged.update(c or {})
        self.c = merged
        assert self.c["loop_num_passes"] >= 1
        if self.c["loop_num_passes"] > 1:
            assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
            assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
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

        # Optional Hydra/MSAR multi-scale <eos>-isolated causal depthwise conv depth source on x0
        self.use_hydra_msconv_src = bool(self.c.get("use_hydra_msconv_src", False))
        self.hydra_msconv_widths = tuple(int(w) for w in self.c.get("hydra_msconv_widths", (4, 8, 12)))
        if self.use_hydra_msconv_src:
            self.hydra_ms_w = nn.ParameterList([nn.Parameter(torch.zeros(w, D)) for w in self.hydra_msconv_widths])
            self.hydra_ms_gates = nn.Parameter(torch.zeros(len(self.hydra_msconv_widths), D))
        else:
            self.hydra_ms_w = None
            self.register_parameter("hydra_ms_gates", None)

        # Optional Hydra-style hashed n-gram embedding memory depth source (strictly <eos>-isolated)
        self.use_ngram_mem_src = bool(self.c.get("use_ngram_mem_src", False))
        if self.use_ngram_mem_src:
            self.ngram_orders = tuple(int(n) for n in self.c.get("ngram_orders", (2, 3)))
            self.ngram_heads = int(self.c.get("ngram_heads", 2))
            self.ngram_head_dim = int(self.c.get("ngram_head_dim", 64))
            rows = int(self.c.get("ngram_rows", 65536))
            def _prev_prime(m: int) -> int:
                m = max(3, int(m))
                while True:
                    ok = True
                    d = 2
                    while d * d <= m:
                        if m % d == 0:
                            ok = False
                            break
                        d += 1
                    if ok:
                        return m
                    m -= 1
            sizes = []
            cur = rows
            for _ in range(len(self.ngram_orders) * self.ngram_heads):
                cur = _prev_prime(cur)
                sizes.append(cur)
                cur -= 1
            self.ngram_sizes = tuple(sizes)
            self.ngram_tables = nn.ModuleList([nn.Embedding(sz, self.ngram_head_dim) for sz in self.ngram_sizes])
            self.ngram_proj = nn.Linear(len(self.ngram_sizes) * self.ngram_head_dim, D, bias=False)
        else:
            self.ngram_orders = ()
            self.ngram_heads = 0
            self.ngram_head_dim = 0
            self.ngram_sizes = ()
            self.ngram_tables = None
            self.ngram_proj = None
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(int(self.c["layers"]))])
        if int(self.c["loop_num_passes"]) > 1:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)
        if bool(self.c.get("use_head_bias", False)):
            if bool(self.c.get("head_bias_learn", False)):
                self.head_bias = nn.Parameter(torch.zeros(V, dtype=torch.float32))
            else:
                self.register_buffer("head_bias", torch.zeros(V, dtype=torch.float32))
        else:
            self.register_buffer("head_bias", None)
        self.id_inv_tau_mode = str(self.c.get("id_inv_tau_mode", "post_logit"))
        if bool(self.c.get("use_id_inv_tau", False)):
            self.register_buffer("id_inv_tau", torch.ones(V, dtype=torch.float32), persistent=True)
        else:
            self.register_buffer("id_inv_tau", None, persistent=False)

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

        g_aux = torch.Generator(device="cpu").manual_seed(int(seed) + 2000003)

        def tn_aux(shape):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g_aux)
            return t.to(dev)

        self.embed_norm.fill_(1.0)
        if self.use_smear:
            self.smear_proj.zero_()
            self.smear_bias.fill_(-2.0)
        if self.use_hydra_msconv_src:
            for wp in self.hydra_ms_w:
                wp.copy_(tn_aux(wp.shape) * sconv_std)
            self.hydra_ms_gates.zero_()
        if self.use_ngram_mem_src:
            for tbl in self.ngram_tables:
                tbl.weight.copy_(tn_aux(tbl.weight.shape) * 0.02)
            self.ngram_proj.weight.zero_()
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()

        down_r = float(self.c.get("mlp_down_radius_scale", 1.0))
        for blk in self.layers:
            dve_mod = getattr(blk, "dense_ve_proj", None)
            holo_set = set(blk.holo_projs) if blk.holo_projs is not None else set()
            for m in blk.modules():
                if isinstance(m, nn.Linear) and m is not dve_mod and (m not in holo_set):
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
            if blk.mlp_x0_gate is not None:
                blk.mlp_x0_gate.fill_(float(blk.mlp_x0_scale))
            if blk.has_pve:
                blk.ve_embed.weight.zero_()
                blk.ve_gates.zero_()
            if blk.has_lexmix:
                blk.lexmix_gate_w.zero_()
                blk.lexmix_gate_b.fill_(float(blk.lexmix_gate_bias))
            if blk.has_dense_ve:
                blk.dense_ve_proj.weight.copy_(tn_aux(blk.dense_ve_proj.weight.shape) / math.sqrt(blk.dense_ve_proj.weight.shape[1]))
                blk.dense_ve_gate_b.zero_()
        if self.head_bias is not None:
            self.head_bias.zero_()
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
        if ids_flat.is_cuda and int(self.c.get("fourier_rel_near", 0)) <= 0:
            sl_bounds, fl_bounds = _attn_fused_mod.precompute_step_bounds(
                doc_start, doc_end, N, int(self.c["sliding_window_size"]),
                rel_ext=int(self.c.get("rel_extent", self.c["sliding_window_size"])),
                need_bwd=torch.is_grad_enabled(),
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

        hidden_states = rms_norm(raw, self.embed_norm, eps).to(dt)
        x0 = hidden_states
        if self.use_smear and N > 1:
            g_sm = 0.20 * torch.sigmoid(
                (hidden_states.float() @ self.smear_proj.float()).unsqueeze(-1) + self.smear_bias.float()
            )
            prev_h = F.pad(hidden_states[:-1].float() * same1, (0, 0, 1, 0))
            hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(dt)
        normed_blocks: list[torch.Tensor] = []

        b0 = self.layers[0]
        if b0.holo_projs is not None and _holo_ema_bank is not None:
            hb = _holo_ema_bank(hidden_states, doc_start, doc_end, cu_seqlens)
            in_dt = hb.dtype
            if (
                (not self.training)
                and (not torch.is_grad_enabled())
                and (b0._eval_holo_cat is not None)
                and (b0._eval_holo_cat.dtype == in_dt)
            ):
                w_holo = b0._eval_holo_cat
            else:
                w_holo = torch.cat(
                    [hm.weight if hm.weight.dtype == in_dt else hm.weight.to(in_dt) for hm in b0.holo_projs],
                    dim=1,
                )
            hp = F.linear(hb, w_holo).float()
            hidden_states = (hidden_states.float() + b0.holo_gate.float() * hp).to(dt)
            if _AR2 is not None:
                normed_blocks.append(_AR2.unweighted_rms_norm_bf16(hp, eps, dt))
            else:
                normed_blocks.append(unweighted_rms_norm_f32(hp, eps).to(dt))

        if self.use_hydra_msconv_src:
            max_w = max(self.hydra_msconv_widths)

            def _hydra_msconv_fwd(x0_in: torch.Tensor, ds_in: torch.Tensor, g_vec: torch.Tensor, *ws):
                x0f = x0_in.float()
                gf = g_vec.float()
                brs = [x0f * w[0].float() for w in ws]
                n_tok = x0f.shape[0]
                for lag in range(1, max_w):
                    if lag < n_tok:
                        same_k = (ds_in[lag:] == ds_in[:-lag]).float().unsqueeze(-1)
                        sh = F.pad(x0f[:-lag] * same_k, (0, 0, lag, 0))
                        for bi, w in enumerate(ws):
                            if lag < w.shape[0]:
                                brs[bi] = brs[bi] + sh * w[lag].float()
                ms_acc = torch.zeros_like(x0f)
                for bi in range(len(ws)):
                    ms_acc = ms_acc + unweighted_rms_norm_f32(brs[bi], eps) * torch.tanh(gf[bi])
                return ms_acc.to(dt)

            if torch.is_grad_enabled():
                ms_out = _torch_ckpt(
                    _hydra_msconv_fwd, x0, doc_start, self.hydra_ms_gates, *self.hydra_ms_w, use_reentrant=False
                )
            else:
                ms_out = _hydra_msconv_fwd(x0, doc_start, self.hydra_ms_gates, *self.hydra_ms_w)
            normed_blocks.append(ms_out)

        if self.use_ngram_mem_src:
            _NG_MULTS = (
                (1000003, 999983, 999979, 999961), (1300021, 1299989, 1299971, 1299967),
                (1600033, 1599997, 1599991, 1599979), (1900009, 1899997, 1899991, 1899983),
                (2200013, 2199997, 2199971, 2199959), (2500009, 2499997, 2499989, 2499967),
                (2800001, 2799991, 2799971, 2799967), (3100007, 3099997, 3099991, 3099973),
            )
            pad_id = int(self.c["vocab"])
            id_l = ids_flat.long()
            id_shifts = [id_l]
            for lag in range(1, max(self.ngram_orders)):
                if lag < N:
                    same_k = (doc_start[lag:] == doc_start[:-lag])
                    prev_ids = torch.where(same_k, id_l[:-lag], torch.full_like(id_l[:-lag], pad_id))
                    id_shifts.append(F.pad(prev_ids, (lag, 0), value=pad_id))
                else:
                    id_shifts.append(torch.full_like(id_l, pad_id))
            parts = []
            slot = 0
            for n_ord in self.ngram_orders:
                for _ in range(self.ngram_heads):
                    mult = _NG_MULTS[slot % len(_NG_MULTS)]
                    code = id_shifts[0] * mult[0]
                    for lag in range(1, n_ord):
                        code = code + (id_shifts[lag] + 1) * mult[lag]
                    parts.append(self.ngram_tables[slot](code % self.ngram_sizes[slot]).to(dt))
                    slot += 1
            ng_cat = unweighted_rms_norm_f32(torch.cat(parts, dim=-1), eps).to(dt)
            ng_src = F.linear(ng_cat, self.ngram_proj.weight.to(dt))
            normed_blocks.append(ng_src)

        # Pass-cached PVE-6 token value lookups (6 gathers per step reused across all loop passes)
        ve_cache = [
            blk.ve_embed(ids_flat).to(dt) if blk.has_pve else None
            for blk in self.layers
        ]

        loop_start, loop_end = int(self.c["loop_start"]), int(self.c["loop_end"])

        # Prelude layers (executed once)
        for li in range(0, loop_start):
            blk = self.layers[li]
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_tok=ve_cache[li], pass_idx=0, x0=x0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)
        ckpt_mode = self.loop_ckpt_mode if torch.is_grad_enabled() else "none"

        def _run_loop_blk(blk: Block, h_cur, nb_cur, msgs_cur, ve_t, p_idx: int):
            if ckpt_mode == "split":
                return blk.forward_split_ckpt(h_cur, nb_cur, msgs_cur, meta, ve_tok=ve_t, pass_idx=p_idx, x0=x0)
            if ckpt_mode == "full":
                return _torch_ckpt(blk, h_cur, nb_cur, msgs_cur, meta, ve_t, p_idx, x0, use_reentrant=False)
            return blk(h_cur, nb_cur, msgs_cur, meta, ve_tok=ve_t, pass_idx=p_idx, x0=x0)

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
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, ve_tok=ve_cache[li], pass_idx=0, x0=x0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        if _AR2 is not None:
            return _AR2.block_attn_res_rms_norm(normed_blocks, hidden_states, self.final_input_query, self.norm, eps, dt)
        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return rms_norm_f32(final_h, self.norm, eps).to(dt)

    def forward(self, ids_2d: torch.Tensor, num_passes: int | None = None) -> torch.Tensor:
        B, T = ids_2d.shape
        cu, mx = doc_boundaries(ids_2d, eos_id=int(self.c.get("eos_id", EOS_ID)))
        flat_ids = ids_2d.reshape(-1)
        h = self.hidden(flat_ids, cu, mx, num_passes=num_passes)
        W = self.effective_lm_head_weight(h.dtype)
        out = (h @ W.t()).float()
        if self.head_bias is not None:
            out.add_(self.head_bias.float())
        if self.id_inv_tau is not None and self.id_inv_tau.numel() > 0 and self.id_inv_tau_mode == "post_logit":
            out.mul_(self.id_inv_tau.index_select(0, flat_ids).float().unsqueeze(-1))
        return out.view(B, T, -1)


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

    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        flat_ids = ids.reshape(-1)
        h = self.model.hidden(flat_ids, cu, mx, num_passes=self.num_passes)
        if self._W_cache is None or self._W_cache_dt != h.dtype:
            self._W_cache = self.model.effective_lm_head_weight(h.dtype).contiguous()
            self._W_cache_dt = h.dtype
        W_t = self._W_cache.t()
        if self.model.head_bias is not None:
            if self._b_cache is None or self._b_cache_dt != h.dtype:
                self._b_cache = self.model.head_bias.to(device=self.device, dtype=h.dtype).contiguous()
                self._b_cache_dt = h.dtype
            b = self._b_cache
        else:
            b = None
        id_tau = self.model.id_inv_tau
        post_tau = (
            id_tau.index_select(0, flat_ids).to(device=self.device, dtype=h.dtype).unsqueeze(-1)
            if (id_tau is not None and id_tau.numel() > 0 and self.model.id_inv_tau_mode == "post_logit")
            else None
        )
        # Native-BF16 scoring logits on CUDA (sr-54 #e29c1f6, sr-38 #1555ad0): halves score HBM bandwidth
        out = torch.empty(B * T, self._W_cache.shape[0], dtype=h.dtype, device=self.device)
        for i in range(0, B * T, 4096):
            j = min(B * T, i + 4096)
            if b is not None:
                torch.addmm(b, h[i:j], W_t, out=out[i:j])
            else:
                torch.mm(h[i:j], W_t, out=out[i:j])
            if post_tau is not None:
                out[i:j].mul_(post_tau[i:j])
        return out.view(B, T, -1)


class _EnsembleM:
    """Pure-static heterogeneous K-member 1-pass Inkling 2 Mini ensemble with chunked low-HBM hybrid linear/PoE blend."""

    def __init__(self, models, tok, device, context: int, weights, taus=None, beta_geo: float = 0.0, num_passes=None):
        self.models = list(models)
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.eos_id = int(self.models[0].c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.num_passes = num_passes
        self._is_custom = isinstance(tok, CopyTikTok)
        K = len(self.models)
        assert K >= 1
        w = [max(1e-8, float(x)) for x in weights]
        w_sum = sum(w)
        self.weights = [x / w_sum for x in w]
        self.log_weights = [math.log(x) for x in self.weights]
        if taus is None:
            self.taus = [1.0] * K
        else:
            self.taus = [max(1e-4, float(t)) for t in taus]
        self.inv_taus = [1.0 / t for t in self.taus]
        self.beta_geo = float(min(1.0, max(0.0, beta_geo)))
        self._W_cache = [None] * K
        self._W_cache_dt = [None] * K
        self._b_cache = [None] * K
        self._b_cache_dt = [None] * K

    def eval(self):
        for m in self.models:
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

    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        flat_ids = ids.reshape(-1)
        N = int(flat_ids.shape[0])

        h_list = []
        W_list = []
        b_list = []
        post_taus = []
        for mi, m in enumerate(self.models):
            h = m.hidden(flat_ids, cu, mx, num_passes=self.num_passes)
            if self._W_cache[mi] is None or self._W_cache_dt[mi] != h.dtype:
                self._W_cache[mi] = m.effective_lm_head_weight(h.dtype).contiguous()
                self._W_cache_dt[mi] = h.dtype
            if m.head_bias is not None:
                if self._b_cache[mi] is None or self._b_cache_dt[mi] != h.dtype:
                    self._b_cache[mi] = m.head_bias.to(device=self.device, dtype=h.dtype).contiguous()
                    self._b_cache_dt[mi] = h.dtype
                b = self._b_cache[mi]
            else:
                b = None
            id_tau = m.id_inv_tau
            ptau = (
                id_tau.index_select(0, flat_ids).to(device=self.device, dtype=torch.float32).unsqueeze(-1)
                if (id_tau is not None and id_tau.numel() > 0 and m.id_inv_tau_mode == "post_logit")
                else None
            )
            h_list.append(h)
            W_list.append(self._W_cache[mi])
            b_list.append(b)
            post_taus.append(ptau)

        V = int(W_list[0].shape[0])
        out_dtype = h_list[0].dtype
        out = torch.empty((N, V), device=self.device, dtype=out_dtype)
        chunk = 2048 if self.device.type == "cuda" else 1024
        bg = self.beta_geo

        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            log_lin = None
            log_poe = None
            for mi in range(len(self.models)):
                z_c = F.linear(h_list[mi][s:e], W_list[mi], b_list[mi]).float()
                if post_taus[mi] is not None:
                    z_c.mul_(post_taus[mi][s:e])
                inv_tau = self.inv_taus[mi]
                if inv_tau != 1.0:
                    z_c.mul_(inv_tau)
                lp_k = F.log_softmax(z_c, dim=-1)
                lw = self.log_weights[mi]
                if log_lin is None:
                    log_lin = lp_k + lw
                    if bg > 0.0:
                        log_poe = lp_k * self.weights[mi]
                else:
                    log_lin = torch.logaddexp(log_lin, lp_k + lw)
                    if bg > 0.0:
                        log_poe.add_(lp_k, alpha=self.weights[mi])
            if bg <= 0.0:
                blend_c = log_lin
            elif bg >= 1.0:
                blend_c = F.log_softmax(log_poe, dim=-1)
            else:
                blend_c = F.log_softmax(log_lin.mul_(1.0 - bg).add_(log_poe, alpha=bg), dim=-1)
            out[s:e].copy_(blend_c.to(out_dtype))

        return out.view(B, T, V)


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
    ".holo_projs.0.weight",
    ".holo_projs.1.weight",
    ".holo_projs.2.weight",
    ".holo_projs.3.weight",
)


def _load_inkling_member(mcfg: dict, ckpt_path: str, device: torch.device, precast_bf16: bool) -> Inkling2Mini:
    with torch.device("meta"):
        model = Inkling2Mini(mcfg, init_weights=False)
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    for k, v in list(sd.items()):
        if torch.is_tensor(v):
            if v.is_floating_point():
                tgt_dt = torch.bfloat16 if (precast_bf16 and k.endswith(_BF16_PRECAST_SUFFIXES)) else torch.float32
                if v.device != device or v.dtype != tgt_dt or not v.is_contiguous():
                    sd[k] = v.to(device=device, dtype=tgt_dt).contiguous()
            elif v.device != device or not v.is_contiguous():
                sd[k] = v.to(device=device).contiguous()
    model.load_state_dict(sd, assign=True)
    b0 = model.layers[0]
    if b0.holo_projs is not None:
        cat_dt = torch.bfloat16 if precast_bf16 else torch.float32
        b0._eval_holo_cat = torch.cat([hm.weight.detach().to(cat_dt) for hm in b0.holo_projs], dim=1).contiguous()
    model.eval()
    return model


def load(out_dir: str, device, num_passes: int | None = None):
    """Meta-device zero-init-allocation fast loader (`sr-54` + `sr-02` CUDA-only bf16 trunk precast, K=1 or K>=2)."""
    device = torch.device(device)
    precast_bf16 = (device.type == "cuda") or (os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1")
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)

    ens_cfg = cfg.get("ensemble")
    if isinstance(ens_cfg, dict) and len(ens_cfg.get("members", [])) >= 2:
        members = ens_cfg["members"]
        models = [
            _load_inkling_member(m["model"], os.path.join(out_dir, m.get("checkpoint") or m["ckpt"]), device, precast_bf16)
            for m in members
        ]
        weights = ens_cfg.get("weights", [1.0 / len(models)] * len(models))
        taus = ens_cfg.get("taus", [1.0] * len(models))
        beta_geo = float(ens_cfg.get("beta_geo", 0.0))
        seq_len = min(int(m["model"]["seq_len"]) for m in members)
        return _EnsembleM(models, tok, device, seq_len, weights=weights, taus=taus, beta_geo=beta_geo, num_passes=num_passes)

    model = _load_inkling_member(cfg["model"], os.path.join(out_dir, "model.pt"), device, precast_bf16)
    return _M(model, tok, device, cfg["model"]["seq_len"], num_passes=num_passes)
