"""Group B (`sr-36/exp09`): Pure-Static Unlooped/Looped `Inkling 2 Mini` (`D=1024`)
+ Verified Group-D SM90 Kernel Stack (`SplitBand-FA3 + In-Tile RelLag`, `static_sconv`, `dyn_sconv`, `BlockAttnRes`, `split_ckpt`)
+ `SublayerScale(2.0, 0.5)` (`#5888509`) + Boundary-Safe `<eos>`/`cu_seqlens` `Smear` (`#07fe188`, `0` VE tables)
+ `#33e57c7` / `#b9bd550` `z_emb / D` + Independent `lm_head` (`z_head / sqrt(D)`) + Uncapped `z_loss=2e-4` Readout
+ `CopyTikTok` (`IsoHomoCopyTikTok` + Runtime `SystemBodyMacro`) + `DualSurface` Lexical Tie.

100% Rule-1 & §1.2 Zero-Hardcoding compliant: pure-static causal LM (`test_time_adaptation = false`).
"""
import base64
import contextlib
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
from torch.utils.checkpoint import checkpoint as grad_ckpt

import inkling_attnres as IAR
import inkling_attnres_v2 as IAR2
import inkling_sconv as ISC
import inkling_split_band_attn as SBA
import inkling_static_sconv as ISS
import lexical as LEX

try:
    import inkling_attn_fourier as IAF
except Exception:
    IAF = None

try:
    import inkling_holo_ema as IHE
except Exception:
    IHE = None

try:
    import triton  # noqa: F401
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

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
    "/data/train/tokenizer.json",
    "/data/tokenizer/tokenizer.json",
    "/task/tokenizer/tokenizer.json",
)

CONFIG = dict(
    arch="inkling2_mini",
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1024,
    mlp_dim=3072,
    inter=3072,
    layers=24,
    heads=16,
    kv_heads=4,
    head_dim=64,
    d_rel=16,
    rel_extent=1024,
    fourier_rel_near=0,
    fourier_rel_freqs=32,
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    sliding_window_size=1024,
    full_attn_every=6,
    full_attn_offset=5,
    n_layers_per_attn_res_block=3,
    ar_reset_boundary=True,
    loop_start=3,
    loop_end=21,
    loop_num_passes=1,
    loop_gate_rank=32,
    qk_l2_clip_threshold=16.0,
    rel_l2_clip_threshold=16.0,
    key_rmsnorm=False,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=4.0,
    logit_softcap=0.0,
    log_scaling_n_floor=2048,
    log_scaling_alpha=0.1,
    sublayer_scale=True,
    post_attn_scale_init=2.0,
    post_mlp_scale_init=0.5,
    down_proj_radius=1.0,
    use_xsa_full=False,
    use_x0_mlp_anchor=False,
    x0_mlp_mode="pre",
    use_canon_d=False,
    use_boundary_ve=False,
    use_lexmix_v=False,
    lexmix_gate_init=-1.5,
    holo_mode="none",
    use_full_tok_ve=False,
    tok_ve_gate_bias=-1.5,
    use_smear=False,
    smear_alpha=0.20,
    smear_bias_init=-2.0,
    use_hydra_ngram=False,
    hydra_ngram_orders=[2, 3],
    hydra_ngram_heads=2,
    hydra_ngram_rows=65536,
    hydra_ngram_hdim=64,
    hydra_ngram_init_std=0.80,
    quiet_msg_gate=True,
    indep_head=True,
    head_bias_mode="none",
    emb_sqrtD=False,
    init_seed=1337,
    checkpoint_loop=True,
    neftune_rel=0.0,
    emb_drop=0.0,
    rope_dim=32,
    rope_theta=1000000.0,
    eps=1e-6,
    seq_len=32768,
)

SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"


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
        self.special_tokens = dict(special_tokens)
        self.system_bodies = {str(k): int(v) for k, v in (system_bodies or {}).items()}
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
                s_dec = b.decode("utf-8")
                char_len[idx] = len(s_dec)
                ps[idx] = s_dec
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len
        self.ps = ps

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
        if not self.system_bodies:
            return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")
        pref, rest = zip(*(self._split_system(text) for text in texts))
        tails = self._enc.encode_batch(list(rest), num_threads=max(1, int(num_threads)), allowed_special="all")
        return [p + t for p, t in zip(pref, tails)]

    def decode(self, ids) -> str:
        ps = self.ps
        out_s = []
        pb = None
        buf = bytearray()
        for raw_i in ids:
            tid = int(raw_i)
            s = ps[tid]
            if s is not None and not buf:
                out_s.append(s)
            else:
                if pb is None:
                    pb = self.pb
                buf.extend(pb[tid])
                if s is not None:
                    out_s.append(bytes(buf).decode("utf-8", errors="replace"))
                    buf.clear()
        if buf:
            out_s.append(bytes(buf).decode("utf-8", errors="replace"))
        return "".join(out_s)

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


def rope_tables(seq_len: int, rope_dim: int, theta: float, device):
    if rope_dim <= 0:
        z = torch.zeros((max(1, seq_len), 0), dtype=torch.bfloat16, device=device)
        return z, z
    inv = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / rope_dim))
    t = torch.arange(max(1, seq_len), device=device, dtype=torch.float32)
    f = torch.outer(t, inv)
    c = torch.cat([f.cos(), f.cos()], dim=-1)
    s = torch.cat([f.sin(), f.sin()], dim=-1)
    dt = torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32
    return c.to(dt), s.to(dt)


# ==============================================================================
# Core Inkling 2 Mini Norms, Clips, Causal Document Boundaries & Primitives
# ==============================================================================
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return (F.rms_norm(x.float(), (x.shape[-1],), eps=eps) * w.float()).to(x.dtype)


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps) * w.float()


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


def doc_boundaries_and_pos(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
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
    """Precompute per-token document bounds, log-position scale, and 3-lag same-document masks without host sync."""
    device = cu_seqlens.device
    idx = torch.arange(n_tokens, device=device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg].contiguous()
    doc_end = cu_seqlens[seg + 1].contiguous()
    # Transient per-forward tile-bound & far-band cache on local `doc_start` (reused across all 24 visits in `hidden`).
    doc_start._sr48_pack = {}
    doc_pos = idx - doc_start
    log_scale = 1.0 + alpha * torch.log(((doc_pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if n_tokens > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
    same2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if n_tokens > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
    same3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if n_tokens > 3 else idx.new_zeros((0, 1), dtype=torch.float32)
    return doc_start, doc_end, log_scale, same1, same2, same3


static_sconv = ISS.static_sconv
unit_sconv = ISS.unit_sconv
dynamic_sconv = ISC.dynamic_sconv
_BLOCK_AR = IAR2.block_attn_res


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


def message_attn_res_all(
    prev_normed_blocks: list,
    prev_hidden: torch.Tensor,
    queries: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
):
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
    return out.to(out_dtype).permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    dt = m.dtype
    hf, mf = h.float(), m.float()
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
    key_rmsnorm: bool,
    eps: float,
    ve_add: torch.Tensor = None,
    ve_scale: torch.Tensor = None,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = unweighted_rms_norm_f32(k_conv, eps).to(dt) if key_rmsnorm else l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    if ve_add is not None:
        v_raw = (v_raw.float() * ve_scale + ve_add.float()).to(dt) if ve_scale is not None else (v_raw + ve_add)
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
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
    key_rmsnorm: bool,
    eps: float,
    ve_add: torch.Tensor = None,
    ve_scale: torch.Tensor = None,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(dt)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = unweighted_rms_norm_f32(k_conv, eps).to(dt) if key_rmsnorm else l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    if ve_add is not None:
        v_raw = (v_raw.float() * ve_scale + ve_add.float()).to(dt) if ve_scale is not None else (v_raw + ve_add)
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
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
    pa_scale: torch.Tensor = None,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
    out = static_sconv(proj, pa_sconv_w, same1, same2, same3).float()
    return out * pa_scale.float() if pa_scale is not None else out


def _mlp_and_sconv_prenormed(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    dt: torch.dtype,
    pm_scale: torch.Tensor = None,
    gu_sconv_w: torch.Tensor = None,
):
    if gu_sconv_w is not None:
        gu = F.linear(h, torch.cat([wg.to(dt), wu.to(dt)], dim=0))
        gu = unit_sconv(gu, gu_sconv_w, same1, same2, same3)
        gate_t, up_t = gu.chunk(2, dim=-1)
        gate = gate_t.float()
        up = up_t.float()
    else:
        gate = F.linear(h, wg.to(dt)).float()
        up = F.linear(h, wu.to(dt)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(dt)
    out = F.linear(act, wd.to(dt))
    res = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return res * pm_scale.float() if pm_scale is not None else res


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
    dt: torch.dtype,
    pm_scale: torch.Tensor = None,
    gu_sconv_w: torch.Tensor = None,
):
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(dt)
    return _mlp_and_sconv_prenormed(
        h, wg, wu, wd, pm_sconv_w, same1, same2, same3, gate_cap, up_cap, dt, pm_scale, gu_sconv_w,
    )


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_MLP_POST_NORMED = _mlp_and_sconv_prenormed
_COMPILED_BLOCKS = False


def compile_blocks(**kw):
    """Compile fixed-shape dense projection/norm/short-conv/gate stages; Triton/FA3 attention runs directly."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE, _COMPILED_BLOCKS
    if _COMPILED_BLOCKS:
        return
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MLP_POST_NORMED = torch.compile(_mlp_and_sconv_prenormed, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)
    _COMPILED_BLOCKS = True


@contextlib.contextmanager
def uncompiled_blocks():
    """Temporarily restore eager block helpers during variable-length eval to prevent Inductor recompiles."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE
    saved = (_SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE)
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MLP_POST_NORMED = _mlp_and_sconv_prenormed
    _MSG_GATE = _msg_gate_fn
    try:
        yield
    finally:
        _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE = saved


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int, has_ve: bool = False, has_tok_ve: bool = False):
        super().__init__()
        D = int(c["hidden"])
        H = int(c["heads"])
        KV = int(c["kv_heads"])
        hd = int(c["head_dim"])
        I = int(c.get("mlp_dim", c.get("inter", 3072)))
        d_rel = int(c["d_rel"])
        rel_ext = int(c["rel_extent"])
        sconv = int(c["sconv_kernel_size"])
        full_every = max(1, int(c.get("full_attn_every", 6)))
        full_off = int(c.get("full_attn_offset", 5))

        self.layer_idx = layer_idx
        self.is_sliding = ((layer_idx + 1) % full_every) != ((full_off + 1) % full_every)
        self.is_loop_layer = (int(c.get("loop_num_passes", 1)) > 1) and (
            int(c["loop_start"]) <= layer_idx < int(c["loop_end"])
        )
        self.is_block_boundary = (layer_idx % int(c["n_layers_per_attn_res_block"]) == 0)
        self.ar_reset_boundary = bool(c.get("ar_reset_boundary", True))
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.mlp_dim = I
        self.window = int(c["sliding_window_size"])
        self.rel_ext = rel_ext
        self.fourier_rel_near = int(c.get("fourier_rel_near", 0))
        self.fourier_rel_freqs = int(c.get("fourier_rel_freqs", 32))
        self.qk_clip = float(c["qk_l2_clip_threshold"])
        self.rel_clip = float(c["rel_l2_clip_threshold"])
        self.key_rmsnorm = bool(c.get("key_rmsnorm", False))
        self.gate_cap = float(c["mlp_gate_softcap"])
        self.up_cap = float(c["mlp_up_softcap"])
        self.eps = float(c["eps"])
        self.use_sublayer_scale = bool(c.get("sublayer_scale", True))
        self.pa_init = float(c.get("post_attn_scale_init", 2.0))
        self.pm_init = float(c.get("post_mlp_scale_init", 0.5))
        self.use_xsa_full = bool(c.get("use_xsa_full", False)) and (not self.is_sliding)
        self.use_x0_mlp_anchor = bool(c.get("use_x0_mlp_anchor", False))
        self.x0_mlp_mode = str(c.get("x0_mlp_mode", "pre"))
        self.use_canon_d = bool(c.get("use_canon_d", False))
        self.use_lexmix_v = bool(c.get("use_lexmix_v", False))
        self.lexmix_gate_init = float(c.get("lexmix_gate_init", -1.5))
        self.has_ve = bool(has_ve)
        self.has_tok_ve = bool(has_tok_ve)
        self.tok_ve_gate_bias_init = float(c.get("tok_ve_gate_bias", -1.5))
        if self.has_tok_ve:
            self.tok_ve_gate = nn.Linear(D, KV, bias=False)
            self.tok_ve_gate.weight._force_adam = True
            self.tok_ve_gate_bias = nn.Parameter(torch.full((KV,), self.tok_ve_gate_bias_init))
        else:
            self.tok_ve_gate = None
            self.register_parameter("tok_ve_gate_bias", None)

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
        if self.has_ve:
            self.ve_proj = nn.Linear(D, KV * hd, bias=False)
            self.ve_gate_bias = nn.Parameter(
                torch.full((KV,), self.lexmix_gate_init if self.use_lexmix_v else 0.0)
            )
        else:
            self.ve_proj = None
            self.register_parameter("ve_gate_bias", None)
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
        if self.use_sublayer_scale:
            self.post_attn_scale = nn.Parameter(torch.full((D,), self.pa_init))
            self.post_mlp_scale = nn.Parameter(torch.full((D,), self.pm_init))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        if self.use_canon_d:
            self.mlp_gu_sconv = nn.Parameter(torch.zeros(sconv, 1, 2 * I))
        else:
            self.register_parameter("mlp_gu_sconv", None)
        self.down_proj = nn.Linear(I, D, bias=False)
        if self.use_x0_mlp_anchor:
            self.x0_mlp_gate = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("x0_mlp_gate", None)

        if self.is_loop_layer:
            rank = int(c.get("loop_gate_rank", 32))
            self.q_msg_gate = MessageGate(D, rank, self.eps)
            self.k_msg_gate = MessageGate(D, rank, self.eps)
            self.v_msg_gate = MessageGate(D, rank, self.eps)
            self.mlp_msg_gate = MessageGate(D, rank, self.eps)

    def _pre(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, x0_norm: torch.Tensor = None, tok_ve: torch.Tensor = None):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
        dtype = hidden_states.dtype
        if self.ve_proj is not None and x0_norm is not None:
            if self.use_lexmix_v:
                g_ve = torch.sigmoid(self.ve_gate_bias.float()).view(1, self.KV, 1).expand(-1, -1, self.hd).reshape(1, self.KV * self.hd)
                ve_add = (F.linear(x0_norm, self.ve_proj.weight.to(dtype)).float() * g_ve).to(dtype)
                ve_scale = 1.0 - g_ve
            else:
                g_ve = torch.tanh(self.ve_gate_bias.float()).view(1, self.KV, 1).expand(-1, -1, self.hd).reshape(1, self.KV * self.hd)
                ve_add = (F.linear(x0_norm, self.ve_proj.weight.to(dtype)).float() * g_ve).to(dtype)
                ve_scale = None
        else:
            ve_add = None
            ve_scale = None
        if self.is_sliding:
            if messages is None:
                q_in = k_in = v_in = IAR2.block_attn_res_rms_norm(
                    normed_blocks, hidden_states, self.attn_res_query, self.input_layernorm, self.eps, dtype
                )
            else:
                h_in = hidden_states if self.attn_res_query is None else _BLOCK_AR(
                    normed_blocks, hidden_states, self.attn_res_query, self.eps
                )
                qm, km, vm, _ = messages
                q_in = IAR2.rms_norm_bf16(self.q_msg_gate(h_in, qm), self.input_layernorm, self.eps, dtype)
                k_in = IAR2.rms_norm_bf16(self.k_msg_gate(h_in, km), self.input_layernorm, self.eps, dtype)
                v_in = IAR2.rms_norm_bf16(self.v_msg_gate(h_in, vm), self.input_layernorm, self.eps, dtype)
            q, k, v, rel_states, sinks = _SLIDE_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv,
                self.v_proj.weight, self.v_sconv,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.key_rmsnorm, self.eps,
                ve_add, ve_scale,
            )
        else:
            if messages is None:
                q_in, k_in, v_in = IAR2.block_attn_res_rms_norm_3way(
                    normed_blocks, hidden_states, self.attn_res_query,
                    self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm,
                    self.eps, dtype,
                )
            else:
                if self.attn_res_query is None:
                    qh = kh = vh = hidden_states
                else:
                    qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
                qm, km, vm, _ = messages
                q_in = IAR2.rms_norm_bf16(self.q_msg_gate(qh, qm), self.q_input_layernorm, self.eps, dtype)
                k_in = IAR2.rms_norm_bf16(self.k_msg_gate(kh, km), self.k_input_layernorm, self.eps, dtype)
                v_in = IAR2.rms_norm_bf16(self.v_msg_gate(vh, vm), self.v_input_layernorm, self.eps, dtype)
            q, k, v, rel_states, sinks = _FULL_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                log_scale, same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.key_rmsnorm, self.eps,
                ve_add, ve_scale,
            )
        if tok_ve is not None and self.tok_ve_gate is not None:
            g_tve = (
                2.0 * torch.sigmoid(
                    F.linear(q_in, self.tok_ve_gate.weight.to(dtype)).float() + self.tok_ve_gate_bias.float()
                )
            ).unsqueeze(-1)
            v = (v.float() + g_tve * tok_ve.float().view(-1, self.KV, self.hd)).to(dtype)
        return q, k, v, rel_states, sinks, q_in

    def _attn(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rel_states: torch.Tensor,
        sinks: torch.Tensor,
        meta,
    ):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
        use_fourier = (
            self.fourier_rel_near > 0
            and self.fourier_rel_near < self.rel_ext
            and self.fourier_rel_freqs > 0
            and IAF is not None
        )
        if _HAS_TRITON and q.is_cuda:
            if use_fourier:
                out = IAF.inkling_attn_fourier(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                    self.fourier_rel_near, self.fourier_rel_freqs,
                )
            else:
                out = SBA.inkling_split_band_attn(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                )
        else:
            w_rel = (
                IAF.projected_rel_proj(self.rel_proj.weight, self.fourier_rel_near, self.fourier_rel_freqs)
                if use_fourier
                else self.rel_proj.weight
            )
            out = inkling_attn_ref(
                q, k, v, rel_states, w_rel, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
            )
        if self.use_xsa_full:
            # Zero-param Exclusive Self-Attention (arXiv:2603.09078) on global full-32K layers:
            # project out self-value component along token t's own normalized V vector (100% causal).
            n_rep = self.H // self.KV
            v_rep = v if n_rep == 1 else v.repeat_interleave(n_rep, dim=1)
            vn = F.normalize(v_rep.float(), dim=-1, eps=1e-6)
            yf = out.float()
            out = (yf - (yf * vn).sum(dim=-1, keepdim=True) * vn).to(out.dtype)
        return out

    def _post(
        self,
        attn_out: torch.Tensor,
        q_in: torch.Tensor,
        hidden_states: torch.Tensor,
        normed_blocks: list,
        messages,
        meta,
        x0_norm: torch.Tensor = None,
    ):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states
        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3, self.post_attn_scale,
        )
        if self.is_block_boundary:
            normed_br = IAR2.unweighted_rms_norm_bf16(block_residual, self.eps, dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32 if self.ar_reset_boundary else (block_residual.float() + a_f32)
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        if messages is None:
            if self.x0_mlp_gate is None or x0_norm is None:
                m_h = IAR2.block_attn_res_rms_norm(
                    mlp_blocks, residual, self.mlp_res_query, self.post_attention_layernorm, self.eps, dtype
                )
            elif self.x0_mlp_mode == "post":
                m_h = IAR2.block_attn_res_rms_norm(
                    mlp_blocks, residual, self.mlp_res_query, self.post_attention_layernorm, self.eps, dtype
                )
                m_h = (m_h.float() + self.x0_mlp_gate.float() * x0_norm.float()).to(dtype)
            else:
                m_in = IAR2.block_attn_res(mlp_blocks, residual, self.mlp_res_query, self.eps)
                m_in = m_in + self.x0_mlp_gate.float() * x0_norm.float()
                m_h = IAR2.rms_norm_bf16(m_in, self.post_attention_layernorm, self.eps, dtype)
            m_f32 = _MLP_POST_NORMED(
                m_h, self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3,
                self.gate_cap, self.up_cap, dtype, self.post_mlp_scale, self.mlp_gu_sconv,
            )
        else:
            m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
            if messages is not None:
                m_in = self.mlp_msg_gate(m_in, messages[3])
            if self.x0_mlp_gate is not None and x0_norm is not None and self.x0_mlp_mode == "post":
                m_h = IAR2.rms_norm_bf16(m_in, self.post_attention_layernorm, self.eps, dtype)
                m_h = (m_h.float() + self.x0_mlp_gate.float() * x0_norm.float()).to(dtype)
                m_f32 = _MLP_POST_NORMED(
                    m_h, self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                    self.post_mlp_sconv, same1, same2, same3,
                    self.gate_cap, self.up_cap, dtype, self.post_mlp_scale, self.mlp_gu_sconv,
                )
            else:
                if self.x0_mlp_gate is not None and x0_norm is not None:
                    m_in = m_in + self.x0_mlp_gate.float() * x0_norm.float()
                m_f32 = _MLP_POST(
                    m_in, self.post_attention_layernorm,
                    self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                    self.post_mlp_sconv, same1, same2, same3,
                    self.gate_cap, self.up_cap, self.eps, dtype, self.post_mlp_scale, self.mlp_gu_sconv,
                )
        return (residual + m_f32).to(dtype), normed_br

    def forward_split_ckpt(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, x0_norm: torch.Tensor = None, tok_ve: torch.Tensor = None):
        """Split checkpointing (`sr-71`): checkpoint `_pre` and `_post`, never replay `_attn` (`24` attn fwds vs `42`)."""
        q, k, v, rel_states, sinks, q_in = grad_ckpt(
            self._pre, hidden_states, normed_blocks, messages, meta, x0_norm, tok_ve, use_reentrant=False
        )
        attn_out = self._attn(q, k, v, rel_states, sinks, meta)
        return grad_ckpt(
            self._post, attn_out, q_in, hidden_states, normed_blocks, messages, meta, x0_norm, use_reentrant=False
        )

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, x0_norm: torch.Tensor = None, tok_ve: torch.Tensor = None):
        q, k, v, rel_states, sinks, q_in = self._pre(hidden_states, normed_blocks, messages, meta, x0_norm, tok_ve)
        attn_out = self._attn(q, k, v, rel_states, sinks, meta)
        return self._post(attn_out, q_in, hidden_states, normed_blocks, messages, meta, x0_norm)


def _prev_primes(limit: int, count: int) -> list:
    """Return `count` largest distinct primes <= max(limit, 17) deterministically."""
    n = max(int(limit), 17)
    out = []
    while len(out) < count and n >= 2:
        is_p = (n == 2) or (n % 2 == 1)
        d = 3
        while is_p and d * d <= n:
            if n % d == 0:
                is_p = False
            d += 2
        if is_p:
            out.append(n)
        n -= 1
    while len(out) < count:
        out.append(17)
    return out


class HydraNgramSource(nn.Module):
    """Pure-static <eos>-isolated NextTransformer Hydra hashed {2,3}-gram Block-AttnRes depth source.

    100% pure-static causal LM (Rule-1 compliant: fixed learned embedding tables indexed by causal
    previous-token polynomial hashes inside the same document; zero test-time adaptation or cache).
    Parameterized per NextTransformer Hydra (`init_std=0.80`, AdamW table WD `0.15`, zero-init `proj`
    in AdamW so step 0 matches baseline Inkling identically and multi-epoch overfitting is eliminated).
    """

    _COEFFS = (
        (1000003, 1000033, 1000037, 1315423911),
        (1000039, 1000081, 1000099, 2654435761),
        (1000117, 1000121, 1000133, 2246822519),
        (1000151, 1000159, 1000171, 3266489917),
        (1000183, 1000187, 1000193, 668265263),
        (1000199, 1000211, 1000213, 374761393),
    )

    def __init__(
        self,
        hidden: int,
        orders=(2, 3),
        heads: int = 2,
        rows: int = 65536,
        hdim: int = 64,
        init_std: float = 0.80,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.hidden = int(hidden)
        self.orders = tuple(int(o) for o in orders)
        self.heads = int(heads)
        self.hdim = int(hdim)
        self.init_std = float(init_std)
        self.eps = float(eps)
        n_tbl = len(self.orders) * self.heads
        self.primes = _prev_primes(int(rows), n_tbl)
        self.tables = nn.ModuleList([nn.Embedding(p, self.hdim) for p in self.primes])
        self.proj = nn.Linear(n_tbl * self.hdim, self.hidden, bias=False)

    @torch.no_grad()
    def reset_parameters(self, seed: int = 1337):
        dev = self.proj.weight.device
        g = torch.Generator(device=dev).manual_seed(int(seed) + 31337)
        for tbl in self.tables:
            t = torch.empty(tbl.weight.shape, device=dev, dtype=torch.float32)
            t.normal_(0.0, self.init_std, generator=g)
            tbl.weight.copy_(t.to(tbl.weight.dtype))
        self.proj.weight.zero_()

    def forward(self, ids: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        N = ids.numel()
        if N == 0:
            return torch.empty((0, self.hidden), dtype=dt, device=ids.device)
        t0 = ids.to(torch.int64) + 1
        p1 = torch.zeros_like(t0)
        m1 = torch.zeros((N,), dtype=torch.bool, device=ids.device)
        if N > 1:
            s1b = same1.reshape(-1) > 0.5
            m1[1:] = s1b
            p1[1:] = torch.where(s1b, t0[:-1], p1[:-1])
        p2 = torch.zeros_like(t0)
        m2 = torch.zeros((N,), dtype=torch.bool, device=ids.device)
        if N > 2:
            s2b = same2.reshape(-1) > 0.5
            m2[2:] = s2b
            p2[2:] = torch.where(s2b, t0[:-2], p2[:-2])

        m1_f = m1.float().unsqueeze(-1)
        m2_f = m2.float().unsqueeze(-1)
        parts = []
        k = 0
        for order in self.orders:
            for _h in range(self.heads):
                c0, c1, c2, bias = self._COEFFS[k % len(self._COEFFS)]
                prime = self.primes[k]
                if order == 2:
                    hv = ((t0 * c0 + p1 * c1 + bias) & 0x7FFFFFFFFFFFFFFF) % prime
                    emb = self.tables[k](hv).float() * m1_f
                else:
                    hv = ((t0 * c0 + p1 * c1 + p2 * c2 + bias) & 0x7FFFFFFFFFFFFFFF) % prime
                    emb = self.tables[k](hv).float() * m2_f
                parts.append(emb)
                k += 1
        cat = torch.cat(parts, dim=-1)
        normed = unweighted_rms_norm_f32(cat, self.eps).to(dt)
        return F.linear(normed, self.proj.weight.to(dt))


class Inkling2Mini(nn.Module):
    """Pure-static `Inkling 2 Mini` trunk supporting both unlooped (`loop_num_passes=1`) and looped (`>1`) modes."""

    def __init__(self, c=CONFIG, init_weights: bool = True):
        super().__init__()
        self.c = dict(CONFIG)
        self.c.update(c)
        if "mlp_dim" in c and "inter" not in c:
            self.c["inter"] = int(c["mlp_dim"])
        elif "inter" in c and "mlp_dim" not in c:
            self.c["mlp_dim"] = int(c["inter"])

        n_blk = int(self.c["n_layers_per_attn_res_block"])
        L = int(self.c["layers"])
        n_passes = int(self.c.get("loop_num_passes", 1))
        assert n_passes >= 1
        assert 0 < int(self.c["loop_start"]) <= int(self.c["loop_end"]) <= L
        assert int(self.c["loop_start"]) % n_blk == 0
        assert int(self.c["loop_end"]) % n_blk == 0

        D = int(self.c["hidden"])
        V = int(self.c["vocab"])
        num_loop = int(self.c["loop_end"]) - int(self.c["loop_start"])
        self.embed = nn.Embedding(V, D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.emb_norm = self.embed_norm  # compatibility alias for optimizer inspection

        self.use_smear = bool(self.c.get("use_smear", True))
        self.smear_alpha = float(self.c.get("smear_alpha", 0.20))
        self.smear_bias_init = float(self.c.get("smear_bias_init", -2.0))
        if self.use_smear:
            # 1D `(D,)` parameter so sphere-retracting MuonH never freezes zero-init `smear_proj` at 0.0!
            self.smear_proj = nn.Parameter(torch.zeros(D))
            self.smear_bias = nn.Parameter(torch.full((1,), self.smear_bias_init))
        else:
            self.register_parameter("smear_proj", None)
            self.register_parameter("smear_bias", None)

        self.use_hydra_ngram = bool(self.c.get("use_hydra_ngram", False))
        if self.use_hydra_ngram:
            self.hydra_ngram = HydraNgramSource(
                hidden=D,
                orders=self.c.get("hydra_ngram_orders", [2, 3]),
                heads=int(self.c.get("hydra_ngram_heads", 2)),
                rows=int(self.c.get("hydra_ngram_rows", 65536)),
                hdim=int(self.c.get("hydra_ngram_hdim", 64)),
                init_std=float(self.c.get("hydra_ngram_init_std", 0.80)),
                eps=float(self.c["eps"]),
            )
        else:
            self.hydra_ngram = None

        self.holo_mode = str(self.c.get("holo_mode", "none")).strip().lower()
        if self.holo_mode in ("both", "s0_only"):
            self.holo_projs = nn.ModuleList([nn.Linear(D, D, bias=False) for _ in range(2)])
            if self.holo_mode == "both":
                self.holo_gate = nn.Parameter(torch.zeros(D))
            else:
                self.register_parameter("holo_gate", None)
        else:
            self.holo_mode = "none"
            self.holo_projs = None
            self.register_parameter("holo_gate", None)

        use_bve = bool(self.c.get("use_boundary_ve", False))
        use_lmv = bool(self.c.get("use_lexmix_v", False))
        ve_set = set()
        if use_lmv:
            ve_set = set(range(L))
        elif use_bve:
            fe = max(1, int(self.c.get("full_attn_every", 6)))
            fo = int(self.c.get("full_attn_offset", 5))
            s_both = {i for i in range(L) if (i % n_blk == 0) or (((i + 1) % fe) == ((fo + 1) % fe))}
            s_bnd = {i for i in range(L) if (i % n_blk == 0)}
            if len(s_both) % 8 == 0:
                ve_set = s_both
            elif len(s_bnd) % 8 == 0:
                ve_set = s_bnd
            else:
                ve_set = s_both
        self.use_full_tok_ve = bool(self.c.get("use_full_tok_ve", False))
        fe_tve = max(1, int(self.c.get("full_attn_every", 6)))
        fo_tve = int(self.c.get("full_attn_offset", 5))
        tok_ve_set = {
            i for i in range(L) if ((i + 1) % fe_tve) == ((fo_tve + 1) % fe_tve)
        } if self.use_full_tok_ve else set()
        self._tok_ve_layers = tuple(sorted(tok_ve_set))
        if self._tok_ve_layers:
            tve_dim = int(self.c["kv_heads"]) * int(self.c["head_dim"])
            self.tok_ve_embeds = nn.ModuleDict(
                {str(li): nn.Embedding(V, tve_dim) for li in self._tok_ve_layers}
            )
        else:
            self.tok_ve_embeds = None
        self.layers = nn.ModuleList(
            [Block(self.c, i, has_ve=(i in ve_set), has_tok_ve=(i in tok_ve_set)) for i in range(L)]
        )
        self._need_x0_norm = bool(use_bve or use_lmv or self.c.get("use_x0_mlp_anchor", False))
        if n_passes > 1 and num_loop > 0:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)
        self.head_bias_mode = str(self.c.get("head_bias_mode", "none"))
        if self.head_bias_mode == "learn_lse0":
            self.head_bias = nn.Parameter(torch.zeros(V, dtype=torch.float32))
        elif self.head_bias_mode == "fixed_lse0":
            self.register_buffer("head_bias", torch.zeros(V, dtype=torch.float32))
        else:
            self.register_parameter("head_bias", None)

        self.register_buffer("_const_one", torch.ones(1, dtype=torch.float32), persistent=False)
        self.register_buffer("_const_zero", torch.zeros(1, dtype=torch.float32), persistent=False)
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        self.register_buffer("post_id_tau", None, persistent=True)
        self._ws_dirty = True

        if init_weights:
            self.reset_parameters(int(self.c.get("init_seed", 1337)))

    def mark_weights_dirty(self):
        self._ws_dirty = True

    @torch.no_grad()
    def set_head_bias_(self, b: torch.Tensor):
        if getattr(self, "head_bias", None) is not None:
            self.head_bias.copy_(b.to(device=self.head_bias.device, dtype=self.head_bias.dtype))
            self._ws_dirty = True

    @torch.no_grad()
    def set_post_id_tau_(self, scale):
        if scale is None:
            self.post_id_tau = None
        else:
            dev = self.lm_head.weight.device
            self.post_id_tau = scale.detach().to(device=dev, dtype=torch.float32).contiguous()

    @torch.no_grad()
    def reset_parameters(self, seed: int = None):
        if seed is None:
            seed = int(self.c.get("init_seed", 1337))
        dev = self.embed.weight.device
        g = torch.Generator(device=dev).manual_seed(int(seed))

        def tn(shape, gen=g):
            t = torch.empty(shape, device=dev, dtype=torch.float32)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=gen)

        D = int(self.c["hidden"])
        sconv_std = float(self.c.get("sconv_init_std", 0.02))
        z_emb = tn(self.embed.weight.shape)
        emb_div = math.sqrt(D) if bool(self.c.get("emb_sqrtD", False)) else float(D)
        self.embed.weight.copy_(z_emb / emb_div)
        if bool(self.c.get("indep_head", True)):
            g_head = torch.Generator(device=dev).manual_seed(int(seed) + 10007)
            z_head = tn(self.lm_head.weight.shape, gen=g_head)
            self.lm_head.weight.copy_(z_head / math.sqrt(D))
        else:
            self.lm_head.weight.copy_(z_emb / math.sqrt(D))

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if getattr(self, "head_bias", None) is not None:
            self.head_bias.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()
        if self.use_smear:
            self.smear_proj.zero_()
            self.smear_bias.fill_(self.smear_bias_init)
        if self.hydra_ngram is not None:
            self.hydra_ngram.reset_parameters(int(seed))
        if self.holo_projs is not None:
            if self.holo_gate is not None:
                self.holo_gate.zero_()
            n_h = max(1, len(self.holo_projs))
            for hk, hm in enumerate(self.holo_projs):
                g_h = torch.Generator(device=dev).manual_seed(int(seed) + 9091 + hk)
                hm.weight.copy_(tn(hm.weight.shape, gen=g_h) / math.sqrt(float(n_h) * hm.weight.shape[1]))
        if self.tok_ve_embeds is not None:
            for emb_ve in self.tok_ve_embeds.values():
                emb_ve.weight.zero_()

        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if blk.is_loop_layer and bool(self.c.get("quiet_msg_gate", True)):
                for mg in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate):
                    mg.forget_gate_proj.weight.zero_()
                    mg.message_gate_proj.weight.zero_()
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
                blk.post_attn_scale.fill_(blk.pa_init)
                blk.post_mlp_scale.fill_(blk.pm_init)
            down_r = float(self.c.get("down_proj_radius", 1.0))
            if down_r != 1.0:
                blk.down_proj.weight.mul_(down_r)
            if blk.ve_gate_bias is not None:
                blk.ve_gate_bias.fill_(blk.lexmix_gate_init if blk.use_lexmix_v else 0.0)
            if blk.x0_mlp_gate is not None:
                blk.x0_mlp_gate.zero_()
            if blk.mlp_gu_sconv is not None:
                blk.mlp_gu_sconv.zero_()
            if blk.tok_ve_gate is not None:
                blk.tok_ve_gate.weight.zero_()
                blk.tok_ve_gate_bias.fill_(blk.tok_ve_gate_bias_init)
        self._ws_dirty = True

    def init_weights(self, seed: int = 1337):
        self.reset_parameters(seed)

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        hydra = sum(p.numel() for p in self.hydra_ngram.parameters()) if self.hydra_ngram is not None else 0
        non_emb = total - emb - head - hydra
        loop_s = int(self.c["loop_start"])
        loop_e = int(self.c["loop_end"])
        n_passes = int(self.c.get("loop_num_passes", 1))
        loop_layer_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
        msg_gate_params = 0
        if n_passes > 1:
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
            + max(0, n_passes - 1) * (loop_layer_params - msg_gate_params + mq_numel)
        )
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head,
            hydra_params=hydra,
            embed_plus_head_params=emb + head,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
            logical_non_embed_activations=logical_non_emb,
        )

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16 (CUDA) or fp32 (CPU)."""
        n_toks = ids.numel()
        use_bf16 = ids.is_cuda or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
        dt = torch.bfloat16 if use_bf16 else torch.float32
        if n_toks == 0:
            return torch.empty((0, int(self.c["hidden"])), dtype=dt, device=ids.device)

        n_passes = int(self.c["loop_num_passes"]) if num_passes is None else int(num_passes)
        eps = float(self.c["eps"])
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens,
            n_toks,
            int(self.c["log_scaling_n_floor"]),
            float(self.c["log_scaling_alpha"]),
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens)

        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            raw = LEX.embed(ids, self.embed.weight, self.surface_rows).to(dt)
        else:
            raw = self.embed(ids).to(dt)

        neftune_rel = float(self.c.get("neftune_rel", 0.0))
        if self.training and neftune_rel > 0.0:
            rms = raw.float().pow(2).mean(dim=-1, keepdim=True).add_(1e-6).sqrt_()
            raw = (raw.float() + torch.randn_like(raw, dtype=torch.float32) * (neftune_rel * rms)).to(dt)
        emb_drop = float(self.c.get("emb_drop", 0.0))
        if self.training and emb_drop > 0.0:
            raw = F.dropout(raw, p=emb_drop, training=True)

        hidden_states = IAR2.rms_norm_bf16(raw, self.embed_norm, eps, dt)
        if self.use_smear:
            g_sm = self.smear_alpha * torch.sigmoid(
                F.linear(hidden_states, self.smear_proj.unsqueeze(0).to(dt)).float() + self.smear_bias.float()
            )
            if n_toks > 1:
                prev_h = F.pad((hidden_states[:-1].float() * same1), (0, 0, 1, 0))
            else:
                prev_h = torch.zeros_like(hidden_states, dtype=torch.float32)
            hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(dt)

        hp = None
        if self.holo_projs is not None and IHE is not None:
            hb = IHE.holo_ema_dual(hidden_states, doc_start, doc_end, cu_seqlens)
            w_holo = torch.cat([hm.weight.to(hb.dtype) for hm in self.holo_projs], dim=1)
            hp = F.linear(hb, w_holo).float()
            if self.holo_mode == "both" and self.holo_gate is not None:
                hidden_states = (hidden_states.float() + self.holo_gate.float() * hp).to(dt)

        x0_norm = IAR2.unweighted_rms_norm_bf16(hidden_states, eps, dt) if self._need_x0_norm else None
        normed_blocks: list = []
        if self.hydra_ngram is not None:
            u_mem = self.hydra_ngram(ids, same1, same2, dt)
            if hp is not None:
                u_hp = hp * (hp.pow(2).mean(dim=-1, keepdim=True) + eps).rsqrt()
                comb = u_mem.float() + u_hp
                comb = comb * (comb.pow(2).mean(dim=-1, keepdim=True) + eps).rsqrt()
                normed_blocks.append(comb.to(dt))
            else:
                normed_blocks.append(u_mem)
        elif hp is not None:
            u_hp = hp * (hp.pow(2).mean(dim=-1, keepdim=True) + eps).rsqrt()
            normed_blocks.append(u_hp.to(dt))

        tok_ve_map = (
            {li: self.tok_ve_embeds[str(li)](ids) for li in self._tok_ve_layers}
            if self.tok_ve_embeds is not None
            else None
        )
        loop_start = int(self.c["loop_start"])
        loop_end = int(self.c["loop_end"])

        for blk in self.layers[:loop_start]:
            tve = tok_ve_map.get(blk.layer_idx) if tok_ve_map is not None else None
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0_norm, tve)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)
        use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_loop", True))

        for blk in self.layers[loop_start:loop_end]:
            tve = tok_ve_map.get(blk.layer_idx) if tok_ve_map is not None else None
            if use_ckpt:
                new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, None, meta, x0_norm, tve)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0_norm, tve)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        for _ in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps, dt)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs_i = all_msgs[li].unbind(0)
                tve = tok_ve_map.get(blk.layer_idx) if tok_ve_map is not None else None
                if use_ckpt:
                    new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, msgs_i, meta, x0_norm, tve)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, x0_norm, tve)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        for blk in self.layers[loop_end:]:
            tve = tok_ve_map.get(blk.layer_idx) if tok_ve_map is not None else None
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0_norm, tve)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        out_dt = torch.bfloat16 if hidden_states.is_cuda else torch.float32
        return IAR2.block_attn_res_rms_norm(normed_blocks, hidden_states, self.final_input_query, self.norm, eps, out_dt)


MHGAU = Inkling2Mini


class _M:
    """Pure-static causal LM wrapper (Group B, Rule-1 compliant, fully static weights).
    Supports K=1 single trunk or K>=2 pure-static Hybrid Linear + PoE log-probability ensemble.
    """

    def __init__(self, models, weights, tok, device, context: int, beta_geo: float = 0.0, alpha_poe: float = 1.0):
        if isinstance(models, nn.Module):
            models = [models]
        self.models = list(models)
        self.model = self.models[0]
        w = [max(1e-8, float(x)) for x in (weights if weights else [1.0 / len(self.models)] * len(self.models))]
        s = sum(w)
        self.weights = [x / s for x in w]
        self.log_weights = [math.log(max(1e-12, x)) for x in self.weights]
        self.beta_geo = min(max(float(beta_geo), 0.0), 1.0)
        self.alpha_poe = min(max(float(alpha_poe), 0.5), 2.0)
        self.poe_weights = [self.alpha_poe * x for x in self.weights]
        self.tok = tok
        self.device = device
        self.bos_id = None
        self.eos_id = int(self.model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self._is_custom = isinstance(tok, CopyTikTok)
        self._w_t_caches = [None] * len(self.models)
        self._mm_fp32_out = None

    def _get_head_t(self, m_idx: int, dtype: torch.dtype) -> torch.Tensor:
        m = self.models[m_idx]
        W = m.lm_head.weight
        s_rows = m.head_surface_rows
        s_ver = (s_rows.data_ptr(), s_rows._version) if (s_rows is not None and s_rows.numel() > 0) else None
        key = (W.data_ptr(), W._version, s_ver, dtype, W.device)
        entry = self._w_t_caches[m_idx]
        if entry is None or entry[0] != key:
            W_comp = LEX.compose_vocab(W, s_rows) if s_ver is not None else W
            W_t = W_comp.detach().to(dtype).t().contiguous()
            self._w_t_caches[m_idx] = (key, W_t)
            return W_t
        return entry[1]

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
        return self.tok.decode(list(ids), skip_special_tokens=False)

    @torch.no_grad()
    def _proj_chunk(
        self, h_slice: torch.Tensor, W_t: torch.Tensor, dst: torch.Tensor,
        cap: float = 0.0, bias_f32: torch.Tensor = None, row_scale_f32: torch.Tensor = None,
    ):
        if self._mm_fp32_out is None:
            if h_slice.is_cuda and h_slice.dtype == torch.bfloat16:
                try:
                    torch.mm(h_slice[:1], W_t, out=dst[:1], out_dtype=torch.float32)
                    self._mm_fp32_out = True
                except Exception:
                    self._mm_fp32_out = False
            else:
                self._mm_fp32_out = False
        if self._mm_fp32_out:
            torch.mm(h_slice, W_t, out=dst, out_dtype=torch.float32)
        else:
            dst.copy_((h_slice @ W_t).float())
        if bias_f32 is not None:
            dst.add_(bias_f32)
        if cap > 0.0:
            dst.div_(cap).tanh_().mul_(cap)
        if row_scale_f32 is not None:
            dst.mul_(row_scale_f32.unsqueeze(-1))

    @torch.no_grad()
    def logits(self, ids):
        ids = ids.to(self.device)
        B, T = ids.shape
        assert T <= self.context
        N = B * T
        V = self.model.lm_head.weight.shape[0]
        if N == 0:
            return torch.empty((B, T, V), dtype=torch.float32, device=self.device)
        cu, max_len = doc_boundaries(ids, eos_id=self.eos_id)
        ids_flat = ids.reshape(-1)

        chunk = 4096
        out = torch.empty((N, V), dtype=torch.float32, device=self.device)
        if len(self.models) == 1:
            h = self.model.hidden(ids_flat, cu, max(1, max_len))
            W_t = self._get_head_t(0, h.dtype)
            cap = float(self.model.c.get("logit_softcap", 0.0))
            hb0 = self.model.head_bias.detach().float() if getattr(self.model, "head_bias", None) is not None else None
            pit0 = self.model.post_id_tau.detach().float() if getattr(self.model, "post_id_tau", None) is not None else None
            for i in range(0, N, chunk):
                j = min(N, i + chunk)
                rs0 = pit0[ids_flat[i:j]] if pit0 is not None else None
                self._proj_chunk(h[i:j], W_t, out[i:j], cap=cap, bias_f32=hb0, row_scale_f32=rs0)
            return out.view(B, T, V)

        hs = []
        W_ts = []
        caps = []
        hbs = []
        pits = []
        for k, m in enumerate(self.models):
            hk = m.hidden(ids_flat, cu, max(1, max_len))
            hs.append(hk)
            W_ts.append(self._get_head_t(k, hk.dtype))
            caps.append(float(m.c.get("logit_softcap", 0.0)))
            hbs.append(m.head_bias.detach().float() if getattr(m, "head_bias", None) is not None else None)
            pits.append(m.post_id_tau.detach().float() if getattr(m, "post_id_tau", None) is not None else None)

        bg = self.beta_geo
        buf = torch.empty((min(chunk, N), V), dtype=torch.float32, device=self.device)
        geo_buf = (
            torch.empty((min(chunk, N), V), dtype=torch.float32, device=self.device)
            if (1e-7 < bg < 1.0 - 1e-7)
            else None
        )
        log_1m_bg = math.log(max(1e-12, 1.0 - bg)) if geo_buf is not None else 0.0
        log_bg = math.log(max(1e-12, bg)) if geo_buf is not None else 0.0

        for i in range(0, N, chunk):
            j = min(N, i + chunk)
            sz = j - i
            ids_c = ids_flat[i:j]
            acc = out[i:j]
            sc = buf[:sz]
            rs0 = pits[0][ids_c] if pits[0] is not None else None
            self._proj_chunk(hs[0][i:j], W_ts[0], acc, cap=caps[0], bias_f32=hbs[0], row_scale_f32=rs0)
            acc.copy_(F.log_softmax(acc, dim=-1))
            if bg <= 1e-7:
                acc.add_(self.log_weights[0])
                for k in range(1, len(self.models)):
                    rsk = pits[k][ids_c] if pits[k] is not None else None
                    self._proj_chunk(hs[k][i:j], W_ts[k], sc, cap=caps[k], bias_f32=hbs[k], row_scale_f32=rsk)
                    sc.copy_(F.log_softmax(sc, dim=-1))
                    sc.add_(self.log_weights[k])
                    torch.logaddexp(acc, sc, out=acc)
            elif bg >= 1.0 - 1e-7:
                acc.mul_(self.poe_weights[0])
                for k in range(1, len(self.models)):
                    rsk = pits[k][ids_c] if pits[k] is not None else None
                    self._proj_chunk(hs[k][i:j], W_ts[k], sc, cap=caps[k], bias_f32=hbs[k], row_scale_f32=rsk)
                    sc.copy_(F.log_softmax(sc, dim=-1))
                    acc.add_(sc, alpha=self.poe_weights[k])
                acc.copy_(F.log_softmax(acc, dim=-1))
            else:
                gb = geo_buf[:sz]
                gb.copy_(acc).mul_(self.poe_weights[0])
                acc.add_(self.log_weights[0])
                for k in range(1, len(self.models)):
                    rsk = pits[k][ids_c] if pits[k] is not None else None
                    self._proj_chunk(hs[k][i:j], W_ts[k], sc, cap=caps[k], bias_f32=hbs[k], row_scale_f32=rsk)
                    sc.copy_(F.log_softmax(sc, dim=-1))
                    gb.add_(sc, alpha=self.poe_weights[k])
                    sc.add_(self.log_weights[k])
                    torch.logaddexp(acc, sc, out=acc)
                gb.copy_(F.log_softmax(gb, dim=-1))
                acc.add_(log_1m_bg)
                gb.add_(log_bg)
                torch.logaddexp(acc, gb, out=acc)
        return out.view(B, T, V)


_BF16_PRECAST_SUFFIXES = (
    ".q_proj.weight",
    ".k_proj.weight",
    ".v_proj.weight",
    ".ve_proj.weight",
    ".sink_proj.weight",
    ".rel_linear.weight",
    ".o_gate_proj.weight",
    ".o_proj.weight",
    ".gate_proj.weight",
    ".up_proj.weight",
    ".down_proj.weight",
    "holo_projs.0.weight",
    "holo_projs.1.weight",
    ".tok_ve_gate.weight",
)


def _load_inkling_fast(m_cfg: dict, ckpt_path: str, device) -> Inkling2Mini:
    """Zero-RNG meta-device Inkling2Mini loader (`assign=True`, CUDA-only bf16 trunk linear precast)."""
    dev = torch.device(device)
    precast_bf16 = (dev.type == "cuda") or (os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1")
    with torch.device("meta"):
        m = Inkling2Mini(m_cfg, init_weights=False)
    sd = torch.load(ckpt_path, map_location=dev)
    for k, v in list(sd.items()):
        if torch.is_tensor(v):
            if v.is_floating_point():
                tgt_dt = torch.bfloat16 if (precast_bf16 and k.endswith(_BF16_PRECAST_SUFFIXES)) else torch.float32
                if v.device != dev or v.dtype != tgt_dt or not v.is_contiguous():
                    sd[k] = v.to(device=dev, dtype=tgt_dt).contiguous()
            elif not v.is_floating_point() and (v.device != dev or not v.is_contiguous()):
                sd[k] = v.to(device=dev).contiguous()
    pit = sd.pop("post_id_tau", None)
    m.load_state_dict(sd, assign=True)
    if pit is not None:
        m.post_id_tau = pit.to(device=dev, dtype=torch.float32).contiguous()
    m._const_one = torch.ones(1, dtype=torch.float32, device=dev)
    m._const_zero = torch.zeros(1, dtype=torch.float32, device=dev)
    m.eval()
    return m


_load_mhgau_fast = _load_inkling_fast


def load(out_dir, device):
    cfg = json.load(open(os.path.join(out_dir, "config.json")))
    ens_ckpts = cfg.get("ensemble_ckpts")
    ens_weights = cfg.get("ensemble_weights")
    beta_geo = float(cfg.get("ensemble_beta_geo", 0.0))
    alpha_poe = float(cfg.get("ensemble_alpha_poe", 1.0))
    models = []
    if isinstance(ens_ckpts, list) and len(ens_ckpts) >= 2:
        ens_cfgs = cfg.get("ensemble_model_cfgs") or [cfg["model"]] * len(ens_ckpts)
        for ck_name, m_cfg in zip(ens_ckpts, ens_cfgs):
            models.append(_load_inkling_fast(m_cfg, os.path.join(out_dir, ck_name), device))
    else:
        models.append(_load_inkling_fast(cfg["model"], os.path.join(out_dir, "model.pt"), device))

    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)

    return _M(models, ens_weights, tok, device, cfg["model"]["seq_len"], beta_geo=beta_geo, alpha_poe=alpha_poe)
