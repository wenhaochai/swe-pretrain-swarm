"""Inkling-2-MoE (`sr-13` Group A `#66ec4d6`): Looped 5:1 Sliding/Full ShortConv-LagBias Trunk + Shared/Coarse-Routed MoE.

Builds on:
  - `/opt/start/arch/inkling_2_mini` (Thinking Machines Lab Inkling 2 Mini looped architecture, Apache-2.0)
  - `sr-72/d-inkling-attn` (`InklingAttnFused` SM90 0-spill in-register relative lag bias kernel, with `_bwd_dq_kernel` fix)
  - `sr-35/exp04-scaled420m-hybrid-swigluttt-2h@e3b8d3a9` (`CopyTikTok` 32K superword BPE + compile-away `SurfaceEmbedding`)

Architecture (`D=1024, H=16, KV=4, hd=64`, `12` physical layers -> `24` logical layer visits = `3 + 3*6 + 3`):
  - Hybrid 5:1 sliding-window (`1024`) : full (`32768`) causal attention (`layers 5, 11` full; `10` layers sliding).
  - Causal short depthwise conv (`k=4`, static on sliding, input-conditioned dynamic on full + post-attn & post-MLP),
    input-conditioned relative lag bias (`d_rel=16, rel_extent=1024`), attention sink logit, Q/K L2 norm clip,
    Block Attention Residuals (`block_size=3`), and cross-pass `MessageGate` (`rank=16`).
  - `--moe_enable 1` (default): `first_k_dense=3` prelude layers (`0..2`) use dense `SoftcappedSwiGLU(1024, 3072)`;
    looped core (`3..8`, `3` passes) & coda (`9..11`, `1` pass) use `InklingLoopMoE`:
      * `1` Shared `SoftcappedSwiGLU(1024, 1536)` + `Top-2` of `E=8` Coarse Routed `SoftcappedSwiGLU(1024, 768)`
        (`1536 + 2 * 768 = 3072` -> exact `1.000x` active FFN FLOPs & `231M` active params, `376M` physical / `518M` logical).
      * Per-pass Sigmoid-`SqrtGate` router (`router_weight[P, E, D]`) + loss-free `router_bias[P, E]` frozen at WSD cooldown.
      * Zero-sync 16-row-aligned `GroupedMMFn` (`torch._grouped_mm`) in CUDA training; fixed-chunk dense-row GEMMs in
        `eval()` (`M.logits`) for `0.0` bitwise causal prefix invariance (`causal_check` & `--stateless` compliant).
  - `--moe_enable 0`: exact paired Dense `Inkling 2 Mini` control (`all 12 layers` dense `SoftcappedSwiGLU(1024, 3072)`).

Spec 8.2 interface: `load(out_dir, device) -> M` with `tokenize / detokenize / token_offsets / bos_id / context / logits`.
"""
import contextlib
import json
import math
import os
import pickle
import re

import numpy as np
import tiktoken
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

try:
    import triton  # noqa: F401
    from inkling_attn_fused import InklingAttnFused, inkling_attn_fused, precompute_block_bounds
    _HAS_FUSED_ATTN = True
except Exception:
    InklingAttnFused = None
    inkling_attn_fused = None
    precompute_block_bounds = None
    _HAS_FUSED_ATTN = False

try:
    from inkling_attnres import block_attn_res as _triton_block_attn_res
except Exception:
    _triton_block_attn_res = None

try:
    from inkling_static_sconv import static_sconv as _cuda_static_sconv
    _HAS_STATIC_SCONV = True
except Exception:
    _cuda_static_sconv = None
    _HAS_STATIC_SCONV = False

try:
    from inkling_split_band_attn import SplitBandInklingAttn
    _HAS_SPLIT_BAND_ATTN = True
except Exception:
    SplitBandInklingAttn = None
    _HAS_SPLIT_BAND_ATTN = False

BOS_ID, EOS_ID = 128000, 128001
SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>\n\n"

DEFAULT_CFG = dict(
    arch="inkling2_moe",
    vocab=32768,
    bos_id=BOS_ID,
    eos_id=EOS_ID,
    hidden=1024,
    inter=3072,
    layers=18,
    heads=16,
    kv_heads=4,
    head_dim=64,
    sliding_window_size=1024,
    d_rel=16,
    rel_extent=1024,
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
    loop_gate_rank=16,
    checkpoint_loop=False,
    prelude_exit_full_attn=True,
    use_split_band_attn=True,
    use_smear=True,
    indep_head=True,
    moe_enable=True,
    first_k_dense=3,
    moe_num_experts=8,
    moe_top_k=2,
    moe_shared_inter=1536,
    moe_routed_inter=768,
    split_ckpt_loop=False,
    eps=1e-6,
    seq_len=32768,
)

# ----------------------------------------------------------------------- IsoHomoCopyTikTok 32K Trajectory Tokenizer
ISO_HOMO_COPY_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)


class CopyTikTok:
    """Rust `tiktoken.Encoding` wrapper with `<system>` body macro tokens, UTF-16-safe `token_offsets`, and bijective roundtrip."""

    def __init__(
        self,
        pat_str: str,
        mergeable_ranks: dict,
        special_tokens: dict,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
        system_bodies=(),
    ):
        self.pat_str = pat_str
        self.mergeable_ranks = dict(mergeable_ranks)
        self.special_tokens = dict(special_tokens)
        self.vocab_size = int(vocab_size)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.system_bodies = tuple((str(b), int(tid)) for b, tid in system_bodies)
        self._build_runtime()

    def _build_runtime(self):
        self._enc = tiktoken.Encoding(
            name="nanotb_isohomo_bpe",
            pat_str=self.pat_str,
            mergeable_ranks=self.mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        sys_max = max((tid for _, tid in self.system_bodies), default=0)
        max_id = max(
            max(self.mergeable_ranks.values(), default=0),
            max(self.special_tokens.values(), default=0),
            sys_max,
            self.vocab_size - 1,
        )
        pb = [b""] * (max_id + 1)
        for b, tid in self.mergeable_ranks.items():
            pb[tid] = b
        for s, tid in self.special_tokens.items():
            pb[tid] = s.encode("utf-8")
        for body, tid in self.system_bodies:
            pb[tid] = body.encode("utf-8")
        self.pb = pb
        self._sys_prefix_ids = self._enc.encode(SYSTEM_HEADER, allowed_special="all") if self.system_bodies else []

        ascii_len = np.full(max_id + 1, -1, dtype=np.int16)
        byte_len = np.zeros(max_id + 1, dtype=np.int32)
        ps = [None] * (max_id + 1)
        for tid, b in enumerate(pb):
            bl = len(b)
            byte_len[tid] = bl
            if bl > 0 and max(b) < 128 and bl <= 32767:
                ascii_len[tid] = bl
            try:
                ps[tid] = b.decode("utf-8")
            except UnicodeDecodeError:
                pass
        self._ascii_len = ascii_len
        self._byte_len = byte_len
        self.pb_lens = byte_len
        self.ps = ps

    def __getstate__(self):
        return {
            "pat_str": self.pat_str,
            "mergeable_ranks": self.mergeable_ranks,
            "special_tokens": self.special_tokens,
            "vocab_size": self.vocab_size,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "system_bodies": self.system_bodies,
        }

    def __setstate__(self, state):
        self.pat_str = state["pat_str"]
        self.mergeable_ranks = state["mergeable_ranks"]
        self.special_tokens = state["special_tokens"]
        self.vocab_size = state["vocab_size"]
        self.bos_id = state["bos_id"]
        self.eos_id = state["eos_id"]
        self.system_bodies = tuple(state.get("system_bodies", ()))
        self._build_runtime()

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self.__getstate__(), f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load_file(cls, path: str) -> "CopyTikTok":
        with open(path, "rb") as f:
            st = pickle.load(f)
        obj = cls.__new__(cls)
        obj.__setstate__(st)
        return obj

    load = load_file

    def token_to_id(self, tok_str: str):
        if tok_str in self.special_tokens:
            return self.special_tokens[tok_str]
        return self.mergeable_ranks.get(tok_str.encode("utf-8"))

    def _split_system(self, text: str):
        if self.system_bodies and text.startswith(SYSTEM_HEADER):
            off = len(SYSTEM_HEADER)
            for body, tid in self.system_bodies:
                if text.startswith(body, off):
                    return tid, off + len(body)
        return None

    def encode(self, text: str) -> list:
        sp = self._split_system(text)
        if sp is not None:
            tid, rest = sp
            return [*self._sys_prefix_ids, tid, *self._enc.encode(text[rest:], allowed_special="all")]
        return self._enc.encode(text, allowed_special="all")

    def encode_native(self, text: str):
        """Bit-exact native uint32 array encoding via tiktoken.encode_to_numpy + `<system>` macro compression."""
        enc_np = getattr(self._enc, "encode_to_numpy", None)
        sp = self._split_system(text)
        if sp is not None:
            tid, rest = sp
            head = np.asarray([*self._sys_prefix_ids, tid], dtype=np.uint32)
            if enc_np is not None:
                try:
                    tail = enc_np(text[rest:], allowed_special="all")
                    return np.concatenate((head, tail))
                except UnicodeEncodeError:
                    pass
            tail_l = self._enc.encode(text[rest:], allowed_special="all")
            return np.concatenate((head, np.asarray(tail_l, dtype=np.uint32)))
        if enc_np is not None:
            try:
                return enc_np(text, allowed_special="all")
            except UnicodeEncodeError:
                pass
        return self._enc.encode(text, allowed_special="all")

    def encode_batch(self, texts: list, num_threads: int = 8) -> list:
        if not self.system_bodies:
            return self._enc.encode_batch(texts, num_threads=num_threads, allowed_special="all")
        tails = []
        heads = []
        for t in texts:
            sp = self._split_system(t)
            if sp is not None:
                tid, rest = sp
                heads.append([*self._sys_prefix_ids, tid])
                tails.append(t[rest:])
            else:
                heads.append(None)
                tails.append(t)
        enc_tails = self._enc.encode_batch(tails, num_threads=num_threads, allowed_special="all")
        return [t_ids if h is None else (h + t_ids) for h, t_ids in zip(heads, enc_tails)]

    def decode(self, ids) -> str:
        if type(ids) is list or type(ids) is tuple:
            n = len(ids)
            if n == 0:
                return ""
            ps = self.ps
            n_ps = len(ps)
            if n == 1:
                i0 = int(ids[0])
                if 0 <= i0 < n_ps:
                    s0 = ps[i0]
                    if s0 is not None:
                        return s0
                return self.pb[i0].decode("utf-8", errors="replace")
            if n == 2:
                i0 = int(ids[0])
                i1 = int(ids[1])
                if 0 <= i0 < n_ps and 0 <= i1 < n_ps:
                    s0 = ps[i0]
                    if s0 is not None:
                        s1 = ps[i1]
                        if s1 is not None:
                            return s0 + s1
                return (self.pb[i0] + self.pb[i1]).decode("utf-8", errors="replace")
        pb = self.pb
        raw = b"".join(pb[int(i)] for i in ids)
        return raw.decode("utf-8", errors="replace")

    def token_offsets(self, text: str) -> np.ndarray:
        ids = self.encode(text)
        n = len(ids)
        if n == 0:
            return np.zeros((0, 2), dtype=np.int64)

        ids_arr = np.asarray(ids, dtype=np.int64)
        al = self._ascii_len[ids_arr]
        if bool((al >= 0).all()):
            ends = np.cumsum(al, dtype=np.int64)
            if int(ends[-1]) == len(text):
                offs = np.empty((n, 2), dtype=np.int64)
                offs[0, 0] = 0
                offs[1:, 0] = ends[:-1]
                offs[:, 1] = ends
                return offs

        offs = np.empty((n, 2), dtype=np.int64)
        pb = self.pb
        al_list = al.tolist()
        pos = 0
        pend_bytes = bytearray()
        pend_toks = []
        for idx, (tid, a_len) in enumerate(zip(ids, al_list)):
            if not pend_bytes and a_len >= 0:
                nxt = pos + a_len
                offs[idx, 0] = pos
                offs[idx, 1] = nxt
                pos = nxt
                continue
            pend_bytes.extend(pb[tid])
            pend_toks.append(idx)
            try:
                s = pend_bytes.decode("utf-8", errors="strict")
                nxt = pos + len(s)
                for j in pend_toks[:-1]:
                    offs[j, 0] = pos
                    offs[j, 1] = pos
                offs[pend_toks[-1], 0] = pos
                offs[pend_toks[-1], 1] = nxt
                pos = nxt
                pend_bytes.clear()
                pend_toks.clear()
            except UnicodeDecodeError as e:
                if len(pend_bytes) - e.start >= 4 or (len(pend_bytes) - e.start >= 1 and pend_bytes[e.start] < 0xC0):
                    s = bytes(pend_bytes).decode("utf-8", errors="replace")
                    nxt = pos + len(s)
                    for j in pend_toks[:-1]:
                        offs[j, 0] = pos
                        offs[j, 1] = pos
                    offs[pend_toks[-1], 0] = pos
                    offs[pend_toks[-1], 1] = nxt
                    pos = nxt
                    pend_bytes.clear()
                    pend_toks.clear()
        if pend_toks:
            s = bytes(pend_bytes).decode("utf-8", errors="replace")
            nxt = pos + len(s)
            for j in pend_toks[:-1]:
                offs[j, 0] = pos
                offs[j, 1] = pos
            offs[pend_toks[-1], 0] = pos
            offs[pend_toks[-1], 1] = nxt
            pos = nxt
        if pos != len(text):
            offs[-1, 1] = len(text)
            if offs[-1, 0] > len(text):
                offs[-1, 0] = len(text)
        return offs


def _json_escape_bytes(b: bytes) -> bytes:
    out = bytearray()
    for ch in b:
        if ch == 0x5C:
            out.extend(b"\\\\")
        elif ch == 0x22:
            out.extend(b'\\"')
        elif ch == 0x0A:
            out.extend(b"\\n")
        elif ch == 0x09:
            out.extend(b"\\t")
        elif ch == 0x0D:
            out.extend(b"\\r")
        else:
            out.append(ch)
    return bytes(out)


def _json_unescape_bytes(b: bytes):
    out = bytearray()
    i, n = 0, len(b)
    while i < n:
        ch = b[i]
        if ch == 0x5C:
            if i + 1 >= n:
                return None
            nx = b[i + 1]
            if nx == ord("n"):
                out.append(0x0A)
            elif nx == ord("t"):
                out.append(0x09)
            elif nx == ord("r"):
                out.append(0x0D)
            elif nx == ord('"'):
                out.append(0x22)
            elif nx == ord("\\"):
                out.append(0x5C)
            elif nx == ord("/"):
                out.append(0x2F)
            else:
                return None
            i += 2
        else:
            out.append(ch)
            i += 1
    return bytes(out)


_RE_GUTTER_BYTES = re.compile(rb"^[\r\n]+ *[0-9]{1,6}\t$")


def build_transducer_conjugate_tables(tok, vocab_size: int):
    """Builds `(phi_train, bij_lut, canon_lut, stats)` for HomoConj-CE, ToolArgsTokenTagger & SurfaceEmbedding."""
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
        b_esc = _json_escape_bytes(b_seq)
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


def resolve_tokenizer_path(out_dir=None, data_dir=None) -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = []
    if out_dir:
        candidates.append(os.path.join(out_dir, "tokenizer.json"))
    if data_dir:
        abs_d = os.path.abspath(data_dir)
        candidates.extend([
            os.path.join(abs_d, "tokenizer.json"),
            os.path.join(abs_d, "tokenizer", "tokenizer.json"),
            os.path.join(os.path.dirname(abs_d), "tokenizer", "tokenizer.json"),
            os.path.join(os.path.dirname(abs_d), "tokenizer.json"),
        ])
    env_tok = os.environ.get("NANOTB_TOKENIZER")
    if env_tok:
        candidates.append(env_tok)
    candidates.extend([
        "/data/tokenizer/tokenizer.json",
        "/task/tokenizer/tokenizer.json",
        "/data/train/tokenizer.json",
        "/opt/marin_tokenizer/tokenizer.json",
        os.path.join(here, "tokenizer.json"),
    ])
    for p in candidates:
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError(f"Could not find tokenizer.json in candidates: {candidates}")


# --------------------------------------------------------------------------------------- Document Indexing & Metadata
def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids [B, T] -> (cu_seqlens int32, max_len int), strictly causal (`starts[:, 1:] = ids[:, :-1] == eos_id`)."""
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


def doc_boundaries_and_pos_np(ids_2d: np.ndarray, eos_id: int = EOS_ID):
    """Zero-GIL pure-NumPy causal document boundary builder used by `StageLoader`."""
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
    """Precompute per-token document bounds, log-position scale, and 3-lag same-document masks without host sync (`sr-54`)."""
    device = cu_seqlens.device
    if n_tokens <= 0:
        z_i = torch.zeros(0, dtype=torch.int32, device=device)
        z_f = torch.zeros(0, dtype=torch.float32, device=device)
        z_s = torch.zeros((0, 1), dtype=torch.float32, device=device)
        return z_i, z_i, z_f, z_s, z_s, z_s
    lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    both = torch.stack((cu_seqlens[:-1], cu_seqlens[1:]), dim=-1)
    bounds = torch.repeat_interleave(both, lengths, dim=0, output_size=n_tokens)
    doc_start, doc_end = (v.contiguous() for v in bounds.unbind(1))
    doc_pos = torch.arange(n_tokens, dtype=torch.int32, device=device) - doc_start
    log_scale = 1.0 + alpha * torch.log(((doc_pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same1 = (doc_pos[1:] >= 1).float().unsqueeze(-1) if n_tokens > 1 else doc_pos.new_zeros((0, 1), dtype=torch.float32)
    same2 = (doc_pos[2:] >= 2).float().unsqueeze(-1) if n_tokens > 2 else doc_pos.new_zeros((0, 1), dtype=torch.float32)
    same3 = (doc_pos[3:] >= 3).float().unsqueeze(-1) if n_tokens > 3 else doc_pos.new_zeros((0, 1), dtype=torch.float32)
    return doc_start, doc_end, log_scale, same1, same2, same3


# ---------------------------------------------------------------------------- Norms, Clips, Softcap & Causal ShortConvs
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


def static_sconv_ref(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """Reference 4-tap causal depthwise conv + scaled residual `(conv(x) + x) / sqrt(5)`, isolated at doc boundaries."""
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


def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """4-tap causal depthwise conv (`sr-54` zero-spill SM90 Triton kernel on CUDA, exact PyTorch ref on CPU)."""
    if _HAS_STATIC_SCONV and x.is_cuda:
        return _cuda_static_sconv(x, w3, same1, same2, same3)
    return static_sconv_ref(x, w3, same1, same2, same3)


from inkling_sconv import dynamic_sconv


def dynamic_sconv_ref(
    x: torch.Tensor,
    dyn_in: torch.Tensor,
    static_w3: torch.Tensor,
    w_proj: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
):
    """Reference 4-tap input-conditioned causal depthwise conv + scaled residual `(conv(x) + x) / 3`."""
    N, C = x.shape
    hd = C // num_heads
    xf = x.float()
    dt = x.dtype
    dyn_w = F.linear(dyn_in.to(dt), w_proj.to(dt)).float().view(N, num_heads, 1, 4)
    st_w = static_w3.squeeze(1).float().T.view(1, num_heads, hd, 4)
    w = (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)
    y = xf * w[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + xf) * (1.0 / 3.0)).to(dt)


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
    """Exact differentiable FP32 PyTorch reference (used for CPU smoke tests and verification)."""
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
    dist_m = idx[:, None] - idx[None, :]
    rl = rel_logits_all.permute(1, 0, 2)
    gather_idx = dist_m.clamp(0, rel_ext - 1).unsqueeze(0).expand(H, N, N)
    pos_bias = rl.gather(-1, gather_idx).masked_fill((dist_m < 0) | (dist_m >= rel_ext), 0.0)
    scores = scores + pos_bias
    invalid = (dist_m < 0) | (idx[None, :] < doc_start[:, None])
    if is_sliding:
        invalid = invalid | (dist_m >= window)
    scores = scores.masked_fill(invalid.unsqueeze(0), float("-inf"))
    s_col = sinks.float().transpose(0, 1).unsqueeze(-1)
    probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
    return torch.einsum("hqk,khd->qhd", probs, vs).to(q.dtype)


# ---------------------------------------------------------------------------- Block AttnRes & Cross-Pass MessageGate
def _block_attn_res_impl(normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float):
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


def message_attn_res_all(prev_normed_blocks: list, prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float, out_dt=torch.bfloat16):
    p_norm = unweighted_rms_norm_f32(prev_hidden, eps)
    states = [*prev_normed_blocks, p_norm]
    D = p_norm.shape[-1]
    L_loop, Q_num, _ = queries.shape
    qf = queries.float().reshape(L_loop * Q_num, D) * (D ** -0.5)
    scores = torch.stack([F.linear(s.float(), qf) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out.add_(probs[:, :, k:k + 1] * states[k].float().unsqueeze(1))
    return out.to(out_dt).permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


def _msg_gate_fn(h: torch.Tensor, m: torch.Tensor, w_down: torch.Tensor, w_forget: torch.Tensor, w_msg: torch.Tensor, eps: float) -> torch.Tensor:
    dt = m.dtype if not h.is_cuda else torch.bfloat16
    hf, mf = h.float(), m.float()
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(dt)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(dt)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(dt)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


_BLOCK_AR = _triton_block_attn_res if _triton_block_attn_res is not None else _block_attn_res_impl
_MSG_GATE = _msg_gate_fn


class MessageGate(nn.Module):
    def __init__(self, hidden: int, gate_rank: int, eps: float):
        super().__init__()
        self.eps = eps
        self.down_proj = nn.Linear(2 * hidden, gate_rank, bias=False)
        self.forget_gate_proj = nn.Linear(gate_rank, hidden, bias=False)
        self.message_gate_proj = nn.Linear(gate_rank, hidden, bias=False)

    def forward(self, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return _MSG_GATE(h, m, self.down_proj.weight, self.forget_gate_proj.weight, self.message_gate_proj.weight, self.eps)


# ------------------------------------------------------------------ Shared + Top-2 of E=8 Coarse Routed `InklingLoopMoE`
class _ContiguousGrad(torch.autograd.Function):
    """Ensures `grad_output` entering PyTorch 2.10 C++ `GroupedMmBackward0` is contiguous (`sr-66`)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        return grad_out.contiguous()


def _grouped_mm_cpu_emu(x_pad: torch.Tensor, w_col: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """CPU reference for `F.grouped_mm(x_pad, w.transpose(-1, -2), offs=offs)` (used in parity tests)."""
    assert x_pad.ndim == 2 and w_col.ndim == 3 and w_col.stride(-2) == 1
    out = x_pad.new_empty((x_pad.shape[0], w_col.shape[2]))
    # Simulate uninitialized tail rows >= offs[-1] with NaN so parity tests prove tail-mask safety!
    end_last = int(offs[-1].item())
    if end_last < out.shape[0]:
        out[end_last:].fill_(float("nan"))
    prev = 0
    for e in range(w_col.shape[0]):
        cur = int(offs[e].item())
        if cur > prev:
            out[prev:cur] = x_pad[prev:cur].float().matmul(w_col[e].float()).to(x_pad.dtype)
        prev = cur
    return out


def _softcapped_swiglu_act(gate_f32: torch.Tensor, up_f32: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    return softcap(gate_f32, gate_cap) * torch.sigmoid(gate_f32) * softcap(up_f32, up_cap)


def _moe_shared_and_route(
    h: torch.Tensor,
    ws_g: torch.Tensor,
    ws_u: torch.Tensor,
    ws_d: torch.Tensor,
    rw_p: torch.Tensor,
    rb_p: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    sqrt_k: float,
    K: int,
):
    dt = h.dtype
    sg = F.linear(h, ws_g.to(dt)).float()
    su = F.linear(h, ws_u.to(dt)).float()
    s_act = _softcapped_swiglu_act(sg, su, gate_cap, up_cap).to(dt)
    y_shared = F.linear(s_act, ws_d.to(dt))

    raw_logits = F.linear(h.float(), rw_p.float())
    logits_r = raw_logits - raw_logits.mean(dim=-1, keepdim=True)
    scores = torch.sigmoid(logits_r)
    sel_scores = scores + rb_p.unsqueeze(0)
    _, topk_idx = torch.topk(sel_scores, k=K, dim=-1, sorted=True)
    topk_s = scores.gather(1, topk_idx)
    topk_w = sqrt_k * topk_s * torch.rsqrt(topk_s.square().sum(dim=-1, keepdim=True) + 1e-8)
    return y_shared, topk_idx, topk_w


def _moe_pre_shared_and_route(
    m_in_f32: torch.Tensor,
    ln_w: torch.Tensor,
    ws_g: torch.Tensor,
    ws_u: torch.Tensor,
    ws_d: torch.Tensor,
    rw_p: torch.Tensor,
    rb_p: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    sqrt_k: float,
    K: int,
    eps: float,
    dt: torch.dtype,
):
    h = rms_norm_f32(m_in_f32, ln_w, eps).to(dt)
    y_shared, topk_idx, topk_w = _moe_shared_and_route(h, ws_g, ws_u, ws_d, rw_p, rb_p, gate_cap, up_cap, sqrt_k, K)
    return h, y_shared, topk_idx, topk_w


def _moe_routed_act(gu_buf: torch.Tensor, offs_end: torch.Tensor, I_e: int, gate_cap: float, up_cap: float) -> torch.Tensor:
    valid = (torch.arange(gu_buf.shape[0], device=gu_buf.device, dtype=torch.int32) < offs_end).unsqueeze(1)
    g_f = torch.where(valid, gu_buf[:, :I_e].float(), 0.0)
    u_f = torch.where(valid, gu_buf[:, I_e:].float(), 0.0)
    return _softcapped_swiglu_act(g_f, u_f, gate_cap, up_cap).to(torch.bfloat16)


def _moe_combine_and_sconv(
    y_shared: torch.Tensor,
    y_routed: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    return static_sconv(y_shared + y_routed, pm_sconv_w, same1, same2, same3).float()


_MOE_PRE_SHARED_ROUTE = _moe_pre_shared_and_route
_MOE_ROUTED_ACT = _moe_routed_act
_MOE_COMBINE_POST = _moe_combine_and_sconv


class InklingLoopMoE(nn.Module):
    """Shared `SoftcappedSwiGLU(D, I_s)` + `Top-2` of `E=8` Routed `SoftcappedSwiGLU(D, I_e)` with Per-Pass Sigmoid-`SqrtGate`."""

    def __init__(
        self,
        hidden: int,
        shared_inter: int,
        routed_inter: int,
        num_experts: int,
        top_k: int,
        n_router_passes: int,
        gate_cap: float,
        up_cap: float,
    ):
        super().__init__()
        self.D = int(hidden)
        self.I_s = int(shared_inter)
        self.I_e = int(routed_inter)
        self.E = int(num_experts)
        self.K = int(top_k)
        self.n_router_passes = int(n_router_passes)
        self.gate_cap = float(gate_cap)
        self.up_cap = float(up_cap)
        self.sqrt_k = math.sqrt(float(self.K))

        # Shared expert (`1536`)
        self.shared_gate_proj = nn.Linear(self.D, self.I_s, bias=False)
        self.shared_up_proj = nn.Linear(self.D, self.I_s, bias=False)
        self.shared_down_proj = nn.Linear(self.I_s, self.D, bias=False)

        # Coarse routed experts (`8 x [768, 1024]` / `[1024, 768]` -> 24 canonical `(768, 1024)` slices per layer!)
        self.w_gate_exp = nn.Parameter(torch.empty(self.E, self.I_e, self.D))
        self.w_up_exp = nn.Parameter(torch.empty(self.E, self.I_e, self.D))
        self.w_down_exp = nn.Parameter(torch.empty(self.E, self.D, self.I_e))

        # Per-pass Sigmoid router + persistent loss-free load-balancing bias
        self.router_weight = nn.Parameter(torch.empty(self.n_router_passes, self.E, self.D))
        self.register_buffer("router_bias", torch.zeros(self.n_router_passes, self.E, dtype=torch.float32))
        self.register_buffer("_last_counts", torch.zeros(self.n_router_passes, self.E, dtype=torch.float32), persistent=False)
        self.register_buffer("_accum_counts", torch.zeros(self.n_router_passes, self.E, dtype=torch.float32), persistent=False)
        self._accum_n = 0
        self._eval_cache = None

    def clear_eval_cache(self):
        self._eval_cache = None

    def train(self, mode: bool = True):
        if mode:
            self._eval_cache = None
        return super().train(mode)

    def _get_eval_cache(self, dt: torch.dtype, device: torch.device):
        key = (dt, device)
        if self._eval_cache is None or self._eval_cache[0] != key:
            ws_gu = torch.cat([self.shared_gate_proj.weight.to(dt), self.shared_up_proj.weight.to(dt)], dim=0).contiguous()
            ws_dn = self.shared_down_proj.weight.to(dt).contiguous()
            w_gu_bmm = torch.cat([self.w_gate_exp.to(dt), self.w_up_exp.to(dt)], dim=1).transpose(1, 2).contiguous()
            w_dn_bmm = self.w_down_exp.to(dt).transpose(1, 2).contiguous()
            r_w_f = self.router_weight.float().contiguous()
            self._eval_cache = (key, (ws_gu, ws_dn, w_gu_bmm, w_dn_bmm, r_w_f))
        return self._eval_cache[1]

    def forward_routed_train(self, h: torch.Tensor, topk_idx: torch.Tensor, topk_w: torch.Tensor, p_idx: int) -> torch.Tensor:
        N, D = h.shape
        dt = h.dtype
        use_gmm_cuda = h.is_cuda and hasattr(F, "grouped_mm")
        use_gmm_emu = (not h.is_cuda) and (os.environ.get("NANOTB_TEST_GROUPED_MM_CPU") == "1")
        # 3a) CUDA Training: Zero-sync 16-row-aligned 2-GEMM `F.grouped_mm` + `_ContiguousGrad` (`0` drops, `2` GEMMs/visit)
        if use_gmm_cuda or use_gmm_emu:
            M_tok = N * self.K
            flat_e = topk_idx.reshape(-1)
            flat_w = topk_w.reshape(-1)
            perm = torch.argsort(flat_e, stable=False)
            sorted_e = flat_e.index_select(0, perm)
            counts = torch.bincount(sorted_e, minlength=self.E).to(torch.int32)
            with torch.no_grad():
                self._last_counts[p_idx].copy_(counts.float())
            counts_pad = ((counts + 15) // 16) * 16
            offs = torch.cumsum(counts_pad, dim=0, dtype=torch.int32)
            raw_offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
            pad_shift = (offs - counts_pad) - (raw_offs - counts)
            # Worst-case `offs[-1] <= M_tok + 15 * E < M_tok + 16 * E <= M_buf`, satisfying `offs[-1] < M_buf` strictly
            M_buf = ((M_tok + 16 * self.E + 15) // 16) * 16
            r_idx = torch.arange(M_tok, device=h.device, dtype=torch.int64)
            dst_rows = r_idx + pad_shift.index_select(0, sorted_e).to(torch.int64)
            tok_ids = torch.div(perm, self.K, rounding_mode="floor")

            h_bf16 = h.to(torch.bfloat16)
            x_buf = h_bf16.new_zeros((M_buf, D))
            x_buf.index_copy_(0, dst_rows, h_bf16.index_select(0, tok_ids))

            # Keep `[E, out, in]` contiguous so `.transpose(-1, -2)` is `[E, in, out]` column-major (`stride(-2) == 1`)!
            w_gu_bf16 = torch.cat([self.w_gate_exp, self.w_up_exp], dim=1).to(torch.bfloat16).contiguous()
            w_dn_bf16 = self.w_down_exp.to(torch.bfloat16).contiguous()

            gmm_fn = F.grouped_mm if use_gmm_cuda else _grouped_mm_cpu_emu
            gu_buf = _ContiguousGrad.apply(gmm_fn(x_buf, w_gu_bf16.transpose(-1, -2), offs=offs))
            act_buf = _MOE_ROUTED_ACT(gu_buf, offs[-1], self.I_e, self.gate_cap, self.up_cap).contiguous()
            y_buf = _ContiguousGrad.apply(gmm_fn(act_buf, w_dn_bf16.transpose(-1, -2), offs=offs))

            y_sorted = y_buf.index_select(0, dst_rows).float() * flat_w.index_select(0, perm).unsqueeze(-1)
            y_routed = torch.zeros((N, D), dtype=torch.float32, device=h.device)
            y_routed.index_add_(0, tok_ids, y_sorted)
            return y_routed.to(dt)

        # 3b) CPU Training (smoke tests): active-row per-expert loop (`2` active experts/token)
        with torch.no_grad():
            self._last_counts[p_idx].copy_(
                torch.bincount(topk_idx.reshape(-1), minlength=self.E).float()
            )
        y_routed_f = torch.zeros((N, D), dtype=torch.float32, device=h.device)
        for e in range(self.E):
            m_e = topk_idx == e
            if not bool(m_e.any()):
                continue
            w_tok = (topk_w * m_e.float()).sum(dim=-1)
            idx_e = torch.nonzero(m_e.any(dim=-1), as_tuple=False).squeeze(-1)
            he = h.index_select(0, idx_e)
            ge = F.linear(he, self.w_gate_exp[e].to(dt)).float()
            ue = F.linear(he, self.w_up_exp[e].to(dt)).float()
            ae = _softcapped_swiglu_act(ge, ue, self.gate_cap, self.up_cap).to(dt)
            ye = F.linear(ae, self.w_down_exp[e].to(dt)).float()
            y_routed_f.index_add_(0, idx_e, ye * w_tok.index_select(0, idx_e).unsqueeze(-1))
        return y_routed_f.to(dt)

    def forward_eval(self, h: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
        """Fixed `M=1024`-padded `2-linear + 2-bmm` MoE evaluation (`0.0` bitwise causal/stateless diff, `6.4x` fewer launches)."""
        N, D = h.shape
        dt = h.dtype
        if N == 0:
            return h.clone()
        ws_gu, ws_dn, w_gu_bmm, w_dn_bmm, r_w_f = self._get_eval_cache(dt, h.device)
        p_idx = min(max(0, int(pass_idx)), self.n_router_passes - 1)
        rw_p = r_w_f[p_idx]
        rb_p = self.router_bias[p_idx].unsqueeze(0)

        chunk = 1024
        y_out = torch.empty((N, D), dtype=dt, device=h.device)
        hc_pad = torch.zeros((chunk, D), dtype=dt, device=h.device)
        gate_pad = torch.zeros((chunk, self.E), dtype=torch.float32, device=h.device)
        for a in range(0, N, chunk):
            b = min(a + chunk, N)
            m = b - a
            if m == chunk:
                hc = h[a:b]
            else:
                hc_pad[:m].copy_(h[a:b])
                hc_pad[m:].zero_()
                hc = hc_pad

            s_gu = F.linear(hc, ws_gu)
            sg, su = s_gu[:, :self.I_s].float(), s_gu[:, self.I_s:].float()
            s_act = _softcapped_swiglu_act(sg, su, self.gate_cap, self.up_cap).to(dt)
            y_sh = F.linear(s_act, ws_dn)

            raw_logits = F.linear(hc.float(), rw_p)
            logits_r = raw_logits[:m] - raw_logits[:m].mean(dim=-1, keepdim=True)
            scores = torch.sigmoid(logits_r)
            _, topk_idx = torch.topk(scores + rb_p, k=self.K, dim=-1, sorted=True)
            topk_s = scores.gather(1, topk_idx)
            topk_w = self.sqrt_k * topk_s * torch.rsqrt(topk_s.square().sum(dim=-1, keepdim=True) + 1e-8)
            gate_pad.zero_()
            gate_pad[:m].scatter_add_(1, topk_idx, topk_w)

            x_rep = hc.unsqueeze(0).expand(self.E, chunk, D)
            gu_all = torch.bmm(x_rep, w_gu_bmm)
            ge, ue = gu_all[:, :, :self.I_e].float(), gu_all[:, :, self.I_e:].float()
            ae = _softcapped_swiglu_act(ge, ue, self.gate_cap, self.up_cap).to(dt)
            ye = torch.bmm(ae, w_dn_bmm).float()
            acc_r = (ye * gate_pad.transpose(0, 1).unsqueeze(-1)).sum(dim=0)
            y_out[a:b] = (y_sh[:m].float() + acc_r[:m]).to(dt)
        return y_out

    def forward(self, h: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
        N = h.shape[0]
        if N == 0:
            return h.clone()
        if not self.training:
            return self.forward_eval(h, pass_idx=pass_idx)
        p_idx = min(max(0, int(pass_idx)), self.n_router_passes - 1)
        y_shared, topk_idx, topk_w = _moe_shared_and_route(
            h, self.shared_gate_proj.weight, self.shared_up_proj.weight, self.shared_down_proj.weight,
            self.router_weight[p_idx], self.router_bias[p_idx], self.gate_cap, self.up_cap, self.sqrt_k, self.K,
        )
        y_routed = self.forward_routed_train(h, topk_idx, topk_w, p_idx)
        return y_shared + y_routed


# -------------------------------------------------------------------------------------- Block Pre/Post & Looped Trunk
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
    dt = q_in.dtype
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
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
    eps: float,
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
):
    N = q_in.shape[0]
    dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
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
    dt: torch.dtype,
):
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(dt)
    gate = F.linear(h, wg.to(dt)).float()
    up = F.linear(h, wu.to(dt)).float()
    act = _softcapped_swiglu_act(gate, up, gate_cap, up_cap).to(dt)
    out = F.linear(act, wd.to(dt))
    return static_sconv(out, pm_sconv_w, same1, same2, same3).float()


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_BLOCKS_COMPILED = False


def compile_blocks(**kw):
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
    global _MOE_PRE_SHARED_ROUTE, _MOE_ROUTED_ACT, _MOE_COMBINE_POST, _BLOCKS_COMPILED
    if _BLOCKS_COMPILED:
        return
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)
    _MOE_PRE_SHARED_ROUTE = torch.compile(_moe_pre_shared_and_route, **kw)
    _MOE_ROUTED_ACT = torch.compile(_moe_routed_act, **kw)
    _MOE_COMBINE_POST = torch.compile(_moe_combine_and_sconv, **kw)
    _BLOCKS_COMPILED = True


@contextlib.contextmanager
def uncompiled_blocks():
    """Temporarily run eager block helpers during variable-length in-run evaluation (`0` Inductor recompilations)."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
    global _MOE_PRE_SHARED_ROUTE, _MOE_ROUTED_ACT, _MOE_COMBINE_POST
    saved = (
        _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE,
        _MOE_PRE_SHARED_ROUTE, _MOE_ROUTED_ACT, _MOE_COMBINE_POST,
    )
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MSG_GATE = _msg_gate_fn
    _MOE_PRE_SHARED_ROUTE = _moe_pre_shared_and_route
    _MOE_ROUTED_ACT = _moe_routed_act
    _MOE_COMBINE_POST = _moe_combine_and_sconv
    try:
        yield
    finally:
        (
            _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE,
            _MOE_PRE_SHARED_ROUTE, _MOE_ROUTED_ACT, _MOE_COMBINE_POST,
        ) = saved


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = int(layer_idx)
        has_loop = (int(c["loop_num_passes"]) > 1) and (int(c["loop_end"]) > int(c["loop_start"]))
        full_prelude_exit = has_loop and bool(c.get("prelude_exit_full_attn", True)) and (layer_idx == int(c["loop_start"]) - 1)
        self.is_sliding = ((layer_idx + 1) % 6 != 0) and (not full_prelude_exit)
        self.use_split_band = (not self.is_sliding) and bool(c.get("use_split_band_attn", True))
        self.is_loop_layer = has_loop and (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.use_moe = bool(c.get("moe_enable", True)) and (layer_idx >= int(c.get("first_k_dense", 3)))

        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]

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

        if self.use_moe:
            n_r_passes = int(c["loop_num_passes"]) if self.is_loop_layer else 1
            self.moe = InklingLoopMoE(
                hidden=D,
                shared_inter=int(c.get("moe_shared_inter", 1536)),
                routed_inter=int(c.get("moe_routed_inter", 768)),
                num_experts=int(c.get("moe_num_experts", 8)),
                top_k=int(c.get("moe_top_k", 2)),
                n_router_passes=n_r_passes,
                gate_cap=self.gate_cap,
                up_cap=self.up_cap,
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

    def _pre_attn(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, kv_lo_s, q_hi_s, kv_lo_f, q_hi_f = meta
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
                qm, km, vm, _ = messages
                qh = self.q_msg_gate(qh, qm)
                kh = self.k_msg_gate(kh, km)
                vh = self.v_msg_gate(vh, vm)
            q_in = rms_norm_f32(qh, self.q_input_layernorm, self.eps).to(dtype)
            k_in = rms_norm_f32(kh, self.k_input_layernorm, self.eps).to(dtype)
            v_in = rms_norm_f32(vh, self.v_input_layernorm, self.eps).to(dtype)
            q, k, v, rel_states, sinks = _FULL_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                log_scale, same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
            )
        return q, k, v, rel_states, sinks, q_in

    def _attn_only(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, rel_states: torch.Tensor, sinks: torch.Tensor, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, kv_lo_s, q_hi_s, kv_lo_f, q_hi_f = meta
        if self.use_split_band and _HAS_SPLIT_BAND_ATTN and q.is_cuda and q.dtype == torch.bfloat16:
            return SplitBandInklingAttn.apply(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, cu_seqlens, self.rel_ext, kv_lo_s, q_hi_s,
            )
        if _HAS_FUSED_ATTN and q.is_cuda and q.dtype == torch.bfloat16:
            kv_lo = kv_lo_s if self.is_sliding else kv_lo_f
            q_hi = q_hi_s if self.is_sliding else q_hi_f
            return inkling_attn_fused(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                kv_lo, q_hi,
            )
        return inkling_attn_ref(
            q, k, v, rel_states, self.rel_proj.weight, sinks,
            cu_seqlens, self.is_sliding, self.window, self.rel_ext,
        )

    def _post_attn_mlp(
        self, attn_out: torch.Tensor, q_in: torch.Tensor, hidden_states: torch.Tensor,
        normed_blocks: list, messages, meta, pass_idx: int = 0,
    ):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, kv_lo_s, q_hi_s, kv_lo_f, q_hi_f = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states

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
            if self.training and m_in.shape[0] > 0:
                moe = self.moe
                p_idx = min(max(0, int(pass_idx)), moe.n_router_passes - 1)
                h_mlp, y_shared, topk_idx, topk_w = _MOE_PRE_SHARED_ROUTE(
                    m_in, self.post_attention_layernorm,
                    moe.shared_gate_proj.weight, moe.shared_up_proj.weight, moe.shared_down_proj.weight,
                    moe.router_weight[p_idx], moe.router_bias[p_idx],
                    moe.gate_cap, moe.up_cap, moe.sqrt_k, moe.K, self.eps, dtype,
                )
                y_routed = moe.forward_routed_train(h_mlp, topk_idx, topk_w, p_idx)
                m_f32 = _MOE_COMBINE_POST(y_shared, y_routed, self.post_mlp_sconv, same1, same2, same3)
            else:
                h_mlp = rms_norm_f32(m_in, self.post_attention_layernorm, self.eps).to(dtype)
                moe_out = self.moe.forward_eval(h_mlp, pass_idx=pass_idx)
                m_f32 = static_sconv(moe_out, self.post_mlp_sconv, same1, same2, same3).float()
        else:
            m_f32 = _MLP_POST(
                m_in, self.post_attention_layernorm,
                self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps, dtype,
            )
        return (residual + m_f32).to(dtype), normed_br

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, pass_idx: int = 0):
        q, k, v, rel_states, sinks, q_in = self._pre_attn(hidden_states, normed_blocks, messages, meta)
        attn_out = self._attn_only(q, k, v, rel_states, sinks, meta)
        return self._post_attn_mlp(attn_out, q_in, hidden_states, normed_blocks, messages, meta, pass_idx)

    def forward_split_ckpt(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta, pass_idx: int = 0):
        """Split-attention loop checkpointing (`sr-71/d-inkling-ckpt@73b740c7`): keeps attention saved tensors so backward never replays attention (42 -> 24 fwd calls/step, bitwise-equal losses & grads)."""
        q, k, v, rel_states, sinks, q_in = grad_ckpt(
            self._pre_attn, hidden_states, normed_blocks, messages, meta, use_reentrant=False
        )
        attn_out = self._attn_only(q, k, v, rel_states, sinks, meta)
        return grad_ckpt(
            self._post_attn_mlp, attn_out, q_in, hidden_states, normed_blocks, messages, meta, pass_idx, use_reentrant=False
        )


class Inkling2MoE(nn.Module):
    def __init__(self, c=DEFAULT_CFG):
        super().__init__()
        self.c = dict(DEFAULT_CFG)
        self.c.update(c)
        assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_num_passes"] >= 1

        D = self.c["hidden"]
        num_loop = self.c["loop_end"] - self.c["loop_start"]
        has_loop = (int(self.c["loop_num_passes"]) > 1) and (num_loop > 0)
        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.use_smear = bool(self.c.get("use_smear", True))
        if self.use_smear:
            self.smear_proj = nn.Parameter(torch.zeros(D))
            self.smear_bias = nn.Parameter(torch.full((1,), -2.0))
        else:
            self.register_parameter("smear_proj", None)
            self.register_parameter("smear_bias", None)
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        if has_loop:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)
        self.register_buffer("head_bias", torch.zeros(self.c["vocab"], dtype=torch.float32))
        self.surface_rows = None
        self.head_surface_rows = None
        self.drop_p = 0.0

    def set_surface_rows(self, rows, dual_head: bool = False):
        if rows is None:
            self.surface_rows = None
            self.head_surface_rows = None
        else:
            r_dev = rows.to(device=self.embed.weight.device, dtype=torch.long)
            self.surface_rows = r_dev
            if dual_head:
                import lexical as LEX
                self.head_surface_rows = r_dev
                LEX.zero_non_owner_(self.lm_head.weight, r_dev)
            else:
                self.head_surface_rows = None

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        if self.surface_rows is not None:
            from lexical import surface_embed
            return surface_embed(ids, self.embed.weight, self.surface_rows)
        return self.embed(ids)

    @torch.no_grad()
    def fold_surface_rows(self) -> bool:
        folded_any = False
        if self.surface_rows is not None:
            V = self.embed.weight.shape[0]
            idx = torch.arange(V, device=self.embed.weight.device, dtype=torch.long)
            folded = self.embed_tokens(idx).clone()
            self.embed.weight.copy_(folded)
            self.surface_rows = None
            folded_any = True
        if self.head_surface_rows is not None:
            import lexical as LEX
            LEX.fold_surface_rows_(self.lm_head.weight, self.head_surface_rows)
            self.head_surface_rows = None
            folded_any = True
        return folded_any

    def mark_weights_dirty(self):
        for blk in self.layers:
            if blk.use_moe and blk.moe is not None:
                blk.moe.clear_eval_cache()

    @torch.no_grad()
    def prepare_bf16_eval(self):
        """Pre-cast pure-BF16-GEMM weights & warm MoE `bmm` eval cache once at `load()` (`0.0` bitwise diff vs FP32 weights)."""
        dev = self.embed.weight.device
        for blk in self.layers:
            for lin in (blk.q_proj, blk.k_proj, blk.v_proj, blk.o_gate_proj, blk.o_proj, blk.sink_proj, blk.rel_linear):
                lin.weight.data = lin.weight.data.to(torch.bfloat16)
            if not blk.is_sliding:
                blk.k_sconv_proj.weight.data = blk.k_sconv_proj.weight.data.to(torch.bfloat16)
                blk.v_sconv_proj.weight.data = blk.v_sconv_proj.weight.data.to(torch.bfloat16)
            if blk.is_loop_layer:
                for mg in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate):
                    mg.down_proj.weight.data = mg.down_proj.weight.data.to(torch.bfloat16)
            if blk.use_moe and blk.moe is not None:
                blk.moe.clear_eval_cache()
                blk.moe._get_eval_cache(torch.bfloat16, dev)
            else:
                for lin in (blk.gate_proj, blk.up_proj, blk.down_proj):
                    lin.weight.data = lin.weight.data.to(torch.bfloat16)

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(int(seed))

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device, dtype=torch.float32)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
        sconv_std = float(self.c.get("sconv_init_std", 0.02))
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / float(D))
        z_head = tn(self.lm_head.weight.shape) if bool(self.c.get("indep_head", True)) else z
        self.lm_head.weight.copy_(z_head / math.sqrt(float(D)))

        self.embed_norm.fill_(1.0)
        if self.use_smear and self.smear_proj is not None:
            self.smear_proj.zero_()
            self.smear_bias.fill_(-2.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()
        self.head_bias.zero_()

        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(float(m.weight.shape[1])))
            if blk.use_moe and blk.moe is not None:
                moe = blk.moe
                # Exact 1.000x dense Frobenius-norm / output-variance lock under Hyperball MuonH:
                # I_tot = I_s + K * I_e (e.g. 1536 + 2*768 = 3072) -> 50% shared + 50% routed variance == 1.0x dense!
                i_tot = float(moe.I_s + moe.K * moe.I_e)
                moe.shared_down_proj.weight.copy_(tn(moe.shared_down_proj.weight.shape) / math.sqrt(i_tot))
                for e in range(moe.E):
                    moe.w_gate_exp[e].copy_(tn((moe.I_e, moe.D)) / math.sqrt(float(moe.D)))
                    moe.w_up_exp[e].copy_(tn((moe.I_e, moe.D)) / math.sqrt(float(moe.D)))
                    moe.w_down_exp[e].copy_(tn((moe.D, moe.I_e)) / math.sqrt(i_tot))
                moe.router_weight.copy_(tn(moe.router_weight.shape) * (0.01 / math.sqrt(float(moe.D))))
                moe.router_bias.zero_()
                moe._last_counts.zero_()
                moe._accum_counts.zero_()
                moe._accum_n = 0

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

    @torch.no_grad()
    def reset_router_counts(self):
        for blk in self.layers:
            if blk.use_moe and blk.moe is not None:
                blk.moe._accum_counts.zero_()
                blk.moe._accum_n = 0

    @torch.no_grad()
    def accum_router_counts(self):
        for blk in self.layers:
            if blk.use_moe and blk.moe is not None:
                blk.moe._accum_counts.add_(blk.moe._last_counts)
                blk.moe._accum_n += 1

    @torch.no_grad()
    def update_router_biases(self, bias_lr: float, use_ddp: bool = False):
        """Loss-free DeepSeek-V3 per-pass load-balancing update (`1` fused all-reduce across all MoE layers & passes)."""
        moe_mods = [blk.moe for blk in self.layers if blk.use_moe and blk.moe is not None]
        if not moe_mods:
            return 1.0, 0.0
        stacked = torch.cat(
            [(m._accum_counts if m._accum_n > 0 else m._last_counts) for m in moe_mods], dim=0
        ).clone()   # [sum_P, E]
        for m in moe_mods:
            m._accum_counts.zero_()
            m._accum_n = 0
        if use_ddp and dist.is_initialized():
            dist.all_reduce(stacked, op=dist.ReduceOp.SUM)
        row_tot = stacked.sum(dim=-1, keepdim=True).clamp(min=1.0)
        E = stacked.shape[-1]
        mean_load = row_tot / float(E)
        max_imbal = float((stacked.max(dim=-1, keepdim=True).values / mean_load).max().item())
        probs = (stacked / row_tot).clamp(min=1e-8)
        ent = float((-(probs * probs.log()).sum(dim=-1).mean() / math.log(float(E))).item())

        if bias_lr > 0.0:
            rel_err = (mean_load - stacked) / mean_load.clamp(min=1.0)
            ctrl = (torch.tanh(4.0 * rel_err) + 0.5 * rel_err).clamp(-2.0, 2.0)
            delta = float(bias_lr) * ctrl
            off = 0
            for m in moe_mods:
                p_cnt = m.n_router_passes
                nb = m.router_bias + delta[off:off + p_cnt]
                nb = nb - nb.mean(dim=-1, keepdim=True)
                m.router_bias.copy_(nb.clamp(-2.0, 2.0))
                off += p_cnt
        return max_imbal, ent

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        non_emb = total - emb - head
        inactive_moe = 0
        loop_inactive_moe = 0
        for blk in self.layers:
            if blk.use_moe and blk.moe is not None:
                moe = blk.moe
                inact = (moe.E - moe.K) * (3 * moe.I_e * moe.D) + max(0, moe.n_router_passes - 1) * moe.E * moe.D
                inactive_moe += inact
                if blk.is_loop_layer:
                    loop_inactive_moe += (moe.E - moe.K) * (3 * moe.I_e * moe.D)
        active_total = total - inactive_moe
        loop_s, loop_e, n_passes = self.c["loop_start"], self.c["loop_end"], self.c["loop_num_passes"]
        loop_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
        logical_total = total + max(0, n_passes - 1) * loop_params
        return dict(
            total_params=total,
            active_params=active_total,
            logical_params=logical_total,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb - inactive_moe,
        )

    def get_visit_windows(self) -> list:
        """Attention window schedule across all 24 logical visits (for `StageLoader` exact attention-area cost)."""
        loop_s, loop_e, n_passes = self.c["loop_start"], self.c["loop_end"], self.c["loop_num_passes"]
        wins = []
        for blk in self.layers[:loop_s]:
            wins.append(blk.window if blk.is_sliding else -1)
        for _ in range(n_passes):
            for blk in self.layers[loop_s:loop_e]:
                wins.append(blk.window if blk.is_sliding else -1)
        for blk in self.layers[loop_e:]:
            wins.append(blk.window if blk.is_sliding else -1)
        return wins

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes: int = None):
        """ids [N] -> final-normed hidden states [N, D] in bf16 (CUDA / CPU BF16 test) or fp32 (CPU default)."""
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        use_bf16 = ids.is_cuda or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
        dt = torch.bfloat16 if use_bf16 else torch.float32

        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, ids.numel(), self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        if _HAS_SPLIT_BAND_ATTN and ids.is_cuda and dt == torch.bfloat16 and bool(self.c.get("use_split_band_attn", True)):
            doc_start._sr48_pack = {}
        if _HAS_FUSED_ATTN and ids.is_cuda and dt == torch.bfloat16:
            kv_lo_s, q_hi_s, kv_lo_f, q_hi_f = precompute_block_bounds(
                doc_start, doc_end, ids.numel(), self.c["sliding_window_size"]
            )
        else:
            kv_lo_s = q_hi_s = kv_lo_f = q_hi_f = None
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, kv_lo_s, q_hi_s, kv_lo_f, q_hi_f)

        raw = self.embed_tokens(ids)
        if self.training and self.drop_p > 0.0:
            raw = F.dropout(raw, p=self.drop_p, training=True)
        hidden_states = rms_norm(raw, self.embed_norm, eps).to(dt)
        if self.use_smear and self.smear_proj is not None and ids.numel() > 1:
            g_sm = 0.20 * torch.sigmoid(
                (hidden_states.float() @ self.smear_proj.float()).unsqueeze(-1) + self.smear_bias.float()
            )
            prev_h = F.pad(hidden_states[:-1].float() * same1, (0, 0, 1, 0))
            hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(dt)
        normed_blocks = []

        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]

        # Prelude layers (executed once)
        for blk in self.layers[:loop_start]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)
        use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_loop", True))
        use_split_ckpt = use_ckpt and bool(self.c.get("split_ckpt_loop", True))

        # Pass 0 over looped core layers
        for blk in self.layers[loop_start:loop_end]:
            if use_split_ckpt:
                new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, None, meta, 0)
            elif use_ckpt:
                new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, 0, use_reentrant=False)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        # Passes 1 .. n_passes - 1 restart from prelude output + receive cross-pass messages from previous pass
        for p_idx in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps, out_dt=dt)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs_i = all_msgs[li].unbind(0)
                if use_split_ckpt:
                    new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, msgs_i, meta, p_idx)
                elif use_ckpt:
                    new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, msgs_i, meta, p_idx, use_reentrant=False)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, p_idx)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        # Post-loop coda layers (executed once)
        for blk in self.layers[loop_end:]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return rms_norm_f32(final_h, self.norm, eps).to(dt)


# --------------------------------------------------------------------------------------------- Spec 8.2 Scoring Runner
class _strict_fp32_mm:
    """Disable TF32 during scoring FP32 GEMMs so prefix cuts never suffer tile-reduction drift."""

    def __enter__(self):
        self._prev = torch.backends.cuda.matmul.allow_tf32
        if self._prev:
            torch.backends.cuda.matmul.allow_tf32 = False
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._prev:
            torch.backends.cuda.matmul.allow_tf32 = True
        return False


class _M:
    """Stateless Spec 8.2 scoring runner (`bos_id = None`, `context = 32768`, `0.0` causal & stateless probe diff)."""

    def __init__(self, model: Inkling2MoE, tok, device, context: int = 32768, num_passes: int = None):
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
        return np.asarray(self.tok.encode(text, add_special_tokens=False).offsets, dtype=np.int64)

    @torch.no_grad()
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context, f"Input length {T} exceeds M.context={self.context}"
        N = B * T
        V = self.model.c["vocab"]
        if N == 0:
            return torch.empty((B, 0, V), dtype=torch.float32, device=self.device)
        with _strict_fp32_mm():
            cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
            h = self.model.hidden(ids.reshape(-1), cu, mx, num_passes=self.num_passes)
            wh = self.model.lm_head.weight.float()
            hb = self.model.head_bias.float()
            has_hb = bool((hb.abs().max() > 0).item())
            out = torch.empty((N, V), dtype=torch.float32, device=self.device)
            for a in range(0, N, 4096):
                b = min(a + 4096, N)
                if has_hb:
                    torch.addmm(hb, h[a:b].float(), wh.t(), out=out[a:b])
                else:
                    out[a:b] = torch.mm(h[a:b].float(), wh.t())
        return out.view(B, T, V)


def load(out_dir: str, device) -> _M:
    dev = torch.device(device)
    with open(os.path.join(out_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)

    ctok_path = os.path.join(out_dir, "custom_tokenizer.pkl")
    if os.path.isfile(ctok_path):
        tok = CopyTikTok.load_file(ctok_path)
    else:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(resolve_tokenizer_path(out_dir=out_dir))

    with torch.device("meta"):
        model = Inkling2MoE(cfg)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev, weights_only=True)
    model.load_state_dict(sd, strict=True, assign=True)
    for mod in model.modules():
        for b_name, buf in list(mod.named_buffers(recurse=False)):
            if buf is not None and buf.is_meta:
                mod._buffers[b_name] = torch.zeros(buf.shape, dtype=buf.dtype, device=dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if dev.type == "cuda":
        model.prepare_bf16_eval()
    return _M(model, tok, dev, context=max(32768, int(cfg.get("seq_len", 32768))))
