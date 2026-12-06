"""data_ref_v2: unlooped 12-layer Inkling 2 Mini (D=1024, loop_num_passes=1) with the nanotb/463 kernels.

Recipe, tokenizer, data and training are sr-16's data_ref v1 (`sr-16/exp08-a60m-inkling2-boundfull-unloop`, nanotb/381):
5:1 sliding/full with full attention at Block AttnRes boundaries (`full_attn_offset=3`: L3, L9), SublayerScale(2.0, 0.5),
`<eos>`-isolated SmearGate, SystemBodyMacro + IsoHomoCopyTikTok (V=32,768), compile-away DualSurface embeddings.
Changed from v1: 12 layers instead of 18, and the kernels of nanotb/463 (sr-30@3a44b744): `inkling_attn_fused` with
SPLIT_FAR (exact Triton relative-lag band + FA3 far field, "hyb" bias gradient) for every layer, and
`inkling_attnres_v2` (Block AttnRes fused with the following RMSNorm). Forward is safe under torch.inference_mode.

Spec 8.2 interface: load(out_dir, device) -> M with tokenize / detokenize / token_offsets / bos_id / context / logits.
"""
import base64
import json
import math
import os
import re
import sys

# Ensure `TMPDIR`/`TORCHINDUCTOR_CACHE_DIR`/`TORCH_EXTENSIONS_DIR`/`CUDA_CACHE_PATH` point to node-local
# executable `/tmp` or `/dev/shm` (`A11` `sr64_startup_compile`), while preserving `TRITON_CACHE_DIR`
# across `A12` (`publish_prewarm_triton_cache` `<sd>/tmp/triton`) and `A11` (`/dev/shm/.../triton`) whenever
# mounted on an executable (`ST_NOEXEC == 0`) filesystem, redirecting `noexec` GPFS/FUSE mounts to `/tmp`.
import atexit as _atexit
import shutil as _shutil
import tempfile as _tempfile

def _is_local_exec_dir(_p: str, _allow_any_exec: bool = False) -> bool:
    if not _p or "/.claude-code/" in _p:
        return False
    if _p.startswith(("/tmp/", "/dev/shm/")):
        return True
    if not _allow_any_exec:
        return False
    try:
        _pr = _p
        while _pr and not os.path.exists(_pr):
            _nx = os.path.dirname(_pr)
            if _nx == _pr:
                break
            _pr = _nx
        return bool(_pr) and (os.statvfs(_pr).f_flag & getattr(os, "ST_NOEXEC", 8)) == 0
    except OSError:
        return False

_m_jit_root = f"/tmp/nanotb_mjit_{os.getuid()}_p{os.getpid()}"
_m_created = False
if not _is_local_exec_dir(os.environ.get("TMPDIR") or ""):
    os.makedirs(f"{_m_jit_root}/tmp", mode=0o755, exist_ok=True)
    os.environ["TMPDIR"] = f"{_m_jit_root}/tmp"
    os.environ["TEMP"] = f"{_m_jit_root}/tmp"
    os.environ["TMP"] = f"{_m_jit_root}/tmp"
    _tempfile.tempdir = f"{_m_jit_root}/tmp"
    _m_created = True
if not _is_local_exec_dir(os.environ.get("TORCHINDUCTOR_CACHE_DIR") or ""):
    os.makedirs(f"{_m_jit_root}/inductor", mode=0o755, exist_ok=True)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_m_jit_root}/inductor"
    _m_created = True
if not _is_local_exec_dir(os.environ.get("TORCH_EXTENSIONS_DIR") or ""):
    os.makedirs(f"{_m_jit_root}/torch_ext", mode=0o755, exist_ok=True)
    os.environ["TORCH_EXTENSIONS_DIR"] = f"{_m_jit_root}/torch_ext"
    _m_created = True
if not _is_local_exec_dir(os.environ.get("CUDA_CACHE_PATH") or ""):
    os.makedirs(f"{_m_jit_root}/nvrtc", mode=0o755, exist_ok=True)
    os.environ["CUDA_CACHE_PATH"] = f"{_m_jit_root}/nvrtc"
    _m_created = True
_tc_cur = os.environ.get("TRITON_CACHE_DIR") or ""
if not _is_local_exec_dir(_tc_cur, _allow_any_exec=True):
    os.makedirs(f"{_m_jit_root}/triton", mode=0o755, exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = f"{_m_jit_root}/triton"
    _m_created = True
if _m_created:
    _atexit.register(_shutil.rmtree, _m_jit_root, True)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_ckpt
grad_ckpt = _torch_ckpt

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import lexical as LEX
import inkling_attn_fused

try:
    import triton  # noqa: F401
    import inkling_attnres_v2 as _IAR2
    _HAS_TRITON = True
except ImportError:
    _IAR2 = None
    _HAS_TRITON = False

# Kernel sets:
# - "gd_joint_opt" (default): sr-72 v3 register-tiled band bias (`BIAS_MODE="tile"`, `nanotb/566`) +
#   sr-71 2-pass Triton `static_sconv` backward (`select_bwd_impl`, `nanotb/518`) + sr-53 tail-only zero (`nanotb/560`).
# - "v2_base" (selectable fallback): `data_ref_v2` (`nanotb/463` `BIAS_MODE="hyb"` + `sr-54` 1-pass `static_sconv` bwd).
KERNEL_SETS = ("gd_a5", "gd_a4", "gd_a2", "gd_g1h128", "gd_g1", "gd_joint_opt", "v2_base")
DEFAULT_KERNEL_SET = "gd_joint_opt"
SIZE_KERNEL_SET = {
    "130m": "gd_joint_opt",
    "300m": "gd_joint_opt",
    "520m": "gd_joint_opt",
    "1_2b": "gd_joint_opt",
    "520m_res": "gd_joint_opt",
    "520m_mix": "gd_joint_opt",
}
ACTIVE_KERNEL_SET = DEFAULT_KERNEL_SET

try:
    import inkling_static_sconv
except ImportError:
    inkling_static_sconv = None

_INKLING_SB = None   # v1's separate split-band module is replaced by SPLIT_FAR inside inkling_attn_fused

BOS_ID, EOS_ID = 128000, 128001
SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"

try:
    import sr37_attnres_fwd_smear as _SR37
except ImportError:
    _SR37 = None

try:
    import sr38_qk_clip_norm
except ImportError:
    sr38_qk_clip_norm = None

try:
    import sr35_static_sconv_kv as _SR35_KV
except ImportError:
    _SR35_KV = None

try:
    import inkling_sconv
except ImportError:
    inkling_sconv = None

static_sconv_res = getattr(inkling_static_sconv, "static_sconv_res", None)
static_sconv_scale = getattr(inkling_static_sconv, "static_sconv_scale", None)
static_sconv_kv = getattr(_SR35_KV, "static_sconv_kv", None)
static_sconv_kv_proj = getattr(_SR35_KV, "static_sconv_kv_proj", None)
dynamic_sconv_kv = getattr(inkling_sconv, "dynamic_sconv_kv", None)
dynamic_sconv_kv_proj = getattr(inkling_sconv, "dynamic_sconv_kv_proj", None)
USE_KV_SCONV = False

try:
    import stock_inkling_attnres_v2 as _STOCK_IAR2
except ImportError:
    _STOCK_IAR2 = None

PRE_A4_KERNEL_SETS = ("v2_base", "gd_joint_opt", "gd_g1", "gd_g1h128", "gd_a2")
PRE_A5_KERNEL_SETS = ("v2_base", "gd_g1", "gd_g1h128", "gd_a2", "gd_a4")
_A5_IAR2_DEFAULT = _IAR2
A5_EAGER_RMS = True
G2_EPILOGUE = True
G2_KERNEL = False
G2_BWD2 = 3
G2_BOUNDARY = False
G8_ACCUM = True
_G8_LIVE = False

# IsoHomoCopyTikTok regex (`cat -n` gutter absorption + RFC-8259 JSON escape isolation)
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

CONFIG = dict(
    arch="inkling_2_mini",
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1024,
    inter=3072,
    layers=12,
    heads=16,
    kv_heads=4,
    head_dim=64,
    sliding_window_size=1024,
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
    loop_end=12,
    loop_num_passes=1,
    loop_gate_rank=32,
    eps=1e-6,
    seq_len=32768,
    checkpoint_loop=False,
    full_attn_every=6,
    full_attn_offset=3,
    use_split_band=True,
    use_smear=True,
    indep_head=True,
    sublayer_scale=True,
    attn_out_scale_init=2.0,
    mlp_out_scale_init=0.5,
    emb_drop=0.0,
)


# ==============================================================================
# Custom Lossless BPE Tokenizer (CopyTikTok + SystemBodyMacro) & Role Tables
# ==============================================================================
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
        ps = [None] * self.vocab_size
        char_len = [-1] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                s_piece = b.decode("utf-8")
                ps[idx] = s_piece
                char_len[idx] = len(s_piece)
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.ps = ps
        self.char_len = char_len
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int64)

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

    def encode_to_numpy(self, text: str) -> np.ndarray:
        prefix, rest = self._split_system(text)
        if hasattr(self._enc, "encode_to_numpy"):
            tail = self._enc.encode_to_numpy(rest, allowed_special="all")
        else:
            tail = np.asarray(self._enc.encode(rest, allowed_special="all"), dtype=np.uint32)
        if not prefix:
            return tail
        out = np.empty(len(prefix) + len(tail), dtype=tail.dtype)
        out[:len(prefix)] = prefix
        out[len(prefix):] = tail
        return out

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        if not texts:
            return []
        pref, rest = zip(*(self._split_system(text) for text in texts))
        tails = self._enc.encode_batch(list(rest), num_threads=max(1, int(num_threads)), allowed_special="all")
        return [p + t for p, t in zip(pref, tails)]

    def decode(self, ids) -> str:
        ps = self.ps
        try:
            return "".join(ps[int(i)] for i in ids)
        except TypeError:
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
    """Constructs escape-conjugate and canonical surface tables over `CopyTikTok`."""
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


def build_vocab_role_tables(tok, vocab_size: int, bos_id, eos_id: int):
    """Precomputes token-byte metadata for the strictly causal left-to-right prefix turn scanner."""
    is_ident = np.zeros(vocab_size, dtype=bool)
    has_lt_gt = np.zeros(vocab_size, dtype=bool)
    pb = [b""] * vocab_size
    specials_set = set()
    if isinstance(tok, CopyTikTok):
        pb = list(tok.pb[:vocab_size])
        specials_set = set(tok.special_tokens.values())
        eh_id = tok.token_to_id("<|end_header_id|>")
        eot_id = tok.token_to_id("<|eot_id|>")
    else:
        eh_id = tok.token_to_id("<|end_header_id|>")
        eot_id = tok.token_to_id("<|eot_id|>")
        for tid in range(vocab_size):
            s = tok.id_to_token(tid)
            if s is not None:
                pb[tid] = s.encode("utf-8", errors="ignore")
    if bos_id is not None and 0 <= int(bos_id) < vocab_size:
        specials_set.add(int(bos_id))
    if eos_id is not None and 0 <= int(eos_id) < vocab_size:
        specials_set.add(int(eos_id))
    if eh_id is not None:
        specials_set.add(int(eh_id))
    if eot_id is not None:
        specials_set.add(int(eot_id))

    for tid in range(vocab_size):
        if tid in specials_set:
            has_lt_gt[tid] = True
            continue
        b = pb[tid]
        if not b:
            continue
        if b"<" in b or b">" in b:
            has_lt_gt[tid] = True
        for ch in b:
            if (65 <= ch <= 90) or (97 <= ch <= 122) or ch == 95:
                is_ident[tid] = True
                break
    return {
        "pb": pb,
        "is_ident": is_ident,
        "has_lt_gt": has_lt_gt,
        "eh_id": -1 if eh_id is None else int(eh_id),
        "eot_id": -1 if eot_id is None else int(eot_id),
        "bos_id": -1 if bos_id is None else int(bos_id),
        "eos_id": int(eos_id),
    }


def resolve_tokenizer_path(*extra_candidates) -> str:
    candidates = list(extra_candidates)
    env_tok = os.environ.get("NANOTB_TOKENIZER")
    if env_tok:
        candidates.append(env_tok)
    candidates.extend(DEFAULT_TOKENIZER_PATHS)
    for p in candidates:
        if not p:
            continue
        if p.endswith(".json"):
            if os.path.isfile(p):
                return p
            continue
        for sub in (os.path.join(p, "tokenizer", "tokenizer.json"), os.path.join(p, "tokenizer.json")):
            if os.path.isfile(sub):
                return sub
    raise FileNotFoundError(f"Could not find tokenizer.json in candidates: {candidates}")


# ==============================================================================
# Norms, Activations & Document Indexing (Inkling 2 Mini)
# ==============================================================================
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    if A5_EAGER_RMS and _IAR2 is not None and x.ndim == 2 and not torch.compiler.is_compiling():
        return _IAR2.rms_norm_bf16(x, w, eps, x.dtype)
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps).to(x.dtype)


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    if A5_EAGER_RMS and _IAR2 is not None and x.ndim == 2 and not torch.compiler.is_compiling():
        return _IAR2.rms_norm_bf16(x, w, eps, torch.float32)
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps)


def unweighted_rms_norm_f32(x: torch.Tensor, eps: float) -> torch.Tensor:
    if A5_EAGER_RMS and _IAR2 is not None and x.ndim == 2 and not torch.compiler.is_compiling():
        return _IAR2.unweighted_rms_norm_bf16(x, eps, torch.float32)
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
    doc_start = cu_seqlens[seg]
    doc_end = cu_seqlens[seg + 1]
    doc_pos = idx - doc_start
    log_scale = 1.0 + alpha * torch.log(((doc_pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if n_tokens > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
    same2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if n_tokens > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
    same3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if n_tokens > 3 else idx.new_zeros((0, 1), dtype=torch.float32)
    return doc_start, doc_end, log_scale, same1, same2, same3


# ==============================================================================
# Causal Short Convolutions (k = 4, <eos>-isolated) & Attention Reference
# ==============================================================================
def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """4-tap causal depthwise conv + scaled residual `(conv(x) + x) / sqrt(5)`, isolated at document boundaries."""
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y1 = F.pad(xf[:-1] * same1, (0, 0, 1, 0))
        y = y + y1 * wf[1]
    if xf.shape[0] > 2:
        y2 = F.pad(xf[:-2] * same2, (0, 0, 2, 0))
        y = y + y2 * wf[2]
    if xf.shape[0] > 3:
        y3 = F.pad(xf[:-3] * same3, (0, 0, 3, 0))
        y = y + y3 * wf[3]
    return ((y + xf) * (1.0 / math.sqrt(5.0))).to(x.dtype)


_static_sconv_ref = static_sconv
if inkling_static_sconv is not None:
    static_sconv = inkling_static_sconv.static_sconv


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
    """4-tap dynamic causal short conv `(dyn_conv(x, dyn_in) + x) / sqrt(9)` for full-attention K/V, isolated per doc."""
    N, C = x.shape
    hd = C // num_heads
    xf = x.float()
    dt = torch.bfloat16 if dyn_in.is_cuda else dyn_in.dtype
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
    return ((y + xf) * (1.0 / 3.0)).to(x.dtype)


_dynamic_sconv_ref = dynamic_sconv
if inkling_sconv is not None and hasattr(inkling_sconv, "dynamic_sconv_kv") and hasattr(inkling_sconv, "dynamic_sconv"):
    dynamic_sconv = inkling_sconv.dynamic_sconv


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


_InklingTritonAttn = inkling_attn_fused.InklingAttnFused


def resolve_kernel_set(kernel_set: str = "auto", size: str | None = None) -> str:
    ks = (kernel_set or "auto").strip()
    if ks == "auto":
        env_ks = os.environ.get("OTINK_KERNEL_SET", "").strip()
        if env_ks and env_ks != "auto":
            ks = env_ks
        elif size and size in SIZE_KERNEL_SET:
            ks = SIZE_KERNEL_SET[size]
        else:
            ks = DEFAULT_KERNEL_SET
    if ks == "a2":
        ks = "gd_a2"
    if ks not in KERNEL_SETS:
        iaf_sets = getattr(inkling_attn_fused, "KERNEL_SETS", None)
        if iaf_sets is not None and ks in iaf_sets:
            return ks
        raise ValueError(f"Unknown kernel_set {ks!r}; expected 'auto' or one of {KERNEL_SETS}")
    return ks


def _a5_g8_ready(M_mod, blk, hidden_states: torch.Tensor, messages) -> bool:
    return bool(
        torch.is_grad_enabled()
        and messages is None
        and not getattr(blk, "is_loop_layer", False)
        and int(getattr(blk, "_a10_num_passes", getattr(blk, "num_passes", 1))) == 1
        and getattr(M_mod, "G8_ACCUM", False)
        and getattr(M_mod, "G2_EPILOGUE", False)
        and getattr(M_mod, "ACTIVE_KERNEL_SET", "") not in getattr(M_mod, "PRE_A5_KERNEL_SETS", ("v2_base",))
        and getattr(M_mod, "_IAR2", None) is not None
        and getattr(M_mod, "_IAR2", None) is not getattr(M_mod, "_STOCK_IAR2", None)
        and getattr(M_mod, "_SLIDE_PRE", None) is not getattr(M_mod, "_sliding_attn_pre", None)
        and M_mod._fused_ar(hidden_states)
    )


def _a5_sac_pre_g8(
    M_mod, blk, hidden_states: torch.Tensor, normed_blocks: list, meta, tap_h, tap_q, emit_nbr: bool = False
):
    _, _, log_scale, same1, same2, same3, _, _, _ = meta
    dtype = hidden_states.dtype
    IAR = M_mod._IAR2
    normed_br = None
    if blk.is_sliding:
        if emit_nbr:
            q_in, normed_br = IAR.block_attn_res_rms_norm(
                normed_blocks, hidden_states, blk.attn_res_query, blk.input_layernorm, blk.eps, dtype,
                dp_tap=tap_h, dy_tap=tap_q, emit_nbr=True,
            )
            k_in = v_in = q_in
        else:
            q_in = k_in = v_in = IAR.block_attn_res_rms_norm(
                normed_blocks, hidden_states, blk.attn_res_query, blk.input_layernorm, blk.eps, dtype,
                dp_tap=tap_h, dy_tap=tap_q,
            )
        q, k, v, rel_states, sinks = M_mod._SLIDE_PRE(
            q_in, k_in, v_in,
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv,
            blk.v_proj.weight, blk.v_sconv,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
            same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
        )
    else:
        if emit_nbr:
            q_in, k_in, v_in, normed_br = IAR.block_attn_res_rms_norm_3way(
                normed_blocks, hidden_states, blk.attn_res_query,
                blk.q_input_layernorm, blk.k_input_layernorm, blk.v_input_layernorm, blk.eps, dtype,
                dp_tap=tap_h, dy_tap=tap_q, emit_nbr=True,
            )
        else:
            q_in, k_in, v_in = IAR.block_attn_res_rms_norm_3way(
                normed_blocks, hidden_states, blk.attn_res_query,
                blk.q_input_layernorm, blk.k_input_layernorm, blk.v_input_layernorm, blk.eps, dtype,
                dp_tap=tap_h, dy_tap=tap_q,
            )
        q, k, v, rel_states, sinks = M_mod._FULL_PRE(
            q_in, k_in, v_in,
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
            blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
            log_scale, same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
        )
    if emit_nbr:
        return q, k, v, rel_states, sinks, q_in, normed_br
    return q, k, v, rel_states, sinks, q_in


def install_a10_g8_bridge() -> None:
    """Zero-peer-edit runtime bridge enabling full A5 `G8` (`-167.5 GB/step` at `1.2B`) across both full A10
    `dispatch_block` (`sac_mm`, `sac_full`, `sac_post`, `mlp_only`, `fused_split`, `direct`) and minimal fixed-mode
    `sac_full_block` host ports when `inkling_ckpt` / `sr43_sac_ckpt` load."""
    ic = sys.modules.get("inkling_ckpt")
    if ic is None:
        return
    if hasattr(ic, "dispatch_block") and not getattr(ic, "_a5_g8_ic_bridged", False):
        orig_split = ic.split_block
        orig_dispatch = ic.dispatch_block

        def _a5_g8_split_block(M_mod, blk, hidden_states, normed_blocks, messages, meta):
            if _a5_g8_ready(M_mod, blk, hidden_states, messages) and hasattr(blk, "_a5_split_post"):
                ic.STATS["split_visits"] = ic.STATS.get("split_visits", 0) + 1
                IAR = M_mod._IAR2
                emit_nbr = bool(blk.is_block_boundary and getattr(IAR, "G9_BOUNDARY", False))
                tap_q = IAR.G8Tap()
                if emit_nbr:
                    q, k, v, rel_states, sinks, q_in, normed_br_pre = _torch_ckpt(
                        _a5_sac_pre_g8, M_mod, blk, hidden_states, normed_blocks, meta, None, tap_q, True,
                        use_reentrant=False, preserve_rng_state=False,
                    )
                    attn_out = ic._attn(M_mod, blk, q, k, v, rel_states, sinks, meta)
                    q_g = IAR.g8_tap(q_in, tap_q)
                    return _torch_ckpt(
                        blk._a5_split_post, attn_out, q_g, hidden_states, normed_blocks, meta, True, normed_br_pre,
                        use_reentrant=False, preserve_rng_state=False,
                    )
                tap_h = IAR.G8Tap()
                q, k, v, rel_states, sinks, q_in = _torch_ckpt(
                    _a5_sac_pre_g8, M_mod, blk, hidden_states, normed_blocks, meta, tap_h, tap_q, False,
                    use_reentrant=False, preserve_rng_state=False,
                )
                attn_out = ic._attn(M_mod, blk, q, k, v, rel_states, sinks, meta)
                q_g = IAR.g8_tap(q_in, tap_q)
                br_g = IAR.g8_tap(hidden_states, tap_h)
                return _torch_ckpt(
                    blk._a5_split_post, attn_out, q_g, br_g, normed_blocks, meta, True, None,
                    use_reentrant=False, preserve_rng_state=False,
                )
            return orig_split(M_mod, blk, hidden_states, normed_blocks, messages, meta)

        def _a5_g8_dispatch_block(M_mod, blk, hidden_states, normed_blocks, messages, meta):
            install_a10_g8_bridge()
            if _a5_g8_ready(M_mod, blk, hidden_states, messages):
                prev_live = getattr(M_mod, "_G8_LIVE", False)
                if not prev_live:
                    plan = ic._resolve_plan(M_mod, blk, hidden_states, messages)
                    idx = int(blk.layer_idx)
                    lmode = plan[idx] if 0 <= idx < len(plan) else "fused_split"
                    if lmode == "direct":
                        M_mod._G8_LIVE = True
                        try:
                            return orig_dispatch(M_mod, blk, hidden_states, normed_blocks, messages, meta)
                        finally:
                            M_mod._G8_LIVE = prev_live
            return orig_dispatch(M_mod, blk, hidden_states, normed_blocks, messages, meta)

        ic.split_block = _a5_g8_split_block
        ic.dispatch_block = _a5_g8_dispatch_block
        ic._a5_g8_ic_bridged = True

    sac_mod = sys.modules.get("sr43_sac_ckpt")
    sac = (
        sac_mod
        if (sac_mod is not None and hasattr(sac_mod, "_sac_attn_post_and_residual"))
        else (ic if hasattr(ic, "_sac_attn_post_and_residual") else None)
    )
    layer_fns = getattr(ic, "LAYER_FNS", None)
    if sac is not None and hasattr(sac, "_sac_mlp_sac_mm_exec"):
        has_save_sc = "save_sc" in sac._sac_attn_post_and_residual.__code__.co_varnames
        has_ckpt_epi = "use_ckpt_epilogue" in sac._sac_attn_post_and_residual.__code__.co_varnames
        has_sac_bparts = hasattr(sac, "sac_mm_attn_post") and hasattr(sac, "sac_sconv_scale")

        def _make_sac_g8_fn(
            orig_fn, stat_key: str, ckpt_pre: bool, save_sc: bool, mlp_ckpt: bool, ckpt_epi: bool = False
        ):
            def _wrapped(M_mod, blk, hidden_states, normed_blocks, messages, meta):
                if not _a5_g8_ready(M_mod, blk, hidden_states, messages):
                    return orig_fn(M_mod, blk, hidden_states, normed_blocks, messages, meta)
                sac_stats = getattr(sac, "SAC_STATS", None)
                if isinstance(sac_stats, dict):
                    eff_key = stat_key if stat_key in sac_stats else "sac_full_visits"
                    sac_stats[eff_key] = sac_stats.get(eff_key, 0) + 1
                IAR = M_mod._IAR2
                dtype = hidden_states.dtype
                _, _, _, same1, same2, same3, _, _, _ = meta
                use_g9 = (
                    (not ckpt_pre)
                    and bool(blk.is_block_boundary)
                    and has_sac_bparts
                    and (not ckpt_epi or hasattr(sac, "_ckpt_sconv_and_scale"))
                    and bool(getattr(IAR, "G9_BOUNDARY", False))
                )
                tap_h = None if use_g9 else IAR.G8Tap()
                tap_q = IAR.G8Tap()
                if ckpt_pre:
                    q, k, v, rel_states, sinks, q_in = _torch_ckpt(
                        _a5_sac_pre_g8, M_mod, blk, hidden_states, normed_blocks, meta, tap_h, tap_q,
                        use_reentrant=False, preserve_rng_state=False,
                    )
                    normed_br = None
                elif use_g9:
                    q, k, v, rel_states, sinks, q_in, normed_br = _a5_sac_pre_g8(
                        M_mod, blk, hidden_states, normed_blocks, meta, None, tap_q, True
                    )
                else:
                    q, k, v, rel_states, sinks, q_in = _a5_sac_pre_g8(
                        M_mod, blk, hidden_states, normed_blocks, meta, tap_h, tap_q
                    )
                    normed_br = None
                attn_out = ic._attn(M_mod, blk, q, k, v, rel_states, sinks, meta)
                q_g = IAR.g8_tap(q_in, tap_q)
                sc_kw = {"save_sc": save_sc} if has_save_sc else {"sconv_ckpt": not save_sc}
                if ckpt_epi and has_ckpt_epi:
                    sc_kw["use_ckpt_epilogue"] = True
                if use_g9:
                    proj = sac.sac_mm_attn_post(attn_out, q_g, blk.o_gate_proj.weight, blk.o_proj.weight)
                    sconv_scale_fn = sac._get_g2_sconv_scale(M_mod) if hasattr(sac, "_get_g2_sconv_scale") else getattr(M_mod, "static_sconv_scale", None)
                    if (
                        getattr(M_mod, "G2_EPILOGUE", False)
                        and getattr(M_mod, "G2_KERNEL", False)
                        and getattr(M_mod, "G2_BOUNDARY", False)
                        and int(getattr(M_mod, "G2_BWD2", 0)) >= 2
                        and sconv_scale_fn is not None
                        and hidden_states.is_cuda
                        and dtype in (torch.bfloat16, torch.float32)
                        and blk.post_attn_scale is not None
                    ):
                        residual = sconv_scale_fn(
                            proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale
                        )
                    elif ckpt_epi:
                        residual = sac._ckpt_sconv_and_scale(
                            M_mod, proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale
                        )
                    else:
                        residual = sac.sac_sconv_scale(
                            M_mod, proj, blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale, save_sc
                        )
                    normed_br = IAR.g8_sink(normed_br)
                    mlp_blocks = [*normed_blocks, normed_br]
                else:
                    br_g = IAR.g8_tap(hidden_states, tap_h)
                    residual, mlp_blocks, normed_br = sac._sac_attn_post_and_residual(
                        M_mod, blk, attn_out, q_g, br_g, normed_blocks, same1, same2, same3, dtype, True, **sc_kw
                    )
                    if blk.is_block_boundary and normed_br is not None:
                        normed_br = IAR.g8_sink(normed_br)
                        mlp_blocks = [*normed_blocks, normed_br]
                tap_r = IAR.G8Tap()
                mlp_dt = dtype if (getattr(ic, "FORCE_FP32_MLP", False) or not residual.is_cuda) else torch.bfloat16
                m_h = IAR.block_attn_res_rms_norm(
                    mlp_blocks, residual, blk.mlp_res_query, blk.post_attention_layernorm, blk.eps, mlp_dt, dp_tap=tap_r
                )
                residual_g = IAR.g8_tap(residual, tap_r)
                if mlp_ckpt:
                    cb_a9 = getattr(sac, "_fire_a9_pre_mlp_cb", None)
                    if callable(cb_a9):
                        cb_a9(blk.gate_proj.weight)
                    m_f32 = _torch_ckpt(
                        M_mod._MLP_POST_NORMED,
                        m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
                        blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.post_mlp_scale,
                        use_reentrant=False, preserve_rng_state=False,
                    )
                    out = (residual_g + m_f32).to(dtype)
                else:
                    out = sac._sac_mlp_sac_mm_exec(
                        M_mod, blk, m_h, residual_g, same1, same2, same3, dtype, **sc_kw
                    )
                return out, normed_br
            _wrapped._a5_g8_wrapped = True
            return _wrapped

        if isinstance(layer_fns, dict) and hasattr(ic, "register_layer_fn"):
            for k_name, st_key, ck_p, sv_sc, m_ck, ck_ep in (
                ("sac_mm", "sac_mm_visits", False, False, False, False),
                ("sac_full", "sac_full_visits", False, True, False, False),
                ("sac_mm_ns", "sac_mm_ns_visits", False, True, False, False),
                ("sac_mm_ckpt", "sac_mm_ckpt_visits", False, False, False, True),
                ("sac_post", "sac_post_visits", True, False, False, False),
                ("mlp_only", "mlp_only_visits", False, False, True, False),
            ):
                cur_fn = layer_fns.get(k_name)
                if cur_fn is not None and not getattr(cur_fn, "_a5_g8_wrapped", False):
                    ic.register_layer_fn(k_name, _make_sac_g8_fn(cur_fn, st_key, ck_p, sv_sc, m_ck, ck_ep))

        for fn_attr, st_key, ck_p, sv_sc, m_ck in (
            ("sac_full_block", "sac_full_visits", False, True, False),
            ("sac_mm_block", "sac_mm_visits", False, False, False),
            ("sac_post_block", "sac_post_visits", True, False, False),
            ("mlp_only_block", "mlp_only_visits", False, False, True),
        ):
            for tgt_mod in (sac, ic):
                cur_blk_fn = getattr(tgt_mod, fn_attr, None)
                if cur_blk_fn is not None and not getattr(cur_blk_fn, "_a5_g8_wrapped", False):
                    setattr(tgt_mod, fn_attr, _make_sac_g8_fn(cur_blk_fn, st_key, ck_p, sv_sc, m_ck))
        if hasattr(sac, "sac_mm_ns_block") and hasattr(sac, "sac_full_block"):
            sac.sac_mm_ns_block = sac.sac_full_block

        if not hasattr(ic, "dispatch_block") and hasattr(ic, "split_block"):
            orig_sb = ic.split_block
            if not getattr(orig_sb, "_a5_g8_wrapped", False):
                sac_orig = getattr(getattr(sac, "sac_full_block", None), "__wrapped__", None)
                sb_name = getattr(orig_sb, "__name__", "")
                sb_consts = getattr(getattr(orig_sb, "__code__", None), "co_consts", ())
                sb_names = getattr(getattr(orig_sb, "__code__", None), "co_names", ())
                sb_is_fixed_sac = (
                    (sac_orig is not None and orig_sb is sac_orig)
                    or ("sac_full" in sb_name)
                    or ("_sac_attn_post_and_residual" in sb_names and "sac_full" not in sb_consts)
                )
                if sb_is_fixed_sac:
                    ic.split_block = _make_sac_g8_fn(orig_sb, "sac_full_visits", False, True, False)
                else:
                    def _a5_g8_standalone_split(M_mod, blk, hidden_states, normed_blocks, messages, meta):
                        cm = str(getattr(ic, "CKPT_MODE", getattr(ic, "ckpt_mode", getattr(ic, "MODE", ""))))
                        if (
                            "sac" not in cm
                            and _a5_g8_ready(M_mod, blk, hidden_states, messages)
                            and hasattr(blk, "forward_split_ckpt")
                        ):
                            return blk.forward_split_ckpt(hidden_states, normed_blocks, meta, use_g8=True)
                        return orig_sb(M_mod, blk, hidden_states, normed_blocks, messages, meta)
                    _a5_g8_standalone_split._a5_g8_wrapped = True
                    ic.split_block = _a5_g8_standalone_split

        orig_fbps = getattr(sac, "full_block_post_sac", None)
        if orig_fbps is not None and not getattr(orig_fbps, "_a5_g8_wrapped", False):
            def _a5_g8_full_block_post_sac(
                M_mod, blk, q, k, v, rel_states, sinks, q_in, hidden_states, normed_blocks, messages, meta,
                save_sc: bool = False, _orig=orig_fbps,
            ):
                if not _a5_g8_ready(M_mod, blk, hidden_states, messages):
                    return _orig(
                        M_mod, blk, q, k, v, rel_states, sinks, q_in, hidden_states, normed_blocks, messages, meta,
                        save_sc=save_sc,
                    )
                IAR = M_mod._IAR2
                dtype = hidden_states.dtype
                _, _, _, same1, same2, same3, _, _, _ = meta
                attn_out = ic._attn(M_mod, blk, q, k, v, rel_states, sinks, meta)
                sc_kw = {"save_sc": save_sc} if has_save_sc else {"sconv_ckpt": not save_sc}
                residual, mlp_blocks, normed_br = sac._sac_attn_post_and_residual(
                    M_mod, blk, attn_out, q_in, hidden_states, normed_blocks, same1, same2, same3, dtype, True, **sc_kw
                )
                if blk.is_block_boundary and normed_br is not None:
                    normed_br = IAR.g8_sink(normed_br)
                    mlp_blocks = [*normed_blocks, normed_br]
                tap_r = IAR.G8Tap()
                mlp_dt = dtype if (getattr(ic, "FORCE_FP32_MLP", False) or not residual.is_cuda) else torch.bfloat16
                m_h = IAR.block_attn_res_rms_norm(
                    mlp_blocks, residual, blk.mlp_res_query, blk.post_attention_layernorm, blk.eps, mlp_dt, dp_tap=tap_r
                )
                residual_g = IAR.g8_tap(residual, tap_r)
                out = sac._sac_mlp_sac_mm_exec(
                    M_mod, blk, m_h, residual_g, same1, same2, same3, dtype, **sc_kw
                )
                return out, normed_br
            _a5_g8_full_block_post_sac._a5_g8_wrapped = True
            sac.full_block_post_sac = _a5_g8_full_block_post_sac

        orig_sfap = getattr(sac, "sac_full_attn_post", None)
        if orig_sfap is not None and not getattr(orig_sfap, "_a5_g8_wrapped", False):
            def _a5_g8_sac_full_attn_post(
                M_mod, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta,
                mode: str = "sac_mm", _orig=orig_sfap,
            ):
                if mode in ("fused_split", "legacy_split") or not _a5_g8_ready(M_mod, blk, hidden_states, messages):
                    return _orig(
                        M_mod, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta, mode=mode
                    )
                IAR = M_mod._IAR2
                dtype = hidden_states.dtype
                _, _, _, same1, same2, same3, _, _, _ = meta
                save_sc = mode in ("sac_full", "sac_mm_ns")
                sc_kw = {"save_sc": save_sc} if has_save_sc else {"sconv_ckpt": not save_sc}
                residual, mlp_blocks, normed_br = sac._sac_attn_post_and_residual(
                    M_mod, blk, attn_out, q_in, hidden_states, normed_blocks, same1, same2, same3, dtype, True, **sc_kw
                )
                if blk.is_block_boundary and normed_br is not None:
                    normed_br = IAR.g8_sink(normed_br)
                    mlp_blocks = [*normed_blocks, normed_br]
                tap_r = IAR.G8Tap()
                mlp_dt = dtype if (getattr(ic, "FORCE_FP32_MLP", False) or not residual.is_cuda) else torch.bfloat16
                m_h = IAR.block_attn_res_rms_norm(
                    mlp_blocks, residual, blk.mlp_res_query, blk.post_attention_layernorm, blk.eps, mlp_dt, dp_tap=tap_r
                )
                residual_g = IAR.g8_tap(residual, tap_r)
                if mode == "mlp_only":
                    cb_a9 = getattr(sac, "_fire_a9_pre_mlp_cb", None)
                    if callable(cb_a9):
                        cb_a9(blk.gate_proj.weight)
                    m_f32 = _torch_ckpt(
                        M_mod._MLP_POST_NORMED,
                        m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
                        blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.post_mlp_scale,
                        use_reentrant=False, preserve_rng_state=False,
                    )
                    return (residual_g + m_f32).to(dtype), normed_br
                out = sac._sac_mlp_sac_mm_exec(
                    M_mod, blk, m_h, residual_g, same1, same2, same3, dtype, **sc_kw
                )
                return out, normed_br
            _a5_g8_sac_full_attn_post._a5_g8_wrapped = True
            sac.sac_full_attn_post = _a5_g8_sac_full_attn_post

        orig_sr63_fbps = getattr(sac, "sr63_full_block_post_sac", None)
        if orig_sr63_fbps is not None and not getattr(orig_sr63_fbps, "_a5_g8_wrapped", False):
            has_sr63_mode = hasattr(orig_sr63_fbps, "__code__") and ("mode" in orig_sr63_fbps.__code__.co_varnames)

            def _a5_g8_sr63_full_block_post_sac(
                M_mod, blk, attn_out, q_in, hidden_states, normed_blocks: list, meta: tuple,
                save_sc: bool = False, mode: str | None = None, _orig=orig_sr63_fbps,
            ):
                eff_mode = mode if mode is not None else ("sac_full" if save_sc else "sac_mm")
                if eff_mode in ("fused_split", "legacy_split") or not _a5_g8_ready(M_mod, blk, hidden_states, None):
                    if has_sr63_mode:
                        return _orig(
                            M_mod, blk, attn_out, q_in, hidden_states, normed_blocks, meta,
                            save_sc=save_sc, mode=mode,
                        )
                    return _orig(
                        M_mod, blk, attn_out, q_in, hidden_states, normed_blocks, meta, save_sc=save_sc
                    )
                IAR = M_mod._IAR2
                dtype = hidden_states.dtype
                _, _, _, same1, same2, same3, _, _, _ = meta
                save_sc_eff = eff_mode in ("sac_full", "sac_mm_ns")
                sc_kw = {"save_sc": save_sc_eff} if has_save_sc else {"sconv_ckpt": not save_sc_eff}
                residual, mlp_blocks, normed_br = sac._sac_attn_post_and_residual(
                    M_mod, blk, attn_out, q_in, hidden_states, normed_blocks, same1, same2, same3, dtype, True, **sc_kw
                )
                if blk.is_block_boundary and normed_br is not None:
                    normed_br = IAR.g8_sink(normed_br)
                    mlp_blocks = [*normed_blocks, normed_br]
                tap_r = IAR.G8Tap()
                mlp_dt = dtype if (getattr(ic, "FORCE_FP32_MLP", False) or not residual.is_cuda) else torch.bfloat16
                m_h = IAR.block_attn_res_rms_norm(
                    mlp_blocks, residual, blk.mlp_res_query, blk.post_attention_layernorm, blk.eps, mlp_dt, dp_tap=tap_r
                )
                residual_g = IAR.g8_tap(residual, tap_r)
                if eff_mode == "mlp_only":
                    cb_a9 = getattr(sac, "_fire_a9_pre_mlp_cb", None)
                    if callable(cb_a9):
                        cb_a9(blk.gate_proj.weight)
                    m_f32 = _torch_ckpt(
                        M_mod._MLP_POST_NORMED,
                        m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
                        blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.post_mlp_scale,
                        use_reentrant=False, preserve_rng_state=False,
                    )
                    out = (residual_g + m_f32).to(dtype)
                else:
                    out = sac._sac_mlp_sac_mm_exec(
                        M_mod, blk, m_h, residual_g, same1, same2, same3, dtype, **sc_kw
                    )
                if normed_br is not None:
                    normed_blocks = [*normed_blocks, normed_br]
                return out, normed_blocks
            _a5_g8_sr63_full_block_post_sac._a5_g8_wrapped = True
            sac.sr63_full_block_post_sac = _a5_g8_sr63_full_block_post_sac


def set_a4_enabled(enabled: bool) -> None:
    """Toggle optional Area A4 (`static_sconv_res`/`scale`, `dynamic_sconv_kv_proj`, `static_sconv_kv`) when present."""
    global G2_KERNEL, G2_BOUNDARY, USE_KV_SCONV, G2_EPILOGUE
    on = bool(enabled)
    G2_KERNEL = on and (static_sconv_res is not None)
    G2_BOUNDARY = on and (static_sconv_scale is not None)
    USE_KV_SCONV = on and (_SR35_KV is not None)
    G2_EPILOGUE = bool(A5_EAGER_RMS or G2_KERNEL)
    if inkling_sconv is not None:
        if hasattr(inkling_sconv, "MODE"):
            inkling_sconv.MODE = 1 if on else 0
        if on and hasattr(inkling_sconv, "BWD_IMPL") and isinstance(inkling_sconv.BWD_IMPL, dict):
            inkling_sconv.BWD_IMPL.setdefault(("kv", 4, 128), "scan_r32_u1_w1")
            inkling_sconv.BWD_IMPL.setdefault((4, 128), "scan_r32_u1_w1")


def set_a5_enabled(enabled: bool, stock_iar2=None) -> None:
    """Switch Unified Area A5 (`Part A+D`, `Part B`, `Part C`, `G2_EPILOGUE`, `G8`, `G9`) on or off at runtime."""
    global _IAR2, _BLOCK_AR, A5_EAGER_RMS, G2_EPILOGUE, G8_ACCUM
    on = bool(enabled)
    if on:
        _IAR2 = _A5_IAR2_DEFAULT
    elif stock_iar2 is not None:
        _IAR2 = stock_iar2
    if "_block_attn_res_impl" in globals():
        _BLOCK_AR = _IAR2.block_attn_res if _IAR2 is not None else _block_attn_res_impl
    A5_EAGER_RMS = on
    G2_EPILOGUE = bool(on or globals().get("G2_KERNEL", False))
    G8_ACCUM = on
    if _A5_IAR2_DEFAULT is not None and hasattr(_A5_IAR2_DEFAULT, "set_enabled"):
        _A5_IAR2_DEFAULT.set_enabled(on)
    elif _A5_IAR2_DEFAULT is not None and hasattr(_A5_IAR2_DEFAULT, "G9_BOUNDARY"):
        _A5_IAR2_DEFAULT.G9_BOUNDARY = on
    if _IAR2 is not None and hasattr(_IAR2, "G9_BOUNDARY"):
        _IAR2.G9_BOUNDARY = on
    if sr38_qk_clip_norm is not None:
        sr38_qk_clip_norm.set_enabled(on)
    if _SR37 is not None:
        _SR37.ENABLED = on


def configure_kernel_set(kernel_set: str = "auto", size: str | None = None) -> str:
    global _InklingTritonAttn, ACTIVE_KERNEL_SET
    raw_ks = (kernel_set or "auto").strip()
    if raw_ks == "auto":
        env_ks = os.environ.get("OTINK_KERNEL_SET", "").strip()
        if env_ks and env_ks != "auto":
            raw_ks = env_ks
    if raw_ks == "a2":
        raw_ks = "gd_a2"
    iaf_sets = getattr(inkling_attn_fused, "KERNEL_SETS", None)
    if (iaf_sets is not None and raw_ks in iaf_sets) or raw_ks in ("gd_a5", "gd_a4", "gd_a2", "gd_g1h128", "gd_g1"):
        resolved = raw_ks
    else:
        resolved = resolve_kernel_set(kernel_set, size=size)
    attn_candidates = (
        ("gd_a2", "gd_g1h128", "gd_joint_opt") if resolved in ("gd_a5", "gd_a4", "gd_a2")
        else (resolved, "gd_joint_opt") if resolved in ("gd_g1h128", "gd_g1")
        else (resolved,)
    )
    for _cand in attn_candidates:
        try:
            inkling_attn_fused.set_kernel_set(_cand)
            break
        except ValueError:
            if _cand == attn_candidates[-1]:
                raise
    _InklingTritonAttn = inkling_attn_fused.ACTIVE_ATTN_CLS
    use_a5 = resolved not in PRE_A5_KERNEL_SETS
    if resolved == "v2_base" and inkling_static_sconv is not None and hasattr(inkling_static_sconv, "BWD_IMPL"):
        inkling_static_sconv.BWD_IMPL.clear()
    set_a5_enabled(use_a5, stock_iar2=globals().get("_STOCK_IAR2"))
    _set_a4 = globals().get("set_a4_enabled")
    if callable(_set_a4):
        _set_a4(resolved not in globals().get("PRE_A4_KERNEL_SETS", PRE_A5_KERNEL_SETS))
    ACTIVE_KERNEL_SET = resolved
    _ic_mod = sys.modules.get("inkling_ckpt")
    if _ic_mod is not None and hasattr(_ic_mod, "set_kernel_set"):
        _ic_mod.set_kernel_set(resolved)
    install_a10_g8_bridge()
    return resolved


configure_kernel_set("auto")


# ==============================================================================
# Block Attention Residuals, Cross-Pass Message Gates & Inkling2Mini Trunk
# ==============================================================================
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
        out.add_(probs[:, :, k:k + 1] * states[k].float().unsqueeze(1))
    out_dt = torch.bfloat16 if prev_hidden.is_cuda else torch.float32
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
    dt = torch.bfloat16 if h.is_cuda else torch.float32
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(dt)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(dt)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(dt)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


_BLOCK_AR = _IAR2.block_attn_res if _IAR2 is not None else _block_attn_res_impl


def _fused_ar(x: torch.Tensor) -> bool:
    return _IAR2 is not None and (x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")


def _attn_call(blk, q, k, v, rel_states, sinks, meta):
    """Inkling attention for one block (Triton band + FA3 far field on CUDA, exact FP32 reference elsewhere)."""
    doc_start, doc_end, cu_seqlens = meta[0], meta[1], meta[6]
    if _HAS_TRITON and q.is_cuda:
        return inkling_attn_fused.inkling_attn_fused(
            q, k, v, rel_states, blk.rel_proj.weight, sinks,
            doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
        )
    return inkling_attn_ref(
        q, k, v, rel_states, blk.rel_proj.weight, sinks,
        cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
    )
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
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    use_sr38 = A5_EAGER_RMS and sr38_qk_clip_norm is not None and sr38_qk_clip_norm.is_enabled()
    use_kv_a4 = USE_KV_SCONV and (static_sconv_kv_proj is not None or static_sconv_kv is not None)
    if use_sr38 or use_kv_a4:
        q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
        if not use_sr38:
            q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)
        if USE_KV_SCONV and static_sconv_kv_proj is not None and getattr(_SR35_KV, "USE_PACKED_KV_PROJ", False):
            sinks = F.linear(q_in, wsink.to(dt)).float()
            rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
            k_conv_2d, v_conv_2d = static_sconv_kv_proj(k_in, v_in, wk, k_sconv_w, wv, v_sconv_w, same1, same2, same3)
            k_conv = k_conv_2d.view(N, KV, hd)
            v_conv = v_conv_2d.view(N, KV, hd)
        elif USE_KV_SCONV and static_sconv_kv is not None:
            k_raw = F.linear(k_in, wk.to(dt))
            v_raw = F.linear(v_in, wv.to(dt))
            sinks = F.linear(q_in, wsink.to(dt)).float()
            rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
            if not use_sr38:
                rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
            k_conv_2d, v_conv_2d = static_sconv_kv(k_raw, v_raw, k_sconv_w, v_sconv_w, same1, same2, same3)
            k_conv = k_conv_2d.view(N, KV, hd)
            v_conv = v_conv_2d.view(N, KV, hd)
        else:
            k_raw = F.linear(k_in, wk.to(dt))
            v_raw = F.linear(v_in, wv.to(dt))
            sinks = F.linear(q_in, wsink.to(dt)).float()
            rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
            k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
            v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
        if use_sr38:
            q, k, v, rel_states = sr38_qk_clip_norm.fused_qkv_rel_clip_norm(
                q_raw, q_scale, rel_raw, rel_scale, k_conv, v_conv, qk_clip, rel_clip, eps
            )
        else:
            k = l2_clip(k_conv, qk_clip)
            v = unweighted_rms_norm_f32(v_conv, eps).to(dt)
            if not (USE_KV_SCONV and static_sconv_kv is not None and not (static_sconv_kv_proj is not None and getattr(_SR35_KV, "USE_PACKED_KV_PROJ", False))):
                rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
        return q, k, v, rel_states, sinks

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
    use_sr38 = A5_EAGER_RMS and sr38_qk_clip_norm is not None and sr38_qk_clip_norm.is_enabled()
    use_dyn_a4 = (
        dynamic_sconv_kv is not None
        and inkling_sconv is not None
        and getattr(inkling_sconv, "MODE", 1) != 0
        and getattr(inkling_sconv, "USE_PAIRED_KV", True)
    )
    if use_sr38 or use_dyn_a4:
        q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
        sinks = F.linear(q_in, wsink.to(dt)).float()
        rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
        if use_dyn_a4:
            if (
                dynamic_sconv_kv_proj is not None
                and hasattr(inkling_sconv, "use_packed_kv_proj")
                and inkling_sconv.use_packed_kv_proj(N, KV, hd)
            ):
                k_conv_r, v_conv_r = dynamic_sconv_kv_proj(
                    k_in, wk, k_static_w, k_wproj, v_in, wv, v_static_w, v_wproj, same1, same2, same3, KV
                )
            else:
                k_raw = F.linear(k_in, wk.to(dt))
                v_raw = F.linear(v_in, wv.to(dt))
                k_conv_r, v_conv_r = dynamic_sconv_kv(
                    k_raw, k_in, k_static_w, k_wproj, v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV
                )
            k_conv = k_conv_r.view(N, KV, hd)
            v_conv = v_conv_r.view(N, KV, hd)
        else:
            k_raw = F.linear(k_in, wk.to(dt))
            k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
            v_raw = F.linear(v_in, wv.to(dt))
            v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
        if use_sr38:
            q, k, v, rel_states = sr38_qk_clip_norm.fused_qkv_rel_clip_norm(
                q_raw, q_scale, rel_raw, rel_scale, k_conv, v_conv, qk_clip, rel_clip, eps, log_scale
            )
        else:
            ls = log_scale[:, None, None]
            q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(dt)
            k = l2_clip(k_conv, qk_clip)
            v = unweighted_rms_norm_f32(v_conv, eps).to(dt)
            rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)
        return q, k, v, rel_states, sinks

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
    pa_scale: torch.Tensor = None,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
    if (
        pa_scale is not None
        and ACTIVE_KERNEL_SET != "v2_base"
        and G2_KERNEL
        and G2_BOUNDARY
        and G2_BWD2 >= 2
        and static_sconv_scale is not None
        and proj.dtype in (torch.bfloat16, torch.float32)
    ):
        return static_sconv_scale(proj, pa_sconv_w, same1, same2, same3, pa_scale)
    out = static_sconv(proj, pa_sconv_w, same1, same2, same3).float()
    return out * pa_scale.float() if pa_scale is not None else out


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
    pm_scale: torch.Tensor = None,
):
    dt = torch.bfloat16 if mlp_in_f32.is_cuda else torch.float32
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(dt)
    gate = F.linear(h, wg.to(dt)).float()
    up = F.linear(h, wu.to(dt)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(dt)
    out = F.linear(act, wd.to(dt))
    if (
        pm_scale is not None
        and ACTIVE_KERNEL_SET != "v2_base"
        and G2_KERNEL
        and G2_BOUNDARY
        and G2_BWD2 >= 2
        and static_sconv_scale is not None
        and out.dtype in (torch.bfloat16, torch.float32)
    ):
        return static_sconv_scale(out, pm_sconv_w, same1, same2, same3, pm_scale)
    res = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return res * pm_scale.float() if pm_scale is not None else res


def _mlp_normed_and_sconv(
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
    pm_scale: torch.Tensor = None,
):
    """`_mlp_and_sconv` after its RMSNorm (h is the bf16 output of the fused block-AR + RMSNorm kernel)."""
    dt = h.dtype
    gate = F.linear(h, wg.to(dt)).float()
    up = F.linear(h, wu.to(dt)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(dt)
    out = F.linear(act, wd.to(dt))
    if (
        pm_scale is not None
        and ACTIVE_KERNEL_SET != "v2_base"
        and G2_KERNEL
        and G2_BOUNDARY
        and G2_BWD2 >= 2
        and static_sconv_scale is not None
        and out.dtype in (torch.bfloat16, torch.float32)
    ):
        return static_sconv_scale(out, pm_sconv_w, same1, same2, same3, pm_scale)
    res = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return res * pm_scale.float() if pm_scale is not None else res


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_MLP_POST_NORMED = _mlp_normed_and_sconv


def compile_blocks(**kw):
    """Compile the fixed-shape dense projection/norm/short-conv/gate stages; Triton attention runs directly."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _MLP_POST_NORMED
    _MLP_POST_NORMED = torch.compile(_mlp_normed_and_sconv, **kw)
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)


if "_mlp_normed_and_sconv_a6ac" not in globals():
    _mlp_normed_and_sconv_a6ac = None
if "_mlp_normed_and_sconv_stock" not in globals():
    _mlp_normed_and_sconv_stock = None
if "A6_MODE" not in globals():
    A6_MODE = 3


def _attn_out_sconv_res(
    attn_out: torch.Tensor,
    q_in: torch.Tensor,
    wo_gate: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    pa_scale: torch.Tensor,
    block_residual: torch.Tensor,
):
    return block_residual.float() + _attn_out_and_sconv(
        attn_out, q_in, wo_gate, wo, pa_sconv_w, same1, same2, same3, pa_scale
    )


def _mlp_normed_sconv_res(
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
    pm_scale: torch.Tensor,
    residual: torch.Tensor,
    out_dtype: torch.dtype,
):
    if A6_MODE <= 0 and _mlp_normed_and_sconv_stock is not None:
        mlp_fn = _mlp_normed_and_sconv_stock
    elif _mlp_normed_and_sconv_a6ac is not None:
        mlp_fn = _mlp_normed_and_sconv if A6_MODE == 1 else _mlp_normed_and_sconv_a6ac
    else:
        mlp_fn = _mlp_normed_and_sconv
    return (residual + mlp_fn(
        h, wg, wu, wd, pm_sconv_w, same1, same2, same3, gate_cap, up_cap, pm_scale
    )).to(out_dtype)


def _attn_out_sconv_res_k(
    attn_out: torch.Tensor,
    q_in: torch.Tensor,
    wo_gate: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    pa_scale: torch.Tensor,
    block_residual: torch.Tensor,
    bwd2: int = 0,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
    return static_sconv_res(proj, pa_sconv_w, same1, same2, same3, pa_scale, block_residual, False, bwd2)


def _attn_out_sconv_scale_k(
    attn_out: torch.Tensor,
    q_in: torch.Tensor,
    wo_gate: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    pa_scale: torch.Tensor,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
    return static_sconv_scale(proj, pa_sconv_w, same1, same2, same3, pa_scale)


def _mlp_normed_sconv_res_k(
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
    pm_scale: torch.Tensor,
    residual: torch.Tensor,
    out_dtype: torch.dtype,
    bwd2: int = 0,
):
    dt = h.dtype
    gate = F.linear(h, wg.to(dt)).float()
    up = F.linear(h, wu.to(dt)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(dt)
    out = F.linear(act, wd.to(dt))
    return static_sconv_res(out, pm_sconv_w, same1, same2, same3, pm_scale, residual, out_dtype == torch.bfloat16, bwd2)


_ATTN_POST_RES = _attn_out_sconv_res
_MLP_POST_RES = _mlp_normed_sconv_res
_ATTN_POST_RES_K = _attn_out_sconv_res_k
_ATTN_POST_SCALE_K = _attn_out_sconv_scale_k
_MLP_POST_RES_K = _mlp_normed_sconv_res_k
_a5_orig_compile_blocks = compile_blocks


def compile_blocks(*args, **kw):
    """Compile dense projection/norm/short-conv/gate stages plus A5 G2_EPILOGUE residual stages."""
    _a5_orig_compile_blocks(*args, **kw)
    tc_kw = {k: v for k, v in kw.items() if k not in ("also_stock", "all_a6_modes")}
    global _ATTN_POST_RES, _MLP_POST_RES, _ATTN_POST_RES_K, _ATTN_POST_SCALE_K, _MLP_POST_RES_K
    _ATTN_POST_RES = torch.compile(_attn_out_sconv_res, **tc_kw)
    _MLP_POST_RES = torch.compile(_mlp_normed_sconv_res, **tc_kw)
    if static_sconv_res is not None:
        _ATTN_POST_RES_K = torch.compile(_attn_out_sconv_res_k, **tc_kw)
        _MLP_POST_RES_K = torch.compile(_mlp_normed_sconv_res_k, **tc_kw)
    if static_sconv_scale is not None:
        _ATTN_POST_SCALE_K = torch.compile(_attn_out_sconv_scale_k, **tc_kw)


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        full_every = max(1, int(c.get("full_attn_every", 6)))
        full_offset = int(c.get("full_attn_offset", 5)) % full_every
        self.is_sliding = ((layer_idx % full_every) != full_offset)
        self.num_passes = int(c["loop_num_passes"])
        self.is_loop_layer = (c["loop_num_passes"] > 1) and (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]
        self.use_sublayer_scale = bool(c.get("sublayer_scale", False))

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
        if self.use_sublayer_scale:
            self.post_attn_scale = nn.Parameter(torch.ones(D))
            self.post_mlp_scale = nn.Parameter(torch.ones(D))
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

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, far_or_fl = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states

        g8 = _G8_LIVE and G2_EPILOGUE and messages is None and _fused_ar(hidden_states)
        emit_nbr = bool(
            self.is_block_boundary
            and messages is None
            and _fused_ar(hidden_states)
            and getattr(_IAR2, "G9_BOUNDARY", False)
        )
        tap_h = _IAR2.G8Tap() if (g8 and not emit_nbr) else None
        tap_q = _IAR2.G8Tap() if g8 else None
        normed_br_pre = None
        if self.is_sliding:
            if messages is None and _fused_ar(hidden_states):
                if emit_nbr:
                    q_in, normed_br_pre = _IAR2.block_attn_res_rms_norm(
                        normed_blocks, hidden_states, self.attn_res_query, self.input_layernorm, self.eps, dtype,
                        dy_tap=tap_q if g8 else None, emit_nbr=True,
                    )
                    k_in = v_in = q_in
                elif g8:
                    q_in = k_in = v_in = _IAR2.block_attn_res_rms_norm(
                        normed_blocks, hidden_states, self.attn_res_query, self.input_layernorm, self.eps, dtype,
                        dp_tap=tap_h, dy_tap=tap_q,
                    )
                else:
                    q_in = k_in = v_in = _IAR2.block_attn_res_rms_norm(
                        normed_blocks, hidden_states, self.attn_res_query, self.input_layernorm, self.eps, dtype,
                    )
            elif messages is None:
                h_in = hidden_states if self.attn_res_query is None else _BLOCK_AR(
                    normed_blocks, hidden_states, self.attn_res_query, self.eps
                )
                q_in = k_in = v_in = rms_norm_f32(h_in, self.input_layernorm, self.eps).to(dtype)
            else:
                h_in = hidden_states if self.attn_res_query is None else _BLOCK_AR(
                    normed_blocks, hidden_states, self.attn_res_query, self.eps
                )
                qm, km, vm, mm = messages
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
            if messages is None and _fused_ar(hidden_states):
                if emit_nbr:
                    q_in, k_in, v_in, normed_br_pre = _IAR2.block_attn_res_rms_norm_3way(
                        normed_blocks, hidden_states, self.attn_res_query,
                        self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm, self.eps, dtype,
                        dy_tap=tap_q if g8 else None, emit_nbr=True,
                    )
                elif g8:
                    q_in, k_in, v_in = _IAR2.block_attn_res_rms_norm_3way(
                        normed_blocks, hidden_states, self.attn_res_query,
                        self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm, self.eps, dtype,
                        dp_tap=tap_h, dy_tap=tap_q,
                    )
                else:
                    q_in, k_in, v_in = _IAR2.block_attn_res_rms_norm_3way(
                        normed_blocks, hidden_states, self.attn_res_query,
                        self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm, self.eps, dtype,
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
            q, k, v, rel_states, sinks = _FULL_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                log_scale, same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
            )

        attn_out = _attn_call(self, q, k, v, rel_states, sinks, meta)

        mlp_dt = torch.bfloat16 if hidden_states.is_cuda else dtype
        if (G2_EPILOGUE or G2_KERNEL) and messages is None and _fused_ar(hidden_states):
            g2k = bool(
                G2_KERNEL and static_sconv_res is not None and dtype in (torch.bfloat16, torch.float32)
                and self.post_attn_scale is not None and self.post_mlp_scale is not None
            )
            a6_custom = (_mlp_normed_and_sconv_a6ac is not None and A6_MODE > 0)
            q_g = _IAR2.g8_tap(q_in, tap_q) if g8 else q_in
            if self.is_block_boundary:
                if g2k and G2_BOUNDARY and G2_BWD2 >= 2 and static_sconv_scale is not None:
                    residual = _ATTN_POST_SCALE_K(
                        attn_out, q_g, self.o_gate_proj.weight, self.o_proj.weight,
                        self.post_attn_sconv, same1, same2, same3, self.post_attn_scale,
                    )
                else:
                    residual = _ATTN_POST(
                        attn_out, q_g, self.o_gate_proj.weight, self.o_proj.weight,
                        self.post_attn_sconv, same1, same2, same3, self.post_attn_scale,
                    )
                if normed_br_pre is not None:
                    normed_br = normed_br_pre
                else:
                    br_g = _IAR2.g8_tap(block_residual, tap_h) if g8 else block_residual
                    normed_br = _IAR2.unweighted_rms_norm_bf16(br_g, self.eps, dtype)
                if g8:
                    normed_br = _IAR2.g8_sink(normed_br)
                mlp_blocks = [*normed_blocks, normed_br]
            elif g2k:
                br_g = _IAR2.g8_tap(block_residual, tap_h) if g8 else block_residual
                residual = _ATTN_POST_RES_K(
                    attn_out, q_g, self.o_gate_proj.weight, self.o_proj.weight,
                    self.post_attn_sconv, same1, same2, same3, self.post_attn_scale, br_g, G2_BWD2,
                )
                normed_br = None
                mlp_blocks = normed_blocks
            else:
                br_g = _IAR2.g8_tap(block_residual, tap_h) if g8 else block_residual
                residual = _ATTN_POST_RES(
                    attn_out, q_g, self.o_gate_proj.weight, self.o_proj.weight,
                    self.post_attn_sconv, same1, same2, same3, self.post_attn_scale, br_g,
                )
                normed_br = None
                mlp_blocks = normed_blocks
            tap_r = _IAR2.G8Tap() if g8 else None
            if g8:
                m_h = _IAR2.block_attn_res_rms_norm(
                    mlp_blocks, residual, self.mlp_res_query, self.post_attention_layernorm, self.eps, mlp_dt,
                    dp_tap=tap_r,
                )
                residual = _IAR2.g8_tap(residual, tap_r)
            else:
                m_h = _IAR2.block_attn_res_rms_norm(
                    mlp_blocks, residual, self.mlp_res_query, self.post_attention_layernorm, self.eps, mlp_dt,
                )
            if g2k and not a6_custom:
                out = _MLP_POST_RES_K(
                    m_h, self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                    self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.post_mlp_scale,
                    residual, dtype, G2_BWD2,
                )
            else:
                out = _MLP_POST_RES(
                    m_h, self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                    self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.post_mlp_scale,
                    residual, dtype,
                )
            return out, normed_br

        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3, self.post_attn_scale,
        )
        fused = _fused_ar(hidden_states)
        if self.is_block_boundary:
            if normed_br_pre is not None:
                normed_br = normed_br_pre
            elif fused:
                normed_br = _IAR2.unweighted_rms_norm_bf16(block_residual, self.eps, dtype)
            else:
                normed_br = unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        if messages is None and fused:
            m_h = _IAR2.block_attn_res_rms_norm(
                mlp_blocks, residual, self.mlp_res_query, self.post_attention_layernorm, self.eps, mlp_dt
            )
            m_f32 = _MLP_POST_NORMED(
                m_h, self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.post_mlp_scale,
            )
            return (residual + m_f32).to(dtype), normed_br
        m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
        if messages is not None:
            m_in = self.mlp_msg_gate(m_in, messages[3])
        m_f32 = _MLP_POST(
            m_in, self.post_attention_layernorm,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
            self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
            self.post_mlp_scale,
        )
        return (residual + m_f32).to(dtype), normed_br

    def _a5_split_pre(
        self, hidden_states: torch.Tensor, normed_blocks: list, meta, tap_h=None, tap_q=None, emit_nbr: bool = False
    ):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, far_or_fl = meta
        dtype = hidden_states.dtype
        normed_br = None
        if self.is_sliding:
            if emit_nbr:
                q_in, normed_br = _IAR2.block_attn_res_rms_norm(
                    normed_blocks, hidden_states, self.attn_res_query, self.input_layernorm, self.eps, dtype,
                    dp_tap=tap_h, dy_tap=tap_q, emit_nbr=True,
                )
            else:
                q_in = _IAR2.block_attn_res_rms_norm(
                    normed_blocks, hidden_states, self.attn_res_query, self.input_layernorm, self.eps, dtype,
                    dp_tap=tap_h, dy_tap=tap_q,
                )
            k_in = v_in = q_in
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
            if emit_nbr:
                q_in, k_in, v_in, normed_br = _IAR2.block_attn_res_rms_norm_3way(
                    normed_blocks, hidden_states, self.attn_res_query,
                    self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm, self.eps, dtype,
                    dp_tap=tap_h, dy_tap=tap_q, emit_nbr=True,
                )
            else:
                q_in, k_in, v_in = _IAR2.block_attn_res_rms_norm_3way(
                    normed_blocks, hidden_states, self.attn_res_query,
                    self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm, self.eps, dtype,
                    dp_tap=tap_h, dy_tap=tap_q,
                )
            q, k, v, rel_states, sinks = _FULL_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                log_scale, same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
            )
        if emit_nbr:
            return q, k, v, rel_states, sinks, q_in, normed_br
        return q, k, v, rel_states, sinks, q_in

    def _a5_split_post(
        self,
        attn_out: torch.Tensor,
        q_in: torch.Tensor,
        hidden_states: torch.Tensor,
        normed_blocks: list,
        meta,
        use_g8: bool = False,
        normed_br_pre: torch.Tensor | None = None,
    ):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, far_or_fl = meta
        dtype = hidden_states.dtype
        mlp_dt = torch.bfloat16 if hidden_states.is_cuda else dtype
        g2k = bool(
            G2_KERNEL and static_sconv_res is not None and dtype in (torch.bfloat16, torch.float32)
            and self.post_attn_scale is not None and self.post_mlp_scale is not None
        )
        a6_custom = (_mlp_normed_and_sconv_a6ac is not None and A6_MODE > 0)
        if self.is_block_boundary:
            if g2k and G2_BOUNDARY and G2_BWD2 >= 2 and static_sconv_scale is not None:
                residual = _ATTN_POST_SCALE_K(
                    attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
                    self.post_attn_sconv, same1, same2, same3, self.post_attn_scale,
                )
            else:
                residual = _ATTN_POST(
                    attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
                    self.post_attn_sconv, same1, same2, same3, self.post_attn_scale,
                )
            normed_br = (
                _IAR2.unweighted_rms_norm_bf16(hidden_states, self.eps, dtype)
                if normed_br_pre is None
                else normed_br_pre
            )
            if use_g8:
                normed_br = _IAR2.g8_sink(normed_br)
            mlp_blocks = [*normed_blocks, normed_br]
        elif g2k:
            residual = _ATTN_POST_RES_K(
                attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
                self.post_attn_sconv, same1, same2, same3, self.post_attn_scale, hidden_states, G2_BWD2,
            )
            normed_br = None
            mlp_blocks = normed_blocks
        else:
            residual = _ATTN_POST_RES(
                attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
                self.post_attn_sconv, same1, same2, same3, self.post_attn_scale, hidden_states,
            )
            normed_br = None
            mlp_blocks = normed_blocks
        tap_r = _IAR2.G8Tap() if (G8_ACCUM and torch.is_grad_enabled()) else None
        m_h = _IAR2.block_attn_res_rms_norm(
            mlp_blocks, residual, self.mlp_res_query, self.post_attention_layernorm, self.eps, mlp_dt,
            dp_tap=tap_r,
        )
        residual = _IAR2.g8_tap(residual, tap_r)
        if g2k and not a6_custom:
            out = _MLP_POST_RES_K(
                m_h, self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.post_mlp_scale,
                residual, dtype, G2_BWD2,
            )
        else:
            out = _MLP_POST_RES(
                m_h, self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.post_mlp_scale,
                residual, dtype,
            )
        return out, normed_br

    def forward_split_ckpt(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list,
        meta,
        use_g8: bool = False,
    ):
        emit_nbr = bool(self.is_block_boundary and getattr(_IAR2, "G9_BOUNDARY", False))
        tap_h = _IAR2.G8Tap() if (use_g8 and not emit_nbr) else None
        tap_q = _IAR2.G8Tap() if use_g8 else None
        if emit_nbr:
            q, k, v, rel_states, sinks, q_in, normed_br_pre = _torch_ckpt(
                self._a5_split_pre, hidden_states, normed_blocks, meta, tap_h, tap_q, True, use_reentrant=False
            )
            attn_out = _attn_call(self, q, k, v, rel_states, sinks, meta)
            q_g = _IAR2.g8_tap(q_in, tap_q)
            return _torch_ckpt(
                self._a5_split_post, attn_out, q_g, hidden_states, normed_blocks, meta, use_g8, normed_br_pre,
                use_reentrant=False,
            )
        q, k, v, rel_states, sinks, q_in = _torch_ckpt(
            self._a5_split_pre, hidden_states, normed_blocks, meta, tap_h, tap_q, False, use_reentrant=False
        )
        attn_out = _attn_call(self, q, k, v, rel_states, sinks, meta)
        q_g = _IAR2.g8_tap(q_in, tap_q)
        br_g = _IAR2.g8_tap(hidden_states, tap_h)
        return _torch_ckpt(
            self._a5_split_post, attn_out, q_g, br_g, normed_blocks, meta, use_g8, None, use_reentrant=False
        )


class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(CONFIG)
        self.c.update(c)
        assert self.c["loop_num_passes"] >= 1
        assert 0 <= self.c["loop_start"] <= self.c["loop_end"] <= self.c["layers"]
        if self.c["loop_num_passes"] > 1:
            assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
            assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        D = self.c["hidden"]
        num_loop = self.c["loop_end"] - self.c["loop_start"]
        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        if bool(self.c.get("use_smear", False)):
            self.smear_proj = nn.Parameter(torch.zeros(D))
            self.smear_bias = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("smear_proj", None)
            self.register_parameter("smear_bias", None)
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        if self.c["loop_num_passes"] > 1 and num_loop > 0:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))
        self._ws_dirty = True

    def set_dropout(self, emb_p: float = 0.0):
        self.emb_drop_p = max(0.0, float(emb_p))

    def set_reg_rates(self, emb_drop: float = 0.0, **kw):
        self.emb_drop_p = max(0.0, float(emb_drop))

    def mark_weights_dirty(self):
        self._ws_dirty = True

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
        sconv_std = self.c.get("sconv_init_std", 0.02)
        a_scale_init = float(self.c.get("attn_out_scale_init", 2.0))
        m_scale_init = float(self.c.get("mlp_out_scale_init", 0.5))
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        if bool(self.c.get("indep_head", True)):
            g_head = torch.Generator(device=self.lm_head.weight.device).manual_seed(seed + 10007)
            z_h = torch.empty(self.lm_head.weight.shape, device=self.lm_head.weight.device)
            nn.init.trunc_normal_(z_h, 0.0, 1.0, -3.0, 3.0, generator=g_head)
            self.lm_head.weight.copy_(z_h / math.sqrt(D))
        else:
            self.lm_head.weight.copy_(z / math.sqrt(D))

        self.embed_norm.fill_(1.0)
        if self.smear_proj is not None:
            self.smear_proj.zero_()
            self.smear_bias.fill_(-2.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()

        for blk in self.layers:
            for m in blk.modules():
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
            if blk.use_sublayer_scale:
                blk.post_attn_scale.fill_(a_scale_init)
                blk.post_mlp_scale.fill_(m_scale_init)

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        non_emb = total - emb - head
        loop_s, loop_e, n_passes = self.c["loop_start"], self.c["loop_end"], self.c["loop_num_passes"]
        loop_layer_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
        mq_numel = self.message_queries.numel() if self.message_queries is not None else 0
        msg_gate_params = (
            sum(
                p.numel()
                for blk in self.layers[loop_s:loop_e]
                if blk.is_loop_layer
                for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate)
                for p in g.parameters()
            )
            if (n_passes > 1 and loop_e > loop_s)
            else 0
        )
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

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] (bf16 on CUDA, fp32 on CPU)."""
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, ids.numel(), self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        act_dt = torch.bfloat16 if ids.is_cuda else torch.float32
        bounds_sl, far_or_fl = None, None   # block bounds and the far-field index are cached inside inkling_attn_fused
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, far_or_fl)

        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
            x_emb = self.embed(ids)
        if self.training and self.emb_drop_p > 0.0:
            x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)
        if A5_EAGER_RMS and _SR37 is not None and _SR37.use_triton(x_emb, 0):
            hidden_states = _SR37.embed_norm_and_smear(
                x_emb, self.embed_norm, self.smear_proj, self.smear_bias, same1, eps, act_dt
            )
        else:
            hidden_states = rms_norm(x_emb, self.embed_norm, eps).to(act_dt)
            if self.smear_proj is not None:
                g_sm = 0.20 * torch.sigmoid(
                    F.linear(hidden_states, self.smear_proj.unsqueeze(0).to(act_dt)).float() + self.smear_bias.float()
                )
                if hidden_states.shape[0] > 1:
                    prev_h = F.pad(hidden_states[:-1].float() * same1, (0, 0, 1, 0))
                else:
                    prev_h = torch.zeros_like(hidden_states, dtype=torch.float32)
                hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(act_dt)
        normed_blocks: list = []

        use_ckpt = torch.is_grad_enabled() and self.c.get("checkpoint_loop", True)
        _ic_mod = sys.modules.get("inkling_ckpt")
        has_a10_dispatch = (
            hasattr(_ic_mod, "dispatch_block")
            or hasattr(_ic_mod, "sac_full_block")
            or ("sr43_sac_ckpt" in sys.modules)
            or (
                hasattr(_ic_mod, "split_block")
                and "_sac_attn_post_and_residual"
                in getattr(getattr(_ic_mod.split_block, "__code__", None), "co_names", ())
            )
        )
        if has_a10_dispatch and use_ckpt and A5_EAGER_RMS:
            install_a10_g8_bridge()
        use_a5_split = bool(
            use_ckpt
            and A5_EAGER_RMS
            and G2_EPILOGUE
            and ACTIVE_KERNEL_SET not in PRE_A5_KERNEL_SETS
            and _fused_ar(hidden_states)
            and (grad_ckpt is not _torch_ckpt)
            and not has_a10_dispatch
        )
        use_split_g8 = bool(
            use_a5_split and G8_ACCUM and n_passes == 1 and _IAR2 is not None
            and hasattr(_IAR2, "G8Tap") and _SLIDE_PRE is not _sliding_attn_pre
        )
        global _G8_LIVE
        _G8_LIVE = bool(
            G8_ACCUM and torch.is_grad_enabled() and not use_ckpt and n_passes == 1 and _IAR2 is not None
            and hasattr(_IAR2, "G8Tap") and _SLIDE_PRE is not _sliding_attn_pre
        )
        if n_passes == 1:
            for blk in self.layers:
                if use_a5_split:
                    new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, meta, use_g8=use_split_g8)
                elif use_ckpt:
                    new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, use_reentrant=False)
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

            for blk in self.layers[loop_start:loop_end]:
                if use_a5_split:
                    new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, meta)
                elif use_ckpt:
                    new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, use_reentrant=False)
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
                        new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, msgs_i, meta, use_reentrant=False)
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

        if _fused_ar(hidden_states):
            return _IAR2.block_attn_res_rms_norm(
                normed_blocks, hidden_states, self.final_input_query, self.norm, eps, act_dt
            )
        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return rms_norm_f32(final_h, self.norm, eps).to(act_dt)


# ==============================================================================
# Spec 8.2 Inference Wrapper & Checkpoint Loader
# ==============================================================================
class _M:
    """Spec 8.2 pure static causal LM wrapper (zero cross-window or cross-session state)."""

    def __init__(
        self,
        model: Inkling2Mini,
        tok,
        device: torch.device,
        context: int,
        num_passes=None,
        extra_models=None,
        ens_weights=None,
        ens_temps=None,
    ):
        self.model = model
        self.models = [model] + (list(extra_models) if extra_models else [])
        n_m = len(self.models)
        self.ens_weights = [float(w) for w in ens_weights] if ens_weights else [1.0 / n_m] * n_m
        self.ens_temps = [float(t) for t in ens_temps] if ens_temps else [1.0] * n_m
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.num_passes = num_passes
        self._is_custom = isinstance(tok, CopyTikTok)
        self._head_casts = [None] * n_m

    def _get_head_weight(self, m_idx: int, dtype: torch.dtype) -> torch.Tensor:
        mdl = self.models[m_idx]
        w_base = mdl.lm_head.weight
        hsr = mdl.head_surface_rows
        hsr_ver = -1 if (hsr is None or hsr.numel() == 0) else int(hsr._version)
        key = (int(w_base.data_ptr()), int(w_base._version), hsr_ver, dtype, w_base.device)
        cached = self._head_casts[m_idx]
        if cached is not None and cached[0] == key:
            return cached[1]
        W = w_base
        if hsr is not None and hsr.numel() > 0:
            W = LEX.compose_vocab(W, hsr)
        W = W.to(dtype).contiguous()
        self._head_casts[m_idx] = (key, W)
        return W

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
    def _run_one_seq(self, m_idx: int, ids_1d: torch.Tensor) -> torch.Tensor:
        mdl = self.models[m_idx]
        cu, mx = doc_boundaries(ids_1d.unsqueeze(0), eos_id=self.eos_id)
        h = mdl.hidden(ids_1d, cu, mx, num_passes=self.num_passes)
        W = self._get_head_weight(m_idx, h.dtype)
        N = int(ids_1d.numel())
        V = int(W.shape[0])
        out = torch.empty((N, V), dtype=torch.float32, device=self.device)
        inv_t = 1.0 / max(1e-6, float(self.ens_temps[m_idx]))
        for i in range(0, N, 4096):
            lg = F.linear(h[i : i + 4096], W).float()
            out[i : i + 4096] = lg * inv_t if inv_t != 1.0 else lg
        return out

    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        if len(self.models) == 1:
            cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
            h = self.model.hidden(ids.reshape(-1), cu, mx, num_passes=self.num_passes)
            W = self._get_head_weight(0, h.dtype)
            V = int(W.shape[0])
            out = torch.empty((B * T, V), dtype=torch.float32, device=self.device)
            for i in range(0, B * T, 4096):
                out[i : i + 4096] = F.linear(h[i : i + 4096], W).float()
            return out.view(B, T, V)

        V = int(self.model.lm_head.weight.shape[0])
        out_all = torch.empty((B, T, V), dtype=torch.float32, device=self.device)
        for b in range(B):
            acc = None
            for m_idx in range(len(self.models)):
                w_m = float(self.ens_weights[m_idx])
                if w_m <= 0.0:
                    continue
                lp = F.log_softmax(self._run_one_seq(m_idx, ids[b]), dim=-1) + math.log(w_m)
                acc = lp if acc is None else torch.logaddexp(acc, lp)
            out_all[b] = acc
        return out_all


def load(out_dir: str, device, num_passes=None):
    dev = torch.device(device)
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if not os.environ.get("OTINK_KERNEL_SET", "").strip():
        meta = cfg.get("meta") if isinstance(cfg.get("meta"), dict) else {}
        configure_kernel_set(str(meta.get("kernel_set", "auto")), size=meta.get("size"))
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)

    ens_cfg = cfg.get("ensemble")
    if ens_cfg and len(ens_cfg.get("members", [])) >= 2:
        models_loaded = []
        for mem in ens_cfg["members"]:
            with torch.device("meta"):
                m_i = Inkling2Mini(mem["model"])
            sd_i = torch.load(os.path.join(out_dir, mem["weights_file"]), map_location=dev, weights_only=True)
            m_i.load_state_dict(sd_i, strict=True, assign=True)
            m_i.eval()
            models_loaded.append(m_i)
        return _M(
            models_loaded[0],
            tok,
            dev,
            int(cfg["model"]["seq_len"]),
            num_passes=num_passes,
            extra_models=models_loaded[1:],
            ens_weights=ens_cfg.get("weights"),
            ens_temps=ens_cfg.get("temps"),
        )

    with torch.device("meta"):
        model = Inkling2Mini(cfg["model"])
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev, weights_only=True)
    model.load_state_dict(sd, strict=True, assign=True)
    model.eval()
    return _M(model, tok, dev, int(cfg["model"]["seq_len"]), num_passes=num_passes)
