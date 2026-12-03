"""18L x 1024D Boundary-Aligned Unlooped Inkling 2 Mini (1-Pass, off=3) + SplitBand-FA3 + CanonD-SwiGLU + L0 MSAR-12 + BLexMixV.

Group A (`sr-14/exp09-inkling18-nocp-splitfar-boundfull-canond-msar12-60m`):
  1-pass `18L x 1024D` Inkling 2 Mini trunk (`layers=18, hidden=1024, inter=3072, heads=16, kv_heads=4,
  head_dim=64, full_attn_every=6, full_attn_offset=3, n_layers_per_attn_res_block=3, loop_num_passes=1`,
  310.81M total / 243.70M non-emb params) paired with SM90 Hopper kernels:
  - `inkling_attn_fused`: `SPLIT_FAR=True` built-in PyTorch FA far-field (`lags >= 1024`) + `BIAS_MODE="tile"`
    in-register `rel_bias` band + `_BOUNDS_CACHE` (fits `ckpt=0` compiled `32Kx8` `<= 50 GiB`).
  - `Full-32K=[L3, L9, L15]` Boundary Alignment: aligns every global retrieval layer with a `BlockAttnRes` boundary
    (`[0, 3, 6, 9, 12, 15]`), leaving 2 `SWA-1024 + CanonD-SwiGLU` synthesis coda layers (`L16, L17`).
  - `inkling_canond_swiglu`: Zero-copy SM90 Triton `<eos>`-isolated 4-tap `Canon-D` + `Softcap-SwiGLU`.
  - `L0` `MSAR-12` (`inkling_msar12`, `NB=7 <= 8`, `0` SM90 spills in `inkling_attnres` + `out.squeeze(0)`).
  - `BoundaryLexMixV` (`[L3, L6, L9, L12, L15, L17]`): crisp `x0` value residual into all 3 Full-32K layers, both
    midpoint SWA boundaries, and final coda layer `L17` (`gate_bias=-1.5`).
  - `SublayerScale(2.0, 0.5)`, `<eos>`-Smear, `/data/train` Sqrt-Repo-Balanced `<tool_args>` `LSE0(8.0)` `head_bias`,
    and SystemBodyMacro + IsoHomoCopyTikTok (`V=32,768`) + compile-away `DualSurface`.

Spec 8.2 interface: load(out_dir, device) -> M with tokenize / detokenize / token_offsets / bos_id / context / logits.
"""
import base64
import contextlib
import json
import math
import os
import re
import sys
import tempfile as _tempfile_early

if not os.environ.get("TRITON_CACHE_DIR"):
    _SCORE_JIT = f"/tmp/nanotb_score_jit_{os.getuid()}_{os.getpid()}"
    for _sub in ("tmp", "triton", "inductor", "torch_ext"):
        os.makedirs(f"{_SCORE_JIT}/{_sub}", mode=0o755, exist_ok=True)
    os.environ["TMPDIR"] = f"{_SCORE_JIT}/tmp"
    _tempfile_early.tempdir = f"{_SCORE_JIT}/tmp"
    os.environ["TRITON_CACHE_DIR"] = f"{_SCORE_JIT}/triton"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_SCORE_JIT}/inductor"
    os.environ["TORCH_EXTENSIONS_DIR"] = f"{_SCORE_JIT}/torch_ext"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import lexical as LEX
import inkling_attn_fused

try:
    import triton  # noqa: F401
    import inkling_attnres
    _HAS_TRITON = True
except ImportError:
    inkling_attnres = None
    _HAS_TRITON = False

try:
    import inkling_static_sconv
except ImportError:
    inkling_static_sconv = None

try:
    import inkling_msar12
except ImportError:
    inkling_msar12 = None

try:
    import inkling_canond_swiglu
except ImportError:
    inkling_canond_swiglu = None

try:
    import inkling_fourier_attn
except ImportError:
    inkling_fourier_attn = None

try:
    import inkling_holo_ema
except ImportError:
    inkling_holo_ema = None

BOS_ID, EOS_ID = 128000, 128001
SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"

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
    layers=18,
    heads=16,
    kv_heads=4,
    head_dim=64,
    sliding_window_size=1024,
    d_rel=16,
    rel_extent=1024,
    full_attn_every=6,
    full_attn_offset=3,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,     # 2 * sqrt(head_dim=64)
    rel_l2_clip_threshold=8.0,     # 2 * sqrt(d_rel=16)
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=3,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=0,
    loop_end=0,
    loop_num_passes=1,
    loop_gate_rank=32,
    eps=1e-6,
    seq_len=32768,
    checkpoint_loop=False,
    sublayer_scale=True,
    attn_out_scale_init=2.0,
    mlp_out_scale_init=0.5,
    mlp_down_radius_scale=1.0,
    use_canon_d=True,
    hydra_mode="hash",
    hydra_unit_rms=True,
    hydra_rows=8192,
    hydra_head_dim=64,
    use_hydra_out=False,
    hydra_out_heads=4,
    hydra_out_rows=32768,
    hydra_out_subdim=24,
    hydra_out_4gram=True,
    hydra_out_gate_init=0.25,
    holo_mode="holo2",
    use_smear=True,
    use_blexmix_v=False,
    lexmix_every=3,
    lexmix_gate_dim=32,
    lexmix_gate_bias=-1.5,
    use_dense_ve=False,
    fourier_near_ext=64,
    fourier_nfreq=32,
    head_mode="tanh30",
    ve_layers="3,9,15",
    ve_gate_bias=-1.5,
    ar_reset_boundary=True,
    eval_bos_cont=False,
    pack_proj=True,
    emb_drop=0.0,
)


def default_softcap_scale(head_mode: str) -> float:
    m = (head_mode or "linear").strip().lower()
    if m in ("asym23", "asym_sig23", "sig23"):
        return 23.0
    if m in ("tanh30", "tanh"):
        return 30.0
    return 1.0


def apply_head_softcap_f32(
    raw_f32: torch.Tensor, head_mode: str, softcap_scale: float, head_bias_f32=None
) -> torch.Tensor:
    m = (head_mode or "linear").strip().lower()
    sc = float(softcap_scale)
    if m in ("asym23", "asym_sig23", "sig23"):
        lg = sc * torch.sigmoid((raw_f32 + 5.0) * (1.0 / 7.5))
    elif m in ("tanh30", "tanh"):
        lg = sc * torch.tanh(raw_f32 * (1.0 / 30.0))
    else:
        lg = raw_f32 * sc if sc != 1.0 else raw_f32
    if head_bias_f32 is not None:
        lg = lg + head_bias_f32
    return lg


def _parse_layer_list(spec, n_layers: int) -> tuple[int, ...]:
    if spec is None:
        return ()
    if isinstance(spec, (list, tuple, set)):
        raw_items = list(spec)
    else:
        s = str(spec).strip()
        if not s or s.lower() in ("none", "off", "false", "-1"):
            return ()
        raw_items = [tok.strip() for tok in s.split(",") if tok.strip()]
    out = []
    for x in raw_items:
        li = int(x)
        if li < 0:
            li = n_layers + li
        if 0 <= li < n_layers and li not in out:
            out.append(li)
    return tuple(sorted(out))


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
    doc_start._sr48_pack = {}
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


def unit_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """Unit-gain zero-init-exact 4-tap causal short conv `(conv(x) + x)`, isolated at `<eos>` boundaries."""
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if xf.shape[0] > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if xf.shape[0] > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    return (y + xf).to(x.dtype)


_unit_sconv_ref = unit_sconv
if inkling_static_sconv is not None and hasattr(inkling_static_sconv, "unit_sconv"):
    unit_sconv = inkling_static_sconv.unit_sconv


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
    s_col = sinks.float().transpose(0, 1).unsqueeze(-1)
    if not q.is_cuda and cu_seqlens.numel() > 2:
        # Per-document slicing avoids cross-document O(N^2) allocation on multi-doc packed batches
        cu_list = cu_seqlens.tolist()
        outs = []
        for d_i in range(len(cu_list) - 1):
            a, b = int(cu_list[d_i]), int(cu_list[d_i + 1])
            m = b - a
            if m <= 0:
                continue
            qs_d = q[a:b].float()
            ks_d = k[a:b].float().repeat_interleave(rep, dim=1)
            vs_d = v[a:b].float().repeat_interleave(rep, dim=1)
            scores_d = torch.einsum("qhd,khd->hqk", qs_d, ks_d) * scale
            idx_d = torch.arange(m, device=q.device, dtype=torch.int64)
            dist_d = idx_d[:, None] - idx_d[None, :]
            rl_d = rel_logits_all[a:b].permute(1, 0, 2)
            g_idx = dist_d.clamp(0, rel_ext - 1).unsqueeze(0).expand(H, m, m)
            pos_b = rl_d.gather(-1, g_idx).masked_fill((dist_d < 0) | (dist_d >= rel_ext), 0.0)
            scores_d = scores_d + pos_b
            inv_d = dist_d < 0
            if is_sliding:
                inv_d = inv_d | (dist_d >= window)
            scores_d = scores_d.masked_fill(inv_d.unsqueeze(0), float("-inf"))
            probs_d = F.softmax(torch.cat([scores_d, s_col[:, a:b, :]], dim=-1), dim=-1)[..., :-1]
            outs.append(torch.einsum("hqk,khd->qhd", probs_d, vs_d).to(q.dtype))
        return torch.cat(outs, dim=0) if outs else q.new_empty((0, H, hd))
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
    probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
    return torch.einsum("hqk,khd->qhd", probs, vs).to(q.dtype)


_InklingTritonAttn = inkling_attn_fused.InklingAttnFused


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


_BLOCK_AR = inkling_attnres.block_attn_res if inkling_attnres is not None else _block_attn_res_impl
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


def _blend_lexmix_v(
    v_raw: torch.Tensor,
    v_in: torch.Tensor,
    x0: torch.Tensor,
    wve: torch.Tensor,
    ve_gate_1d: torch.Tensor,
    ve_bias_1d: torch.Tensor,
    KV: int,
    hd: int,
    gd: int,
) -> torch.Tensor:
    N = v_raw.shape[0]
    dt = v_in.dtype
    ve = F.linear(x0, wve.to(dt)).view(N, KV, hd)
    logits_g = F.linear(
        v_in[:, :gd].float(),
        ve_gate_1d.view(KV, gd).float(),
        ve_bias_1d.float(),
    )
    sig = torch.sigmoid(logits_g)
    g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
    g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
    return (g_vr * v_raw.reshape(N, KV, hd) + g_ve * ve).reshape(N, KV * hd)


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
    pack_proj: bool = True,
    w_slide_pack: torch.Tensor = None,
    kv_sconv_pair: torch.Tensor = None,
    x0: torch.Tensor = None,
    wve: torch.Tensor = None,
    ve_gate_1d: torch.Tensor = None,
    ve_bias_1d: torch.Tensor = None,
    gd: int = 32,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    if pack_proj and (q_in is k_in) and (q_in is v_in):
        w_cat = (
            w_slide_pack
            if w_slide_pack is not None
            else torch.cat((wq.to(dt), wk.to(dt), wv.to(dt), wsink.to(dt), wrel.to(dt)), dim=0)
        )
        kv_w = kv_sconv_pair if kv_sconv_pair is not None else torch.cat((k_sconv_w, v_sconv_w), dim=-1)
        if wve is None or x0 is None:
            q_raw, kv_raw, sink_raw, rel_raw = F.linear(q_in, w_cat).split(
                (H * hd, 2 * KV * hd, H, H * d_rel), dim=-1
            )
            kv_in = kv_raw
        else:
            q_raw, k_raw, v_raw, sink_raw, rel_raw = F.linear(q_in, w_cat).split(
                (H * hd, KV * hd, KV * hd, H, H * d_rel), dim=-1
            )
            v_in_sc = _blend_lexmix_v(v_raw, v_in, x0, wve, ve_gate_1d, ve_bias_1d, KV, hd, gd)
            kv_in = torch.cat((k_raw, v_in_sc), dim=-1)
        q = scaled_l2_clip(q_raw.reshape(N, H, hd), q_scale.view(H, hd), qk_clip)
        k_conv, v_conv = static_sconv(kv_in, kv_w, same1, same2, same3).split(KV * hd, dim=-1)
        k = l2_clip(k_conv.contiguous().view(N, KV, hd), qk_clip)
        v = unweighted_rms_norm_f32(v_conv.contiguous().view(N, KV, hd), eps).to(dt)
        sinks = sink_raw.float().contiguous()
        rel_states = scaled_l2_clip(rel_raw.reshape(N, H, d_rel), rel_scale.view(H, d_rel), rel_clip)
        return q, k, v, rel_states, sinks

    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    if wve is not None and x0 is not None:
        v_raw = _blend_lexmix_v(v_raw, v_in, x0, wve, ve_gate_1d, ve_bias_1d, KV, hd, gd)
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
    pack_proj: bool = True,
    w_full_qrs: torch.Tensor = None,
    x0: torch.Tensor = None,
    wve: torch.Tensor = None,
    ve_gate_1d: torch.Tensor = None,
    ve_bias_1d: torch.Tensor = None,
    gd: int = 32,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    ls = log_scale[:, None, None]
    if pack_proj:
        w_qrs = (
            w_full_qrs
            if w_full_qrs is not None
            else torch.cat((wq.to(dt), wsink.to(dt), wrel.to(dt)), dim=0)
        )
        q_raw, sink_raw, rel_raw = F.linear(q_in, w_qrs).split((H * hd, H, H * d_rel), dim=-1)
        q = (scaled_l2_clip(q_raw.reshape(N, H, hd), q_scale.view(H, hd), qk_clip).float() * ls).to(dt)
        sinks = sink_raw.float().contiguous()
        rel_states = (scaled_l2_clip(rel_raw.reshape(N, H, d_rel), rel_scale.view(H, d_rel), rel_clip).float() * ls).to(
            dt
        )
    else:
        q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
        q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(dt)
        sinks = F.linear(q_in, wsink.to(dt)).float()
        rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
        rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    if wve is not None and x0 is not None:
        v_raw = _blend_lexmix_v(v_raw, v_in, x0, wve, ve_gate_1d, ve_bias_1d, KV, hd, gd)
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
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
    pa_scale: torch.Tensor = None,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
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
    gate_sconv_w: torch.Tensor = None,
    up_sconv_w: torch.Tensor = None,
    pack_proj: bool = True,
    w_gu_pack: torch.Tensor = None,
    gu_sconv_pair: torch.Tensor = None,
    doc_start: torch.Tensor = None,
):
    dt = torch.bfloat16 if mlp_in_f32.is_cuda else torch.float32
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(dt)
    use_fused_canond = (
        gate_sconv_w is not None
        and up_sconv_w is not None
        and inkling_canond_swiglu is not None
        and doc_start is not None
    )
    if pack_proj:
        w_gu = w_gu_pack if w_gu_pack is not None else torch.cat((wg.to(dt), wu.to(dt)), dim=0)
        gu_raw = F.linear(h, w_gu)
        I = wg.shape[0]
        if use_fused_canond:
            gate_raw, up_raw = gu_raw.split(I, dim=-1)
            act = inkling_canond_swiglu.canond_swiglu(
                gate_raw, up_raw, gate_sconv_w, up_sconv_w, doc_start, gate_cap, up_cap
            )
        elif gate_sconv_w is not None and up_sconv_w is not None:
            gu_sw = gu_sconv_pair if gu_sconv_pair is not None else torch.cat((gate_sconv_w, up_sconv_w), dim=-1)
            gate_raw, up_raw = unit_sconv(gu_raw, gu_sw, same1, same2, same3).split(I, dim=-1)
            gate = gate_raw.float()
            up = up_raw.float()
            act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(dt)
        else:
            gate_raw, up_raw = gu_raw.split(I, dim=-1)
            if gate_sconv_w is not None:
                gate_raw = unit_sconv(gate_raw, gate_sconv_w, same1, same2, same3)
            if up_sconv_w is not None:
                up_raw = unit_sconv(up_raw, up_sconv_w, same1, same2, same3)
            gate = gate_raw.float()
            up = up_raw.float()
            act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(dt)
    else:
        gate_raw = F.linear(h, wg.to(dt))
        up_raw = F.linear(h, wu.to(dt))
        if use_fused_canond:
            act = inkling_canond_swiglu.canond_swiglu(
                gate_raw, up_raw, gate_sconv_w, up_sconv_w, doc_start, gate_cap, up_cap
            )
        else:
            if gate_sconv_w is not None:
                gate_raw = unit_sconv(gate_raw, gate_sconv_w, same1, same2, same3)
            if up_sconv_w is not None:
                up_raw = unit_sconv(up_raw, up_sconv_w, same1, same2, same3)
            gate = gate_raw.float()
            up = up_raw.float()
            act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(dt)
    out = F.linear(act, wd.to(dt))
    res = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return res * pm_scale.float() if pm_scale is not None else res


def _eos_shift_f32(u0: torch.Tensor, k: int, doc_start: torch.Tensor) -> torch.Tensor:
    N = u0.shape[0]
    if k <= 0 or N <= k:
        return u0 if k == 0 else torch.zeros_like(u0)
    idx = torch.arange(k, N, device=u0.device, dtype=torch.int32)
    same = (idx - k >= doc_start[k:]).to(u0.dtype).unsqueeze(-1)
    return F.pad(u0[:-k] * same, (0, 0, k, 0))


def _hydra_msar_fn(x0: torch.Tensor, w_msar: torch.Tensor, doc_start: torch.Tensor, eps: float) -> torch.Tensor:
    dt = torch.bfloat16 if x0.is_cuda else torch.float32
    u0 = unweighted_rms_norm_f32(x0, eps)
    u1 = _eos_shift_f32(u0, 1, doc_start)
    u2 = _eos_shift_f32(u0, 2, doc_start)
    u3 = _eos_shift_f32(u0, 3, doc_start)
    c4 = (u0 + u1 + u2 + u3) * 0.5
    c8 = c4 + (
        _eos_shift_f32(u0, 4, doc_start)
        + _eos_shift_f32(u0, 5, doc_start)
        + _eos_shift_f32(u0, 6, doc_start)
        + _eos_shift_f32(u0, 7, doc_start)
    ) * 0.25
    feats = unweighted_rms_norm_f32(torch.cat([u0, u1, c4, c8], dim=-1), eps).to(dt)
    return F.linear(feats, w_msar.to(dt))


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_HYDRA_MSAR = _hydra_msar_fn


def _hydra_hash_fn(
    ids_1d: torch.Tensor,
    doc_start: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    norm_w: torch.Tensor,
    proj_w: torch.Tensor,
    pad_id: int,
    p0: int,
    p1: int,
    p2: int,
    p3: int,
    dtype: torch.dtype,
    eps: float,
) -> torch.Tensor:
    N = ids_1d.shape[0]
    t0 = ids_1d.long()
    if N > 1:
        idx1 = torch.arange(1, N, device=ids_1d.device, dtype=doc_start.dtype)
        s1 = torch.where(idx1 - 1 >= doc_start[1:], t0[:-1], pad_id)
        t1 = F.pad(s1, (1, 0), value=pad_id)
    else:
        t1 = torch.full_like(t0, pad_id)
    if N > 2:
        idx2 = torch.arange(2, N, device=ids_1d.device, dtype=doc_start.dtype)
        s2 = torch.where(idx2 - 2 >= doc_start[2:], t0[:-2], pad_id)
        t2 = F.pad(s2, (2, 0), value=pad_id)
    else:
        t2 = torch.full_like(t0, pad_id)
    t1p = t1 + 1
    t2p = t2 + 1
    c0 = (t0 * 1000003 + t1p * 999983) % p0
    c1 = (t0 * 1300021 + t1p * 1299989) % p1
    c2 = (t0 * 1600033 + t1p * 1599997 + t2p * 1599991) % p2
    c3 = (t0 * 1900009 + t1p * 1899997 + t2p * 1899991) % p3
    cat = torch.cat(
        (F.embedding(c0, w0), F.embedding(c1, w1), F.embedding(c2, w2), F.embedding(c3, w3)),
        dim=-1,
    )
    h = rms_norm_f32(cat, norm_w, eps).to(dtype)
    return F.linear(h, proj_w if proj_w.dtype == dtype else proj_w.to(dtype))


_HYDRA_HASH = _hydra_hash_fn


def compile_blocks(**kw):
    """Compile the fixed-shape dense projection/norm/short-conv/gate stages; Triton attention runs directly."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _HYDRA_MSAR, _HYDRA_HASH
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)
    _HYDRA_MSAR = torch.compile(_hydra_msar_fn, **kw)
    _HYDRA_HASH = torch.compile(_hydra_hash_fn, **kw)


def uncompile_blocks():
    """Restore eager block functions (N3 guard when `torch.utils.checkpoint` is active)."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _HYDRA_MSAR, _HYDRA_HASH
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MSG_GATE = _msg_gate_fn
    _HYDRA_MSAR = _hydra_msar_fn
    _HYDRA_HASH = _hydra_hash_fn


@contextlib.contextmanager
def eager_eval_scope():
    """Temporarily run dense block helpers eagerly during variable-length holdout eval/calibration (O(1) swap)."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _HYDRA_MSAR, _HYDRA_HASH
    saved = (_SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _HYDRA_MSAR, _HYDRA_HASH)
    uncompile_blocks()
    try:
        yield
    finally:
        _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _HYDRA_MSAR, _HYDRA_HASH = saved


class CompositionalHydraMSARMemory(nn.Module):
    """Zero-memorization compositional `Hydra-MSAR` multi-scale (`K=1,2,4,8`) `<eos>`-isolated depth source."""

    def __init__(self, hidden: int):
        super().__init__()
        self.w_msar = nn.Linear(4 * hidden, hidden, bias=False)

    @torch.no_grad()
    def reset_parameters(self, g: torch.Generator):
        self.w_msar.weight.normal_(0.0, (4 * self.w_msar.out_features) ** -0.5, generator=g)

    def forward(self, x0: torch.Tensor, doc_start: torch.Tensor, eps: float) -> torch.Tensor:
        return _HYDRA_MSAR(x0, self.w_msar.weight, doc_start, eps)


def _largest_primes_below(cap: int, count: int) -> tuple:
    out = []
    n = max(5, int(cap) | 1)
    if n > cap:
        n -= 2
    while len(out) < count and n >= 3:
        is_p = True
        r = int(math.isqrt(n))
        for d in range(3, r + 1, 2):
            if n % d == 0:
                is_p = False
                break
        if is_p:
            out.append(n)
        n -= 2
    return tuple(out)


class PrimeHashedHydraMemory(nn.Module):
    """`<eos>`-isolated prime-hashed bigram/trigram depth source (`hydra/memory.py`)."""

    MULTS = (
        (1000003, 999983, 999979),
        (1300021, 1299989, 1299971),
        (1600033, 1599997, 1599991),
        (1900009, 1899997, 1899991),
    )

    def __init__(self, vocab: int, hidden: int, rows: int = 8192, head_dim: int = 64):
        super().__init__()
        self.pad = int(vocab)
        self.orders = (2, 3)
        self.heads = 2
        if int(rows) == 8192:
            self.primes = (8191, 8179, 8171, 8167)
        elif int(rows) == 4096:
            self.primes = (4093, 4091, 4079, 4073)
        else:
            self.primes = _largest_primes_below(int(rows), 4)
        self.head_dim = int(head_dim)
        d_mem = 4 * self.head_dim
        self.tables = nn.ModuleList([nn.Embedding(p, self.head_dim) for p in self.primes])
        for tb in self.tables:
            tb.weight._force_adam = True
        self.norm = nn.Parameter(torch.ones(d_mem))
        self.proj = nn.Linear(d_mem, hidden, bias=False)

    @torch.no_grad()
    def reset_parameters(self, g: torch.Generator):
        d_mem = max(1, int(self.proj.in_features))
        for tb in self.tables:
            tb.weight.normal_(0.0, 1.0 / d_mem, generator=g)
        self.norm.fill_(1.0)
        self.proj.weight.normal_(0.0, d_mem ** -0.5, generator=g)

    def forward(self, ids_1d: torch.Tensor, doc_start: torch.Tensor, dtype: torch.dtype, eps: float) -> torch.Tensor:
        p0, p1, p2, p3 = self.primes
        return _HYDRA_HASH(
            ids_1d, doc_start,
            self.tables[0].weight, self.tables[1].weight, self.tables[2].weight, self.tables[3].weight,
            self.norm, self.proj.weight,
            self.pad, p0, p1, p2, p3,
            dtype, eps,
        )


class CRTK4HydraOut234Memory(nn.Module):
    """Multi-Hash CRT (`K` coprime prime-modulus heads/order) `<eos>`-isolated `{2,3,4}`-gram readout memory."""

    _MULTS = (
        (1000003, 1000033, 1000037, 1000039),
        (1000081, 1000099, 1000117, 1000121),
        (1000133, 1000151, 1000159, 1000171),
        (1000183, 1000187, 1000193, 1000199),
        (1000211, 1000213, 1000231, 1000249),
        (1000253, 1000273, 1000289, 1000291),
        (1000303, 1000313, 1000333, 1000357),
        (1000367, 1000381, 1000393, 1000397),
        (1000403, 1000409, 1000423, 1000427),
        (1000429, 1000453, 1000457, 1000483),
        (1000493, 1000507, 1000537, 1000541),
        (1000547, 1000577, 1000579, 1000589),
        (1000609, 1000619, 1000621, 1000639),
        (1000651, 1000667, 1000669, 1000679),
        (1000691, 1000697, 1000721, 1000723),
        (1000733, 1000763, 1000777, 1000793),
    )

    def __init__(
        self,
        hidden: int,
        rows: int = 32768,
        heads: int = 4,
        subdim: int = 24,
        use_4gram: bool = True,
    ):
        super().__init__()
        self.heads = max(1, min(4, int(heads)))
        self.use_4gram = bool(use_4gram)
        self.n_orders = 3 if self.use_4gram else 2
        n_tbl = self.n_orders * self.heads
        self.primes = _largest_primes_below(max(31, int(rows)), n_tbl)
        self.subdim = max(4, int(subdim))
        self.tables = nn.ModuleList([nn.Embedding(p, self.subdim) for p in self.primes])
        self.ngram_proj = nn.Linear(n_tbl * self.subdim, int(hidden), bias=False)
        self.ngram_proj.weight._force_adam = True

    @torch.no_grad()
    def reset_parameters(self, g: torch.Generator):
        for tb in self.tables:
            nn.init.trunc_normal_(tb.weight, 0.0, 0.02, -0.06, 0.06, generator=g)
        nn.init.trunc_normal_(self.ngram_proj.weight, 0.0, 0.02, -0.06, 0.06, generator=g)

    def forward(
        self,
        ids: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        dtype: torch.dtype,
        eps: float,
    ) -> torch.Tensor:
        t0 = ids.long()
        n = t0.numel()
        if n == 0:
            return torch.empty((0, self.ngram_proj.out_features), dtype=torch.float32, device=ids.device)
        z_bool = torch.zeros(n, dtype=torch.bool, device=ids.device)
        z_id = torch.zeros_like(t0)
        if n > 1:
            s1 = F.pad(same1.squeeze(-1) > 0.5, (1, 0), value=False)
            t1 = torch.where(s1, F.pad(t0[:-1], (1, 0), value=0), z_id)
        else:
            s1, t1 = z_bool, z_id
        if n > 2:
            s2 = F.pad(same2.squeeze(-1) > 0.5, (2, 0), value=False)
            t2 = torch.where(s2, F.pad(t0[:-2], (2, 0), value=0), z_id)
        else:
            s2, t2 = z_bool, z_id
        if self.use_4gram and n > 3:
            s3 = F.pad(same3.squeeze(-1) > 0.5, (3, 0), value=False)
            t3 = torch.where(s3, F.pad(t0[:-3], (3, 0), value=0), z_id)
        else:
            s3, t3 = z_bool, z_id

        m1 = s1.to(dtype).unsqueeze(-1)
        m2 = s2.to(dtype).unsqueeze(-1)
        m3 = s3.to(dtype).unsqueeze(-1) if self.use_4gram else None

        parts = []
        idx = 0
        for h_i in range(self.heads):
            a0, a1, _, _ = self._MULTS[idx]
            h2 = ((t0 * a0) ^ (t1 * a1)).remainder(self.primes[idx])
            parts.append(self.tables[idx](h2).to(dtype) * m1)
            idx += 1
        for h_i in range(self.heads):
            a0, a1, a2, _ = self._MULTS[idx]
            h3 = ((t0 * a0) ^ (t1 * a1) ^ (t2 * a2)).remainder(self.primes[idx])
            parts.append(self.tables[idx](h3).to(dtype) * m2)
            idx += 1
        if self.use_4gram:
            for h_i in range(self.heads):
                a0, a1, a2, a3 = self._MULTS[idx]
                h4 = ((t0 * a0) ^ (t1 * a1) ^ (t2 * a2) ^ (t3 * a3)).remainder(self.primes[idx])
                parts.append(self.tables[idx](h4).to(dtype) * m3)
                idx += 1

        cat = torch.cat(parts, dim=-1)
        w_proj = self.ngram_proj.weight if self.ngram_proj.weight.dtype == dtype else self.ngram_proj.weight.to(dtype)
        proj = F.linear(cat, w_proj)
        return unweighted_rms_norm_f32(proj, eps)


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        fe = max(1, int(c.get("full_attn_every", 6)))
        fo = int(c.get("full_attn_offset", 3))
        self.is_sliding = ((layer_idx - fo) % fe != 0)
        self.is_loop_layer = (c["loop_num_passes"] > 1) and (c["loop_start"] <= layer_idx < c["loop_end"])
        ar_blk = max(1, int(c["n_layers_per_attn_res_block"]))
        self.is_block_boundary = (layer_idx % ar_blk == 0)
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = 2.0 * math.sqrt(hd) if hd != 64 else c["qk_l2_clip_threshold"]
        self.rel_clip = 2.0 * math.sqrt(d_rel) if d_rel != 16 else c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]
        self.use_sublayer_scale = bool(c.get("sublayer_scale", False))
        self.use_canon_d = bool(c.get("use_canon_d", False))
        hydra_mode = str(c.get("hydra_mode", "none"))
        has_pre_l0_hydra = hydra_mode in ("msar", "hash", "msar_b12")
        n_ar_bounds = (int(c["layers"]) + ar_blk - 1) // ar_blk
        msar_l0_only = bool(c.get("msar_l0_only", n_ar_bounds > 4))
        self.use_boundary_msar = (
            self.is_block_boundary
            and (hydra_mode in ("msar12", "msar_b12"))
            and (not msar_l0_only or layer_idx == 0)
        )

        if layer_idx > 0 or has_pre_l0_hydra:
            if self.is_sliding:
                self.attn_res_query = nn.Parameter(torch.zeros(D))
            else:
                self.attn_res_query = nn.Parameter(torch.zeros(3, 1, D))
        else:
            self.register_parameter("attn_res_query", None)
        self.mlp_res_query = nn.Parameter(torch.zeros(D))
        self.ar_reset_boundary = bool(c.get("ar_reset_boundary", True))
        if self.use_boundary_msar:
            w12 = torch.zeros(12, 1, D)
            for r in range(1, 12):
                w12[r].fill_(0.5 ** r)
            self.msar_w12 = nn.Parameter(w12)
        else:
            self.register_parameter("msar_w12", None)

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
        f_near = int(c.get("fourier_near_ext", 0))
        f_nfreq = int(c.get("fourier_nfreq", 0))
        self.use_fourier_rel = (
            inkling_fourier_attn is not None
            and f_near >= 64
            and (f_near % 64 == 0)
            and f_near < rel_ext
            and f_nfreq > 0
        )
        self.fourier_near_ext = f_near if self.use_fourier_rel else 0
        self.fourier_nfreq = f_nfreq if self.use_fourier_rel else 0
        self.rel_proj = nn.Linear(
            d_rel, (f_near + f_nfreq) if self.use_fourier_rel else rel_ext, bias=False
        )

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
        if self.use_canon_d:
            self.gate_sconv = nn.Parameter(torch.zeros(sconv, 1, I))
            self.up_sconv = nn.Parameter(torch.zeros(sconv, 1, I))
        else:
            self.register_parameter("gate_sconv", None)
            self.register_parameter("up_sconv", None)

        lexmix_every = max(1, int(c.get("lexmix_every", 3)))
        lex_hit = ((layer_idx - fo) % lexmix_every == 0)
        if int(c["layers"]) > 1 and (fo % lexmix_every == 0):
            if layer_idx == 0:
                lex_hit = False
            elif layer_idx == int(c["layers"]) - 1:
                lex_hit = True
        self.use_blexmix = bool(c.get("use_blexmix_v", False)) and lex_hit
        self.lexmix_gd = min(int(c.get("lexmix_gate_dim", 32)), D)
        self.lexmix_gate_bias = float(c.get("lexmix_gate_bias", -1.5))
        if self.use_blexmix:
            self.ve_proj = nn.Linear(D, KV * hd, bias=False)
            self.ve_gate_1d = nn.Parameter(torch.zeros(KV * self.lexmix_gd))
            self.ve_bias_1d = nn.Parameter(torch.full((KV,), self.lexmix_gate_bias))
        else:
            self.ve_proj = None
            self.register_parameter("ve_gate_1d", None)
            self.register_parameter("ve_bias_1d", None)

        ve_layers = _parse_layer_list(c.get("ve_layers", ""), int(c["layers"]))
        self.use_tok_ve = (layer_idx in ve_layers)
        self.ve_gate_bias_init = float(c.get("ve_gate_bias", -1.5))
        if self.use_tok_ve:
            self.tok_ve_gate = nn.Linear(D, KV, bias=False)
            self.tok_ve_gate.weight._force_adam = True
            self.tok_ve_gate_bias = nn.Parameter(torch.full((KV,), self.ve_gate_bias_init))
        else:
            self.tok_ve_gate = None
            self.register_parameter("tok_ve_gate_bias", None)

        self.pack_proj = bool(c.get("pack_proj", True))
        self._w_slide_pack_eval = None
        self._kv_sconv_pair_eval = None
        self._w_full_qrs_eval = None
        self._w_gu_pack_eval = None
        self._gu_sconv_pair_eval = None

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def clear_eval_packs_(self):
        self._w_slide_pack_eval = None
        self._kv_sconv_pair_eval = None
        self._w_full_qrs_eval = None
        self._w_gu_pack_eval = None
        self._gu_sconv_pair_eval = None

    @torch.no_grad()
    def build_eval_packs_(self, dt: torch.dtype):
        self.clear_eval_packs_()
        if not self.pack_proj:
            return
        if self.is_sliding:
            self._w_slide_pack_eval = torch.cat(
                (
                    self.q_proj.weight.to(dt),
                    self.k_proj.weight.to(dt),
                    self.v_proj.weight.to(dt),
                    self.sink_proj.weight.to(dt),
                    self.rel_linear.weight.to(dt),
                ),
                dim=0,
            ).contiguous()
            self._kv_sconv_pair_eval = torch.cat((self.k_sconv, self.v_sconv), dim=-1).contiguous()
        else:
            self._w_full_qrs_eval = torch.cat(
                (self.q_proj.weight.to(dt), self.sink_proj.weight.to(dt), self.rel_linear.weight.to(dt)),
                dim=0,
            ).contiguous()
        self._w_gu_pack_eval = torch.cat((self.gate_proj.weight.to(dt), self.up_proj.weight.to(dt)), dim=0).contiguous()
        if self.gate_sconv is not None and self.up_sconv is not None:
            self._gu_sconv_pair_eval = torch.cat((self.gate_sconv, self.up_sconv), dim=-1).contiguous()

    def run_attn(self, q, k, v, rel_states, sinks, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl, f_b_iso, f_omega, f_gamma = meta
        if self.use_fourier_rel and f_b_iso is not None:
            if _HAS_TRITON and q.is_cuda:
                return inkling_fourier_attn.inkling_fourier_attn(
                    q, k, v, rel_states, self.rel_proj.weight, f_b_iso, f_omega, f_gamma, sinks,
                    doc_start, doc_end, self.is_sliding, self.window,
                    self.fourier_near_ext, self.fourier_nfreq,
                )
            p_eff = inkling_fourier_attn.expand_fourier_rel_proj(
                self.rel_proj.weight, f_b_iso, self.fourier_near_ext
            )
            return inkling_attn_ref(
                q, k, v, rel_states, p_eff, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
            )
        if _HAS_TRITON and q.is_cuda:
            return _InklingTritonAttn.apply(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                bounds_sl if self.is_sliding else bounds_fl,
            )
        return inkling_attn_ref(
            q, k, v, rel_states, self.rel_proj.weight, sinks,
            cu_seqlens, self.is_sliding, self.window, self.rel_ext,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list,
        messages,
        meta,
        ve_slice=None,
        ve_gate=None,
        x0: torch.Tensor = None,
    ):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sl, bounds_fl, f_b_iso, f_omega, f_gamma = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states
        use_eval_pack = (not self.training) and (not torch.is_grad_enabled())
        wve = self.ve_proj.weight if self.ve_proj is not None else None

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
            q, k, v, rel_states, sinks = _SLIDE_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv,
                self.v_proj.weight, self.v_sconv,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                self.pack_proj,
                self._w_slide_pack_eval if use_eval_pack else None,
                self._kv_sconv_pair_eval if use_eval_pack else None,
                x0, wve, self.ve_gate_1d, self.ve_bias_1d, self.lexmix_gd,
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
                self.pack_proj,
                self._w_full_qrs_eval if use_eval_pack else None,
                x0, wve, self.ve_gate_1d, self.ve_bias_1d, self.lexmix_gd,
            )

        if ve_slice is not None:
            if self.tok_ve_gate is not None:
                g_ve = (
                    2.0 * torch.sigmoid(
                        F.linear(q_in, self.tok_ve_gate.weight.to(dtype)).float()
                        + self.tok_ve_gate_bias.float()
                    )
                ).unsqueeze(-1)
                v = (v.float() + g_ve * ve_slice.float().view(-1, self.KV, self.hd)).to(dtype)
            elif ve_gate is not None:
                g_ve = torch.tanh(F.linear(q_in, ve_gate.weight.to(dtype)).float()).unsqueeze(-1)
                v = (v.float() + g_ve * ve_slice.float().view(-1, self.KV, self.hd)).to(dtype)

        attn_out = self.run_attn(q, k, v, rel_states, sinks, meta)

        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3, self.post_attn_scale,
        )
        if self.is_block_boundary:
            normed_br = unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
            if self.msar_w12 is not None:
                u_msar = inkling_msar12.unit_msar_12tap(normed_br, self.msar_w12, doc_start)
                normed_br_msar = unweighted_rms_norm_f32(u_msar, self.eps).to(dtype)
                mlp_blocks = [*normed_blocks, normed_br, normed_br_msar]
            else:
                normed_br_msar = None
                mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32 if self.ar_reset_boundary else (block_residual.float() + a_f32)
        else:
            normed_br = None
            normed_br_msar = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
        if messages is not None:
            m_in = self.mlp_msg_gate(m_in, messages[3])
        m_f32 = _MLP_POST(
            m_in, self.post_attention_layernorm,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
            self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
            self.post_mlp_scale, self.gate_sconv, self.up_sconv,
            self.pack_proj,
            self._w_gu_pack_eval if use_eval_pack else None,
            self._gu_sconv_pair_eval if use_eval_pack else None,
            doc_start,
        )
        return (residual + m_f32).to(dtype), normed_br, normed_br_msar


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
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        if self.c["loop_num_passes"] > 1 and num_loop > 0:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)
        self.head_mode = str(self.c.get("head_mode", "linear")).strip().lower()
        self.register_buffer(
            "softcap_scale",
            torch.tensor(default_softcap_scale(self.head_mode), dtype=torch.float32),
        )
        self.register_buffer("head_bias", torch.zeros(self.c["vocab"], dtype=torch.float32))
        self._head_bias_active = False

        f_near = int(self.c.get("fourier_near_ext", 0))
        f_nfreq = int(self.c.get("fourier_nfreq", 0))
        rel_ext = int(self.c["rel_extent"])
        self.use_fourier_attn = (
            inkling_fourier_attn is not None
            and f_near >= 64
            and (f_near % 64 == 0)
            and f_near < rel_ext
            and f_nfreq > 0
        )
        if self.use_fourier_attn:
            b_iso, omega_f, gamma_f = inkling_fourier_attn.build_isonorm_fourier_basis(
                rel_ext, f_near, f_nfreq, device="cpu"
            )
            tgt_dev = self.embed.weight.device
            self.register_buffer("fourier_b_iso", b_iso.to(tgt_dev))
            self.register_buffer("fourier_omega_f", omega_f.to(tgt_dev))
            self.register_buffer("fourier_gamma_f", gamma_f.to(tgt_dev))
        else:
            self.register_buffer("fourier_b_iso", None, persistent=False)
            self.register_buffer("fourier_omega_f", None, persistent=False)
            self.register_buffer("fourier_gamma_f", None, persistent=False)

        self.hydra_mode = str(self.c.get("hydra_mode", "none"))
        self.hydra_unit_rms = bool(self.c.get("hydra_unit_rms", True))
        if self.hydra_mode in ("msar", "msar_b12"):
            self.hydra_mem = CompositionalHydraMSARMemory(D)
        elif self.hydra_mode == "hash":
            self.hydra_mem = PrimeHashedHydraMemory(
                self.c["vocab"],
                D,
                rows=int(self.c.get("hydra_rows", 8192)),
                head_dim=int(self.c.get("hydra_head_dim", 64)),
            )
        else:
            self.hydra_mem = None
        if self.hydra_mem is not None and not self.hydra_unit_rms:
            self.hydra_key_bias = nn.Parameter(torch.tensor([-2.5]))
        else:
            self.register_parameter("hydra_key_bias", None)

        self.use_hydra_out = bool(self.c.get("use_hydra_out", False))
        if self.use_hydra_out:
            self.hydra_out = CRTK4HydraOut234Memory(
                D,
                rows=int(self.c.get("hydra_out_rows", 32768)),
                heads=int(self.c.get("hydra_out_heads", 4)),
                subdim=int(self.c.get("hydra_out_subdim", 24)),
                use_4gram=bool(self.c.get("hydra_out_4gram", True)),
            )
            self.hydra_out_gate = nn.Parameter(
                torch.full((D,), float(self.c.get("hydra_out_gate_init", 0.25)))
            )
        else:
            self.hydra_out = None
            self.register_parameter("hydra_out_gate", None)

        self.holo_mode = str(self.c.get("holo_mode", "none")).strip().lower()
        if self.holo_mode == "holo4":
            self.holo_projs = nn.ModuleList([nn.Linear(D, D, bias=False) for _ in range(4)])
            self.holo_gate = nn.Parameter(torch.zeros(D))
        elif self.holo_mode == "holo2":
            self.holo_projs = nn.ModuleList([nn.Linear(D, D, bias=False) for _ in range(2)])
            self.holo_gate = nn.Parameter(torch.zeros(D))
        else:
            self.holo_projs = None
            self.register_parameter("holo_gate", None)
        self._eval_holo_cat = None

        self.use_smear = bool(self.c.get("use_smear", False))
        if self.use_smear:
            self.smear_lambda = nn.Parameter(torch.zeros(1))
            self.smear_w = nn.Parameter(torch.zeros(D))
            self.smear_b = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("smear_lambda", None)
            self.register_parameter("smear_w", None)
            self.register_parameter("smear_b", None)

        self.use_dense_ve = bool(self.c.get("use_dense_ve", False))
        if self.use_dense_ve:
            self.ve_proj = nn.Linear(D, self.c["layers"] * self.c["kv_heads"] * self.c["head_dim"], bias=False)
            self.ve_gates = nn.ModuleList(
                [nn.Linear(D, self.c["kv_heads"], bias=False) for _ in range(self.c["layers"])]
            )
        else:
            self.ve_proj = None
            self.ve_gates = None
        self.ve_layer_tuple = _parse_layer_list(self.c.get("ve_layers", ""), int(self.c["layers"]))
        if self.ve_layer_tuple:
            ve_dim = int(self.c["kv_heads"]) * int(self.c["head_dim"])
            self.tok_ve_embeds = nn.ModuleDict(
                {str(li): nn.Embedding(int(self.c["vocab"]), ve_dim) for li in self.ve_layer_tuple}
            )
        else:
            self.tok_ve_embeds = None
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))
        self._ws_dirty = True

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self._eval_holo_cat = None
            for blk in self.layers:
                blk.clear_eval_packs_()
        return self

    def _refresh_head_bias_flag(self):
        hb = self.head_bias
        if hb is None or hb.numel() == 0 or hb.is_meta:
            self._head_bias_active = False
        else:
            self._head_bias_active = bool(hb.detach().ne(0).any().item())

    @torch.no_grad()
    def set_head_bias(self, bias_1d):
        if bias_1d is None:
            self.head_bias.zero_()
            self._head_bias_active = False
        else:
            self.head_bias.copy_(bias_1d.to(device=self.head_bias.device, dtype=torch.float32))
            self._refresh_head_bias_flag()
        self._ws_dirty = True

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        sd_dev = next(iter(state_dict.values())).device if state_dict else "cpu"
        state_dict = dict(state_dict)
        if "head_bias" not in state_dict and self.head_bias is not None:
            state_dict["head_bias"] = torch.zeros(
                self.c["vocab"], dtype=torch.float32, device=sd_dev
            )
        if "softcap_scale" not in state_dict and self.softcap_scale is not None:
            state_dict["softcap_scale"] = torch.tensor(
                default_softcap_scale(self.head_mode), dtype=torch.float32, device=sd_dev
            )
        if self.use_fourier_attn and "fourier_b_iso" not in state_dict:
            b_iso, omega_f, gamma_f = inkling_fourier_attn.build_isonorm_fourier_basis(
                int(self.c["rel_extent"]),
                int(self.c["fourier_near_ext"]),
                int(self.c["fourier_nfreq"]),
                device="cpu",
            )
            state_dict["fourier_b_iso"] = b_iso.to(sd_dev)
            state_dict["fourier_omega_f"] = omega_f.to(sd_dev)
            state_dict["fourier_gamma_f"] = gamma_f.to(sd_dev)
        res = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self._eval_holo_cat = None
        for blk in self.layers:
            blk.clear_eval_packs_()
        self._refresh_head_bias_flag()
        self._ws_dirty = True
        return res

    @torch.no_grad()
    def precast_eval_bf16_(self):
        """Convert BF16-projected 2D weights and packed projections once at CUDA eval load (`0.0` logit diff)."""
        if self.embed.weight.device.type != "cuda":
            return self
        dt = torch.bfloat16
        self.lm_head.weight.data = self.lm_head.weight.data.to(dt)
        if self.hydra_mem is not None:
            if hasattr(self.hydra_mem, "w_msar"):
                self.hydra_mem.w_msar.weight.data = self.hydra_mem.w_msar.weight.data.to(dt)
            if hasattr(self.hydra_mem, "proj"):
                self.hydra_mem.proj.weight.data = self.hydra_mem.proj.weight.data.to(dt)
        if self.hydra_out is not None:
            self.hydra_out.ngram_proj.weight.data = self.hydra_out.ngram_proj.weight.data.to(dt)
            for tb in self.hydra_out.tables:
                tb.weight.data = tb.weight.data.to(dt)
        if self.holo_projs is not None:
            for hm in self.holo_projs:
                hm.weight.data = hm.weight.data.to(dt)
            self._eval_holo_cat = torch.cat([hm.weight.detach().to(dt) for hm in self.holo_projs], dim=1).contiguous()
        if self.ve_proj is not None:
            self.ve_proj.weight.data = self.ve_proj.weight.data.to(dt)
            for vg in self.ve_gates:
                vg.weight.data = vg.weight.data.to(dt)
        for blk in self.layers:
            for attr in (
                "q_proj", "k_proj", "v_proj", "o_gate_proj", "o_proj",
                "sink_proj", "rel_linear", "k_sconv_proj", "v_sconv_proj",
                "gate_proj", "up_proj", "down_proj", "ve_proj",
            ):
                mod = getattr(blk, attr, None)
                if mod is not None and min(mod.weight.shape) > 16:
                    mod.weight.data = mod.weight.data.to(dt)
            blk.build_eval_packs_(dt)
        return self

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
        down_r_scale = float(self.c.get("mlp_down_radius_scale", 1.0))
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        if bool(self.c.get("indep_head", True)):
            g_head = torch.Generator(device=self.lm_head.weight.device).manual_seed(seed + 10007)
            z_h = torch.empty(self.lm_head.weight.shape, device=self.lm_head.weight.device)
            nn.init.trunc_normal_(z_h, 0.0, 1.0, -3.0, 3.0, generator=g_head)
            self.lm_head.weight.copy_(z_h / math.sqrt(D))
        else:
            self.lm_head.weight.copy_(z / math.sqrt(D))
        self.softcap_scale.fill_(default_softcap_scale(self.head_mode))
        self.head_bias.zero_()
        self._head_bias_active = False
        if self.use_fourier_attn:
            b_iso, omega_f, gamma_f = inkling_fourier_attn.build_isonorm_fourier_basis(
                int(self.c["rel_extent"]),
                int(self.c["fourier_near_ext"]),
                int(self.c["fourier_nfreq"]),
                device="cpu",
            )
            tgt_dev = self.embed.weight.device
            self.fourier_b_iso.copy_(b_iso.to(tgt_dev))
            self.fourier_omega_f.copy_(omega_f.to(tgt_dev))
            self.fourier_gamma_f.copy_(gamma_f.to(tgt_dev))

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()
        if self.use_smear:
            self.smear_lambda.zero_()
            self.smear_w.zero_()
            self.smear_b.zero_()

        for blk in self.layers:
            blk.clear_eval_packs_()
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if down_r_scale != 1.0:
                blk.down_proj.weight.mul_(down_r_scale)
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
            if blk.use_canon_d:
                blk.gate_sconv.zero_()
                blk.up_sconv.zero_()
            if blk.msar_w12 is not None:
                blk.msar_w12.zero_()
                for r in range(1, blk.msar_w12.shape[0]):
                    blk.msar_w12[r].fill_(0.5 ** r)
            if blk.use_sublayer_scale:
                blk.post_attn_scale.fill_(a_scale_init)
                blk.post_mlp_scale.fill_(m_scale_init)
            if blk.use_blexmix:
                blk.ve_gate_1d.zero_()
                blk.ve_bias_1d.fill_(blk.lexmix_gate_bias)
            if blk.use_tok_ve:
                blk.tok_ve_gate.weight.zero_()
                blk.tok_ve_gate_bias.fill_(blk.ve_gate_bias_init)
        g_ext = torch.Generator(device=self.embed.weight.device).manual_seed(seed + 7919)
        if self.hydra_mem is not None:
            self.hydra_mem.reset_parameters(g_ext)
            if self.hydra_key_bias is not None:
                self.hydra_key_bias.fill_(-2.5)
        if self.hydra_out is not None:
            g_ho = torch.Generator(device=self.embed.weight.device).manual_seed(seed + 19387)
            self.hydra_out.reset_parameters(g_ho)
            self.hydra_out_gate.fill_(float(self.c.get("hydra_out_gate_init", 0.25)))
        if self.holo_projs is not None:
            self.holo_gate.zero_()
            n_h = max(1, len(self.holo_projs))
            for hk, hm in enumerate(self.holo_projs):
                g_h = torch.Generator(device=self.embed.weight.device).manual_seed(seed + 9091 + hk)
                ht = torch.empty(hm.weight.shape, device=self.embed.weight.device)
                nn.init.trunc_normal_(ht, 0.0, 1.0, -3.0, 3.0, generator=g_h)
                hm.weight.copy_(ht / math.sqrt(float(n_h) * hm.weight.shape[1]))
            self._eval_holo_cat = None
        if self.use_dense_ve:
            self.ve_proj.weight.normal_(0.0, D ** -0.5, generator=g_ext)
            for vg in self.ve_gates:
                vg.weight.zero_()
        if self.tok_ve_embeds is not None:
            for emb_ve in self.tok_ve_embeds.values():
                emb_ve.weight.zero_()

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
        act_dt = torch.bfloat16 if ids.is_cuda else torch.float32
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, ids.numel(), self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        if _HAS_TRITON and ids.is_cuda and not self.use_fourier_attn:
            bounds_sl, bounds_fl = inkling_attn_fused.precompute_attn_bounds(
                doc_start, doc_end, ids.numel(), self.c["sliding_window_size"], torch.is_grad_enabled(),
                rel_ext=self.c["rel_extent"], dtype=act_dt, hd=self.c["head_dim"],
            )
        else:
            bounds_sl, bounds_fl = None, None
        meta = (
            doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens,
            bounds_sl, bounds_fl,
            self.fourier_b_iso, self.fourier_omega_f, self.fourier_gamma_f,
        )

        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
            x_emb = self.embed(ids)
        if self.use_smear and x_emb.shape[0] > 1:
            ef = x_emb.float()
            prev_e = F.pad(ef[:-1] * same1, (0, 0, 1, 0))
            gate = torch.sigmoid((ef * self.smear_w.float()).sum(dim=-1, keepdim=True) + self.smear_b.float())
            x_emb = (ef + self.smear_lambda.float() * gate * prev_e).to(x_emb.dtype)
        if self.training and self.emb_drop_p > 0.0:
            x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)
        hidden_states = rms_norm(x_emb, self.embed_norm, eps).to(act_dt)
        hp = None
        if self.holo_projs is not None and inkling_holo_ema is not None:
            D_cur = hidden_states.shape[-1]
            hb_full = inkling_holo_ema.holo_ema_bank(hidden_states, doc_start, doc_end, cu_seqlens)
            hb = hb_full[:, 2 * D_cur : 4 * D_cur].contiguous() if len(self.holo_projs) == 2 else hb_full
            in_dt = hb.dtype
            if (
                (not self.training)
                and (not torch.is_grad_enabled())
                and (self._eval_holo_cat is not None)
                and (self._eval_holo_cat.dtype == in_dt)
            ):
                w_holo = self._eval_holo_cat
            else:
                w_holo = torch.cat(
                    [hm.weight if hm.weight.dtype == in_dt else hm.weight.to(in_dt) for hm in self.holo_projs],
                    dim=1,
                )
            hp = F.linear(hb, w_holo).float()
            hidden_states = (hidden_states.float() + self.holo_gate.float() * hp).to(act_dt)
        x0 = hidden_states
        normed_blocks: list = []
        if self.hydra_mem is not None:
            if self.hydra_mode in ("msar", "msar_b12"):
                mem = self.hydra_mem(x_emb, doc_start, eps)
            else:
                mem = self.hydra_mem(ids, doc_start, act_dt, eps)
            u_mem = unweighted_rms_norm_f32(mem, eps)
            if self.hydra_key_bias is not None:
                u_mem = torch.sigmoid(self.hydra_key_bias.float()) * u_mem
            if hp is not None:
                u_hp = unweighted_rms_norm_f32(hp, eps)
                normed_blocks.append(unweighted_rms_norm_f32(u_mem + u_hp, eps).to(act_dt))
            else:
                normed_blocks.append(u_mem.to(act_dt))
        elif hp is not None:
            normed_blocks.append(unweighted_rms_norm_f32(hp, eps).to(act_dt))

        ve_slices = self.ve_proj(hidden_states).chunk(self.c["layers"], dim=-1) if self.use_dense_ve else None
        tok_ve_Cache = (
            {li: self.tok_ve_embeds[str(li)](ids) for li in self.ve_layer_tuple}
            if self.tok_ve_embeds is not None
            else None
        )
        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]

        def _get_ve(li: int):
            if tok_ve_Cache is not None and li in tok_ve_Cache:
                return tok_ve_Cache[li], None
            if ve_slices is not None:
                return ve_slices[li], self.ve_gates[li]
            return None, None

        for li in range(loop_start):
            blk = self.layers[li]
            ve_s, ve_g = _get_ve(li)
            new_h, nbr, nbr_msar = blk(hidden_states, normed_blocks, None, meta, ve_s, ve_g, x0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr] if nbr_msar is None else [*normed_blocks, nbr, nbr_msar]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)
        use_ckpt = torch.is_grad_enabled() and self.c.get("checkpoint_loop", True)

        for li in range(loop_start, loop_end):
            blk = self.layers[li]
            ve_s, ve_g = _get_ve(li)
            if use_ckpt:
                new_h, nbr, nbr_msar = grad_ckpt(
                    blk, hidden_states, normed_blocks, None, meta, ve_s, ve_g, x0, use_reentrant=False,
                )
            else:
                new_h, nbr, nbr_msar = blk(hidden_states, normed_blocks, None, meta, ve_s, ve_g, x0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr] if nbr_msar is None else [*normed_blocks, nbr, nbr_msar]
            hidden_states = new_h

        _loop_start_entries = (
            2 if (loop_start < self.c["layers"] and self.layers[loop_start].msar_w12 is not None) else 1
        )
        for _ in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + _loop_start_entries:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
            for rel_li, li in enumerate(range(loop_start, loop_end)):
                blk = self.layers[li]
                msgs_i = all_msgs[rel_li].unbind(0)
                ve_s, ve_g = _get_ve(li)
                if use_ckpt:
                    new_h, nbr, nbr_msar = grad_ckpt(
                        blk, hidden_states, normed_blocks, msgs_i, meta, ve_s, ve_g, x0, use_reentrant=False,
                    )
                else:
                    new_h, nbr, nbr_msar = blk(hidden_states, normed_blocks, msgs_i, meta, ve_s, ve_g, x0)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr] if nbr_msar is None else [*normed_blocks, nbr, nbr_msar]
                hidden_states = new_h

        for li in range(loop_end, self.c["layers"]):
            blk = self.layers[li]
            ve_s, ve_g = _get_ve(li)
            new_h, nbr, nbr_msar = blk(hidden_states, normed_blocks, None, meta, ve_s, ve_g, x0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr] if nbr_msar is None else [*normed_blocks, nbr, nbr_msar]
            hidden_states = new_h

        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        h_out = rms_norm_f32(final_h, self.norm, eps)
        if self.hydra_out is not None:
            h_out = h_out + self.hydra_out(ids, same1, same2, same3, act_dt, eps) * self.hydra_out_gate.float()
        return h_out.to(act_dt)

    def forward(self, ids: torch.Tensor, num_passes=None):
        B, T = ids.shape
        cu, mx = doc_boundaries(ids, eos_id=int(self.c.get("eos_id", EOS_ID)))
        h = self.hidden(ids.reshape(-1), cu, mx, num_passes=num_passes)
        W = self.lm_head.weight
        if self.head_surface_rows is not None and self.head_surface_rows.numel() > 0:
            W = LEX.compose_vocab(W, self.head_surface_rows)
        raw = F.linear(h, W.to(h.dtype)).float()
        b = self.head_bias.float() if (self._head_bias_active and self.head_bias is not None) else None
        lg = apply_head_softcap_f32(raw, self.head_mode, float(self.softcap_scale.item()), b)
        return lg.view(B, T, -1)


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
        self.bos_id = int(model.c.get("bos_id", BOS_ID)) if bool(model.c.get("eval_bos_cont", False)) else None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.num_passes = num_passes
        self._is_custom = isinstance(tok, CopyTikTok)
        self._head_casts = [None] * n_m
        self._bias_casts = [None] * n_m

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

    def _get_head_bias_f32(self, m_idx: int):
        mdl = self.models[m_idx]
        if not getattr(mdl, "_head_bias_active", False):
            return None
        hb = mdl.head_bias
        if hb is None or hb.numel() == 0:
            return None
        key = (int(hb.data_ptr()), int(hb._version), self.device)
        cached = self._bias_casts[m_idx]
        if cached is not None and cached[0] == key:
            return cached[1]
        b = hb.to(device=self.device, dtype=torch.float32).contiguous()
        self._bias_casts[m_idx] = (key, b)
        return b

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
        b = self._get_head_bias_f32(m_idx)
        hmode = getattr(mdl, "head_mode", "linear")
        sc_scale = float(mdl.softcap_scale.item()) if getattr(mdl, "softcap_scale", None) is not None else 1.0
        N = int(ids_1d.numel())
        V = int(W.shape[0])
        out = torch.empty((N, V), dtype=torch.float32, device=self.device)
        inv_t = 1.0 / max(1e-6, float(self.ens_temps[m_idx]))
        for i in range(0, N, 4096):
            raw = F.linear(h[i : i + 4096], W).float()
            lg = apply_head_softcap_f32(raw, hmode, sc_scale, b)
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
            b = self._get_head_bias_f32(0)
            hmode = getattr(self.model, "head_mode", "linear")
            sc_scale = (
                float(self.model.softcap_scale.item())
                if getattr(self.model, "softcap_scale", None) is not None
                else 1.0
            )
            V = int(W.shape[0])
            out = torch.empty((B * T, V), dtype=torch.float32, device=self.device)
            for i in range(0, B * T, 4096):
                raw = F.linear(h[i : i + 4096], W).float()
                out[i : i + 4096] = apply_head_softcap_f32(raw, hmode, sc_scale, b)
            return out.view(B, T, V)

        V = int(self.model.lm_head.weight.shape[0])
        out_all = torch.empty((B, T, V), dtype=torch.float32, device=self.device)
        for b_i in range(B):
            acc = None
            for m_idx in range(len(self.models)):
                w_m = float(self.ens_weights[m_idx])
                if w_m <= 0.0:
                    continue
                lp = F.log_softmax(self._run_one_seq(m_idx, ids[b_i]), dim=-1) + math.log(w_m)
                acc = lp if acc is None else torch.logaddexp(acc, lp)
            out_all[b_i] = acc
        return out_all


def load(out_dir: str, device, num_passes=None):
    dev = torch.device(device)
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
    if ens_cfg and len(ens_cfg.get("members", [])) >= 2:
        models_loaded = []
        for mem in ens_cfg["members"]:
            with torch.device("meta"):
                m_i = Inkling2Mini(mem["model"])
            sd_i = torch.load(os.path.join(out_dir, mem["weights_file"]), map_location=dev, weights_only=True)
            m_i.load_state_dict(sd_i, strict=True, assign=True)
            m_i.eval()
            if dev.type == "cuda":
                m_i.precast_eval_bf16_()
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
    if dev.type == "cuda":
        model.precast_eval_bf16_()
    return _M(model, tok, dev, int(cfg["model"]["seq_len"]), num_passes=num_passes)
