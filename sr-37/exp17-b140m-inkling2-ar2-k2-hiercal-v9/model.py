"""Pure-Static Unlooped Wide-12L Inkling 2 Mini (`D=1536, H=24/KV=4, hd=64, inter=4608`, `12` layers x `1` pass) + Group D SM90 Stack + `CopyTikTok` + `DualSurface`.

Group A (`sr-06/exp03-a60m-inkling2-wide12-unloop`, zero-overlap de-confliction per `KERNELS.md` line 64):
  - Unlooped `Wide-12L x D=1536` `Inkling 2 Mini` (`/opt/start/arch/inkling_2_mini`, Apache-2.0):
      * 12 physical layers x 1 pass (`loop_num_passes=1`, `checkpoint_loop=False`, dead `MessageGate` + `message_queries` omitted).
      * Hybrid 5:1 sliding/full causal attention: layers 5 and 11 run full 32K document-masked causal attention (2 visits);
        the other 10 layers run 1,024-token sliding-window causal attention (10 visits).
      * `6:1` GQA (`H=24, KV=4, hd=64, H*hd = 1,536 = D`, keeping `kv_dim=256` identical to `D=1024`), learned Q scale + L2 clip
        (`2*sqrt(hd)`), `<eos>`-isolated 4-tap causal short conv (static on sliding K/V, dynamic + static on full K/V),
        input-conditioned relative lag bias (`d_rel=16`, `rel_extent=1,024`, no RoPE), per-token attention sink, sigmoid output gate,
        post-attn & post-MLP static short convs, Block Attention Residuals, and softcapped SwiGLU FFN (`inter=4,608`, `366.6M` trunk / `467.3M` total).
  - Group D Verified SM90 Kernel Stack:
      1. `inkling_split_band_attn` (`sr-48` + `sr-72`): rolled-GQA SM90 Triton RelLag-1024 + sinks (`FWD_TILE=(64,64,8,2)`,
         `BWD_TILE=(32,64,8,2)`) on sliding layers and near-band `<1024` + Hopper `aten._flash_attention` far-band `>=1024` LSE merge on Full-32K `L5, L11`.
      2. `inkling_attnres` (`sr-71`): fused Triton `block_attn_res`.
      3. `inkling_sconv` (`sr-71`): opaque `custom_op` dynamic short-conv avoiding Inductor V-RMSNorm backward token-reduction fusion.
      4. `inkling_static_sconv` (`sr-54`): opaque `custom_op` SM90 Triton 4-tap static short-conv (`44` fwd + `44` bwd calls/step, `0` spill).
  - `#33e57c7` Initialization (`sr-06` / `sr-51`): independent `embed` and `lm_head` draws with `1/sqrt(D)` scale on both.
  - Pure-Static Compile-Away Stack: `CopyTikTok` (`SystemBodyMacro` + `short_decode`), `DualSurface` (`InSurface` + `SurfHead`),
    and `BurstClamp-Affine` `effective_bias()`, folding bit-exactly (`diff = 0.0`) into standard `embed.weight` and `lm_head` before save.
"""
import base64
import json
import math
import os
import re
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_ckpt

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import lexical as LEX
from short_decode import decode as _short_decode
import inkling_sconv as _inkling_sconv
import inkling_static_sconv as _inkling_static_sconv
import inkling_attnres_v2 as _ar2
from inkling_holo_ema import holo_ema_bank
from inkling_attn_fourier import inkling_attn_fourier, projected_rel_proj
from inkling_canond_swiglu import canond_swiglu_packed
from inkling_msar12 import unit_msar_12tap

try:
    import triton
    import triton.language as tl
    from inkling_split_band_attn import inkling_split_band_attn
    _HAS_TRITON = True
except ImportError:
    inkling_split_band_attn = None
    _HAS_TRITON = False


def _use_triton_kernels(t: torch.Tensor) -> bool:
    return _HAS_TRITON and (t.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")


BOS_ID, EOS_ID = 128000, 128001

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

_SYS_HEADER = "<|start_header_id|>system<|end_header_id|>"
_BOS_STR = "<|begin_of_text|>"
_EOT_STR = "<|eot_id|>"
SYSTEM_HEADER = _SYS_HEADER
EOT_TOKEN = _EOT_STR

CONFIG = dict(
    arch="inkling_2_mini",
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1536,
    inter=4608,
    layers=12,
    heads=24,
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
    full_attn_every=6,
    swa_period=6,
    full_attn_offset=3,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=3,
    loop_end=9,
    loop_num_passes=1,
    loop_gate_rank=32,
    use_head_bias=True,
    head_bias=True,
    use_id_inv_tau=False,
    use_id_inv_tau_prev=False,
    disp_mode="pos_excess",
    eps=1e-6,
    seq_len=32768,
    checkpoint_loop=False,
    checkpoint_all=False,
    emb_drop=0.0,
    emb_sqrtD=True,
    indep_head=True,
    use_smear=True,
    use_sublayer_scale=True,
    sublayer_scale=True,
    attn_scale_init=2.0,
    mlp_scale_init=0.5,
    softcap_mode="none",
    use_pack_gemm=True,
    use_holo_dual=True,
    use_mlp_canon=False,
    use_msar12=False,
    msar_layers=(),
    use_blexmixv=False,
    blexmixv_gate_dim=32,
    use_full_xsa=False,
    ar_reset_boundary=False,
    fourier_rel_near=64,
    fourier_rel_freqs=32,
    x0_mlp_scale=0.0,
)


# ==============================================================================
# Custom Lossless BPE Tokenizer (CopyTikTok + SystemBodyMacro) & Transducers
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
        system_bodies: dict = None,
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
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        char_len = [-1] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                char_len[idx] = len(b.decode("utf-8"))
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len
        self.char_len_np = np.asarray(char_len, dtype=np.int32)
        self._single_str = tuple(b.decode("utf-8", errors="replace") for b in pb)
        self._eot_id = self.special_tokens.get(_EOT_STR)
        if self.system_bodies and self._eot_id is not None:
            self._sys_hdr_ids = list(self._enc.encode(_SYS_HEADER, allowed_special="all"))
            self._bos_sys_hdr_ids = [self.bos_id] + self._sys_hdr_ids
            self._max_sys_body_chars = max(len(k) for k in self.system_bodies)
        else:
            self._sys_hdr_ids = []
            self._bos_sys_hdr_ids = []
            self._max_sys_body_chars = 0

    def _split_system(self, text: str):
        if not self.system_bodies or self._eot_id is None or not text:
            return (), text
        if text.startswith(_SYS_HEADER):
            b0 = len(_SYS_HEADER)
            pre = self._sys_hdr_ids
        elif text.startswith(_BOS_STR) and text.startswith(_SYS_HEADER, len(_BOS_STR)):
            b0 = len(_BOS_STR) + len(_SYS_HEADER)
            pre = self._bos_sys_hdr_ids
        else:
            return (), text
        eot = text.find(_EOT_STR, b0, b0 + self._max_sys_body_chars + 16)
        if eot <= b0:
            return (), text
        tid = self.system_bodies.get(text[b0:eot])
        if tid is None:
            return (), text
        return pre + [tid, int(self._eot_id)], text[eot + len(_EOT_STR):]

    def encode(self, text: str) -> list:
        prefix, rest = self._split_system(text)
        if not prefix:
            return self._enc.encode(text, allowed_special="all")
        return list(prefix) + (self._enc.encode(rest, allowed_special="all") if rest else [])

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        if not self.system_bodies:
            return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")
        split = [self._split_system(t) for t in texts]
        tails = self._enc.encode_batch(
            [r for _, r in split], num_threads=max(1, int(num_threads)), allowed_special="all"
        )
        return [(list(p) + t) if p else t for (p, _), t in zip(split, tails)]

    decode = _short_decode

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        if s in self.system_bodies:
            return self.system_bodies[s]
        b = s.encode("utf-8")
        return self.mergeable_ranks.get(b)

    def _encode_ids_u32(self, text: str) -> np.ndarray:
        prefix, rest = self._split_system(text)
        enc_np = getattr(self._enc, "encode_to_numpy", None)
        if enc_np is not None:
            try:
                tail = enc_np(rest, allowed_special="all") if rest else np.empty(0, dtype=np.uint32)
                if not prefix:
                    return tail
                p_arr = np.asarray(prefix, dtype=np.uint32)
                return np.concatenate((p_arr, tail)) if tail.shape[0] > 0 else p_arr
            except UnicodeEncodeError:
                pass
        return np.asarray(self.encode(text), dtype=np.uint32)

    def token_offsets(self, text: str):
        if not text:
            return np.zeros((0, 2), dtype=np.int64)
        ids_arr = self._encode_ids_u32(text)
        n = int(ids_arr.shape[0])
        if n == 0:
            return np.zeros((0, 2), dtype=np.int64)
        cl = self.char_len_np[ids_arr]
        out = np.empty((n, 2), dtype=np.int64)
        if int(cl.min()) >= 0:
            np.cumsum(cl, dtype=np.int64, out=out[:, 1])
            out[0, 0] = 0
            if n > 1:
                out[1:, 0] = out[:-1, 1]
            return out
        pb = self.pb
        pos = 0
        buf = b""
        read = 0
        for i, tid in enumerate(ids_arr.tolist()):
            if not buf:
                c = int(cl[i])
                if c >= 0:
                    end = pos + c
                    out[i, 0] = pos
                    out[i, 1] = end
                    pos = end
                    read = i + 1
                    continue
            buf += pb[tid]
            try:
                s = buf.decode("utf-8")
            except UnicodeDecodeError:
                continue
            end = pos + len(s)
            out[read:i + 1, 0] = pos
            out[read:i + 1, 1] = end
            pos = end
            buf = b""
            read = i + 1
        if read < n:
            out[read:n, 0] = pos
            out[read:n, 1] = pos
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
            system_bodies={k: int(v) for k, v in d.get("system_bodies", {}).items()},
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
    """Constructs FST-inspired conjugate & canonicalization tables over `CopyTikTok`:
      - `phi_train[V]` (`int64`): HomoConj-CE auxiliary target (`-1` if none).
      - `bij_lut[V]` (`int64`): strictly 1-to-1 bijective `raw <-> single-escaped` lookup.
      - `canon_lut[V]` (`int64`): canonical surface collapse (`escaped -> raw` AND `cat -n` gutter `-> \n`).
      - `stats` (`dict`): diagnostic counts (`n_bij_pairs`, `n_sec_escape`, `n_gutter_trans`).
    """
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
    """Precompute per-token document bounds, log-position scale, and 3-lag same-document masks without host sync."""
    device = cu_seqlens.device
    idx = torch.arange(n_tokens, device=device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg]
    doc_start._sr48_pack = {}
    doc_start._split_band_pack = doc_start._sr48_pack
    doc_end = cu_seqlens[seg + 1]
    doc_pos = idx - doc_start
    log_scale = 1.0 + alpha * torch.log(((doc_pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if n_tokens > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
    same2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if n_tokens > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
    same3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if n_tokens > 3 else idx.new_zeros((0, 1), dtype=torch.float32)
    return doc_start, doc_end, log_scale, same1, same2, same3


# ==============================================================================
# Causal Short Convolutions (k = 4, <eos>-isolated) & Eager Reference Attention
# ==============================================================================
static_sconv = _inkling_static_sconv.static_sconv
dynamic_sconv = _inkling_sconv.dynamic_sconv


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


def _block_attn_res_dispatch(normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float):
    return _ar2.block_attn_res(normed_blocks, partial, query, eps)


def message_attn_res_all(prev_normed_blocks: list, prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    return _ar2.message_attn_res_all(prev_normed_blocks, prev_hidden, queries, eps)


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


_BLOCK_AR = _block_attn_res_dispatch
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


class _LinearEdge(torch.autograd.Function):
    """Forward-only WGMMA projection pack edge (`sr-53@4b982dfd`): preserves exact BF16 backward fan-in."""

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


def _blend_blexmixv(
    v_raw: torch.Tensor,
    v_in: torch.Tensor,
    x0: torch.Tensor,
    wve: torch.Tensor,
    ve_gate: torch.Tensor,
    ve_bias: torch.Tensor,
    KV: int,
    hd: int,
) -> torch.Tensor:
    N = v_in.shape[0]
    in_dt = v_in.dtype
    g_dim = ve_gate.shape[-1]
    wve_c = wve if wve.dtype == in_dt else wve.to(in_dt)
    ve_raw = F.linear(x0, wve_c)
    sig = torch.sigmoid(F.linear(v_in[:, :g_dim].float(), ve_gate[0].float(), ve_bias.float()))
    v_mix = (
        (2.0 * (1.0 - sig))[..., None] * v_raw.float().view(N, KV, hd)
        + (2.0 * sig)[..., None] * ve_raw.float().view(N, KV, hd)
    )
    return v_mix.reshape(N, KV * hd).to(in_dt)


def _apply_full_xsa(attn_out: torch.Tensor, v: torch.Tensor, H: int, KV: int, hd: int) -> torch.Tensor:
    """Zero-parameter GQA-grouped unit self-value orthogonal projection `y - (y . v_hat) v_hat`."""
    N = attn_out.shape[0]
    gqa = H // KV
    y = attn_out.float().view(N, KV, gqa, hd)
    vn = F.normalize(v.float(), dim=-1).unsqueeze(2)
    proj = (y * vn).sum(dim=-1, keepdim=True) * vn
    return (y - proj).reshape(N, H, hd).to(attn_out.dtype)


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
    use_pack: bool = True,
    x0_ve: torch.Tensor | None = None,
    wve: torch.Tensor | None = None,
    ve_gate: torch.Tensor | None = None,
    ve_bias: torch.Tensor | None = None,
    eval_qkv_cat: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    in_dt = q_in.dtype
    if use_pack and (q_in is k_in) and (q_in is v_in):
        q_raw, k_raw, v_raw, sink_raw, rel_raw = _packed(
            q_in, wq, wk, wv, wsink, wrel, eval_w_cat=eval_qkv_cat
        )
        q = scaled_l2_clip(q_raw.reshape(N, H, hd), q_scale.view(H, hd), qk_clip)
        if wve is not None and x0_ve is not None:
            v_raw = _blend_blexmixv(v_raw, v_in, x0_ve, wve, ve_gate, ve_bias, KV, hd)
        kv_conv = static_sconv(
            torch.cat((k_raw, v_raw), dim=-1),
            torch.cat((k_sconv_w, v_sconv_w), dim=-1),
            same1, same2, same3,
        )
        k_conv, v_conv = kv_conv.split(KV * hd, dim=-1)
        k = l2_clip(k_conv.reshape(N, KV, hd), qk_clip)
        v = unweighted_rms_norm_f32(v_conv.reshape(N, KV, hd), eps).to(in_dt)
        sinks = sink_raw.float()
        rel_states = scaled_l2_clip(rel_raw.reshape(N, H, d_rel), rel_scale.view(H, d_rel), rel_clip)
        return q, k, v, rel_states, sinks

    q_raw = F.linear(q_in, wq if wq.dtype == in_dt else wq.to(in_dt)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk if wk.dtype == in_dt else wk.to(in_dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv if wv.dtype == in_dt else wv.to(in_dt))
    if wve is not None and x0_ve is not None:
        v_raw = _blend_blexmixv(v_raw, v_in, x0_ve, wve, ve_gate, ve_bias, KV, hd)
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(in_dt)

    sinks = F.linear(q_in, wsink if wsink.dtype == in_dt else wsink.to(in_dt)).float()
    rel_raw = F.linear(q_in, wrel if wrel.dtype == in_dt else wrel.to(in_dt)).view(N, H, d_rel)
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
    use_pack: bool = True,
    x0_ve: torch.Tensor | None = None,
    wve: torch.Tensor | None = None,
    ve_gate: torch.Tensor | None = None,
    ve_bias: torch.Tensor | None = None,
    eval_qsr_cat: torch.Tensor | None = None,
):
    N = q_in.shape[0]
    in_dt = q_in.dtype
    ls = log_scale[:, None, None]
    if use_pack:
        q_raw, sink_raw, rel_raw = _packed(q_in, wq, wsink, wrel, eval_w_cat=eval_qsr_cat)
        q = (scaled_l2_clip(q_raw.reshape(N, H, hd), q_scale.view(H, hd), qk_clip).float() * ls).to(in_dt)
        sinks = sink_raw.float()
        rel_states = (scaled_l2_clip(rel_raw.reshape(N, H, d_rel), rel_scale.view(H, d_rel), rel_clip).float() * ls).to(in_dt)
    else:
        q_raw = F.linear(q_in, wq if wq.dtype == in_dt else wq.to(in_dt)).view(N, H, hd)
        q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(in_dt)
        sinks = F.linear(q_in, wsink if wsink.dtype == in_dt else wsink.to(in_dt)).float()
        rel_raw = F.linear(q_in, wrel if wrel.dtype == in_dt else wrel.to(in_dt)).view(N, H, d_rel)
        rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(in_dt)

    k_raw = F.linear(k_in, wk if wk.dtype == in_dt else wk.to(in_dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv if wv.dtype == in_dt else wv.to(in_dt))
    if wve is not None and x0_ve is not None:
        v_raw = _blend_blexmixv(v_raw, v_in, x0_ve, wve, ve_gate, ve_bias, KV, hd)
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(in_dt)
    return q, k, v, rel_states, sinks


def _attn_out_and_sconv(
    attn_out: torch.Tensor,
    q_in: torch.Tensor,
    wo_gate: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    pa_scale: torch.Tensor | None,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
):
    N = q_in.shape[0]
    in_dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate if wo_gate.dtype == in_dt else wo_gate.to(in_dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(in_dt)
    proj = F.linear(gated, wo if wo.dtype == in_dt else wo.to(in_dt))
    s = static_sconv(proj, pa_sconv_w, same1, same2, same3).float()
    return s * pa_scale if pa_scale is not None else s


def _mlp_and_sconv(
    mlp_in_f32: torch.Tensor,
    ln_w: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    pm_scale: torch.Tensor | None,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    eps: float,
    use_pack: bool = True,
    eval_gu_cat: torch.Tensor | None = None,
    mlp_canon_w: torch.Tensor | None = None,
    doc_start: torch.Tensor | None = None,
):
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(torch.bfloat16)
    in_dt = h.dtype
    if mlp_canon_w is not None:
        if (not torch.is_grad_enabled()) and (eval_gu_cat is not None) and (eval_gu_cat.dtype == in_dt):
            gu_raw = F.linear(h, eval_gu_cat)
        else:
            w_gu = torch.cat(
                (wg if wg.dtype == in_dt else wg.to(in_dt), wu if wu.dtype == in_dt else wu.to(in_dt)),
                dim=0,
            )
            gu_raw = F.linear(h, w_gu)
        I = wg.shape[0]
        act = canond_swiglu_packed(
            gu_raw, mlp_canon_w[:, 0, :I], mlp_canon_w[:, 0, I:], doc_start, gate_cap, up_cap
        )
        if act.dtype != in_dt:
            act = act.to(in_dt)
    elif use_pack:
        g_bf, u_bf = _packed(h, wg, wu, eval_w_cat=eval_gu_cat)
        gate, up = g_bf.float(), u_bf.float()
        act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(in_dt)
    else:
        gate = F.linear(h, wg if wg.dtype == in_dt else wg.to(in_dt)).float()
        up = F.linear(h, wu if wu.dtype == in_dt else wu.to(in_dt)).float()
        act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(in_dt)
    out = F.linear(act, wd if wd.dtype == in_dt else wd.to(in_dt))
    s = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return s * pm_scale if pm_scale is not None else s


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


def reset_compiled_blocks():
    """Restore uncompiled eager callables (e.g. between ensemble members or during variable-length eval)."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MSG_GATE = _msg_gate_fn


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        fa_every = max(1, int(c.get("full_attn_every", c.get("swa_period", 6))))
        fa_off = int(c.get("full_attn_offset", fa_every - 1)) % fa_every
        self.is_sliding = (layer_idx % fa_every != fa_off)
        self.is_loop_layer = (
            int(c.get("loop_num_passes", 1)) > 1
            and c["loop_start"] <= layer_idx < c["loop_end"]
        )
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.ar_reset_boundary = bool(c.get("ar_reset_boundary", True))
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.fourier_near = int(c.get("fourier_rel_near", 0))
        self.fourier_freqs = int(c.get("fourier_rel_freqs", 0))
        self.qk_clip = float(c.get("qk_l2_clip_threshold", 2.0 * math.sqrt(hd)))
        self.rel_clip = float(c.get("rel_l2_clip_threshold", 2.0 * math.sqrt(d_rel)))
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]
        self.use_pack = bool(c.get("use_pack_gemm", True))
        self.use_full_xsa = bool(c.get("use_full_xsa", False)) and (not self.is_sliding)
        self.has_holo_prefix = bool(c.get("use_holo_dual", False))
        self.use_holo_dual = self.has_holo_prefix and (layer_idx == 0)
        self.x0_mlp_scale = float(c.get("x0_mlp_scale", 0.0))
        self.use_mlp_canon = bool(c.get("use_mlp_canon", False))
        _msar_layers = tuple(c.get("msar_layers", ()) or ())
        if _msar_layers:
            self.use_boundary_msar = self.is_block_boundary and (layer_idx in _msar_layers)
        else:
            self.use_boundary_msar = bool(c.get("use_msar12", False)) and self.is_block_boundary and (layer_idx in (0, 6))
        self.msar_dual = False
        self.has_blexmixv = bool(c.get("use_blexmixv", False)) and (not self.is_block_boundary)

        if self.use_holo_dual:
            self.holo_projs = nn.ModuleList([nn.Linear(D, D, bias=False) for _ in range(4)])
            self.holo_gate = nn.Parameter(torch.zeros(D))
        else:
            self.holo_projs = None
            self.register_parameter("holo_gate", None)

        if self.use_boundary_msar:
            self.msar_w12 = nn.Parameter(torch.zeros(12, 1, D))
        else:
            self.register_parameter("msar_w12", None)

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
        if self.has_blexmixv:
            g_dim = int(c.get("blexmixv_gate_dim", 32))
            self.ve_proj = nn.Linear(D, KV * hd, bias=False)
            self.ve_gate = nn.Parameter(torch.zeros(1, KV, g_dim))
            self.ve_bias = nn.Parameter(torch.full((KV,), -1.5))
        else:
            self.ve_proj = None
            self.register_parameter("ve_gate", None)
            self.register_parameter("ve_bias", None)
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
        if bool(c.get("use_sublayer_scale", False)):
            self.post_attn_scale = nn.Parameter(torch.full((D,), float(c.get("attn_scale_init", 2.0))))
            self.post_mlp_scale = nn.Parameter(torch.full((D,), float(c.get("mlp_scale_init", 0.5))))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)
        if self.use_mlp_canon:
            self.mlp_in_canon_sconv = nn.Parameter(torch.zeros(sconv, 1, 2 * I))
        else:
            self.register_parameter("mlp_in_canon_sconv", None)

        self._eval_qkv_cat = None
        self._eval_qsr_cat = None
        self._eval_gu_cat = None
        self._eval_holo_cat = None

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
        q, k, v, rel_states, sinks, q_in = _ckpt_pre(self, hidden_states, normed_blocks, messages, meta)
        attn_out = _ckpt_attn(self, q, k, v, rel_states, sinks, meta)
        return _ckpt_post(self, attn_out, q_in, hidden_states, normed_blocks, messages, meta)


# ==============================================================================
# Split-Attention Loop Checkpointing (`sr-71`) + Split-Band Full-32K (`sr-48` + `sr-72`)
# ==============================================================================
def _ckpt_pre(blk: Block, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, x0_ve = meta
    dtype = hidden_states.dtype
    wve = blk.ve_proj.weight if blk.ve_proj is not None else None
    use_eval_pack = (not blk.training) and (not torch.is_grad_enabled())
    if blk.is_sliding:
        if messages is None:
            if blk.attn_res_query is None:
                q_in = k_in = v_in = _ar2.rms_norm_bf16(
                    hidden_states, blk.input_layernorm, blk.eps, out_dtype=dtype
                )
            else:
                q_in = k_in = v_in = _ar2.block_attn_res_rms_norm(
                    normed_blocks, hidden_states, blk.attn_res_query,
                    blk.input_layernorm, blk.eps, out_dtype=dtype,
                )
        else:
            h_in = hidden_states if blk.attn_res_query is None else _BLOCK_AR(
                normed_blocks, hidden_states, blk.attn_res_query, blk.eps
            )
            qm, km, vm, mm = messages
            q_in = _ar2.rms_norm_bf16(blk.q_msg_gate(h_in, qm), blk.input_layernorm, blk.eps, out_dtype=dtype)
            k_in = _ar2.rms_norm_bf16(blk.k_msg_gate(h_in, km), blk.input_layernorm, blk.eps, out_dtype=dtype)
            v_in = _ar2.rms_norm_bf16(blk.v_msg_gate(h_in, vm), blk.input_layernorm, blk.eps, out_dtype=dtype)
        q, k, v, rel_states, sinks = _SLIDE_PRE(
            q_in, k_in, v_in,
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv,
            blk.v_proj.weight, blk.v_sconv,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
            same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
            blk.use_pack, x0_ve, wve, blk.ve_gate, blk.ve_bias,
            blk._eval_qkv_cat if use_eval_pack else None,
        )
    else:
        if blk.attn_res_query is not None and messages is None:
            q_in, k_in, v_in = _ar2.block_attn_res_rms_norm_3way(
                normed_blocks, hidden_states, blk.attn_res_query,
                blk.q_input_layernorm, blk.k_input_layernorm, blk.v_input_layernorm,
                blk.eps, out_dtype=dtype,
            )
        else:
            if blk.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
            if messages is not None:
                qm, km, vm, mm = messages
                qh = blk.q_msg_gate(qh, qm)
                kh = blk.k_msg_gate(kh, km)
                vh = blk.v_msg_gate(vh, vm)
            q_in = _ar2.rms_norm_bf16(qh, blk.q_input_layernorm, blk.eps, out_dtype=dtype)
            k_in = _ar2.rms_norm_bf16(kh, blk.k_input_layernorm, blk.eps, out_dtype=dtype)
            v_in = _ar2.rms_norm_bf16(vh, blk.v_input_layernorm, blk.eps, out_dtype=dtype)
        q, k, v, rel_states, sinks = _FULL_PRE(
            q_in, k_in, v_in,
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
            blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
            log_scale, same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps,
            blk.use_pack, x0_ve, wve, blk.ve_gate, blk.ve_bias,
            blk._eval_qsr_cat if use_eval_pack else None,
        )
    return q, k, v, rel_states, sinks, q_in


def _ckpt_attn(blk: Block, q, k, v, rel_states, sinks, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, _ = meta
    near = blk.fourier_near
    freqs = blk.fourier_freqs
    use_fourier = (0 < near < blk.rel_ext) and (0 < freqs < (blk.rel_ext - near))
    if _use_triton_kernels(q):
        if use_fourier:
            attn_out = inkling_attn_fourier(
                q, k, v, rel_states, blk.rel_proj.weight, sinks,
                doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
                near, freqs,
            )
        else:
            attn_out = inkling_split_band_attn(
                q, k, v, rel_states, blk.rel_proj.weight, sinks,
                doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
            )
    else:
        w_rel = projected_rel_proj(blk.rel_proj.weight, near, freqs) if use_fourier else blk.rel_proj.weight
        attn_out = inkling_attn_ref(
            q, k, v, rel_states, w_rel, sinks,
            cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
        )
    if blk.use_full_xsa:
        attn_out = _apply_full_xsa(attn_out, v, blk.H, blk.KV, blk.hd)
    return attn_out


def _ckpt_post(blk: Block, attn_out, q_in, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, _ = meta
    dtype = hidden_states.dtype
    block_residual = hidden_states
    a_f32 = _ATTN_POST(
        attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
        blk.post_attn_sconv, blk.post_attn_scale, same1, same2, same3,
    )
    if blk.is_block_boundary:
        normed_br = _ar2.unweighted_rms_norm_bf16(block_residual, blk.eps, out_dtype=dtype)
        if blk.use_boundary_msar and blk.msar_w12 is not None:
            u_msar = unit_msar_12tap(normed_br, blk.msar_w12, doc_start)
            normed_br_msar = _ar2.unweighted_rms_norm_bf16(u_msar, blk.eps, out_dtype=dtype)
            mlp_blocks = [*normed_blocks, normed_br, normed_br_msar]
            nbr_out = (normed_br, normed_br_msar)
        else:
            mlp_blocks = [*normed_blocks, normed_br]
            nbr_out = normed_br
        residual = a_f32 if blk.ar_reset_boundary else (block_residual.float() + a_f32)
    else:
        nbr_out = None
        mlp_blocks = normed_blocks
        residual = block_residual.float() + a_f32

    m_in = _BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
    if blk.x0_mlp_scale != 0.0:
        x0_idx = 1 if blk.has_holo_prefix else 0
        if len(mlp_blocks) > x0_idx:
            m_in = m_in + blk.x0_mlp_scale * mlp_blocks[x0_idx].float()
    if messages is not None:
        m_in = blk.mlp_msg_gate(m_in, messages[3])
    use_eval_pack = (not blk.training) and (not torch.is_grad_enabled())
    m_f32 = _MLP_POST(
        m_in, blk.post_attention_layernorm,
        blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
        blk.post_mlp_sconv, blk.post_mlp_scale, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.eps,
        blk.use_pack, blk._eval_gu_cat if use_eval_pack else None,
        blk.mlp_in_canon_sconv, doc_start,
    )
    return (residual + m_f32).to(dtype), nbr_out


def split_block(blk: Block, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
    """`checkpoint(pre) -> attention (kept) -> checkpoint(post)`: avoids replaying `_fwd_kernel` on looped visits."""
    q, k, v, rel_states, sinks, q_in = _torch_ckpt(
        _ckpt_pre, blk, hidden_states, normed_blocks, messages, meta, use_reentrant=False
    )
    attn_out = _ckpt_attn(blk, q, k, v, rel_states, sinks, meta)
    return _torch_ckpt(
        _ckpt_post, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta, use_reentrant=False
    )


class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG, _skip_init: bool = False):
        super().__init__()
        self.c = dict(CONFIG)
        self.c.update(c)
        if "mlp_dim" in self.c and "inter" not in c:
            self.c["inter"] = int(self.c["mlp_dim"])
        if "swa_period" in c and "full_attn_every" not in c:
            self.c["full_attn_every"] = int(c["swa_period"])
        if "sublayer_scale" in c and "use_sublayer_scale" not in c:
            self.c["use_sublayer_scale"] = bool(c["sublayer_scale"])
        assert self.c["loop_num_passes"] >= 1
        if self.c["loop_num_passes"] > 1:
            assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
            assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        D = self.c["hidden"]
        num_loop = self.c["loop_end"] - self.c["loop_start"]
        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        if self.c["loop_num_passes"] > 1:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        if bool(self.c.get("use_smear", False)):
            self.smear_lambda = nn.Parameter(torch.zeros(1))
            self.smear_w = nn.Parameter(torch.zeros(D))
            self.smear_b = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("smear_lambda", None)
            self.register_parameter("smear_w", None)
            self.register_parameter("smear_b", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)
        if bool(self.c.get("use_head_bias", self.c.get("head_bias", False))):
            self.head_bias = nn.Parameter(torch.zeros(self.c["vocab"], dtype=torch.float32))
        else:
            self.register_parameter("head_bias", None)

        # Non-persistent compile-away buffers (excluded from state_dict(); folded into weights before save)
        self.register_buffer("surface_rows", None, persistent=False)
        self.register_buffer("head_surface_rows", None, persistent=False)
        self.register_buffer("disp_gate", None, persistent=False)
        self.register_buffer("head_prior", None, persistent=False)
        if bool(self.c.get("use_id_inv_tau", False)):
            self.register_buffer("id_inv_tau", torch.ones(self.c["vocab"], dtype=torch.float32), persistent=True)
        else:
            self.register_buffer("id_inv_tau", None, persistent=False)
        if bool(self.c.get("use_id_inv_tau_prev", False)):
            self.register_buffer("id_inv_tau_prev", torch.ones(self.c["vocab"], dtype=torch.float32), persistent=True)
        else:
            self.register_buffer("id_inv_tau_prev", None, persistent=False)
        self.disp_mode = str(self.c.get("disp_mode", "pos_excess"))
        self.use_holo_dual = bool(self.c.get("use_holo_dual", False))
        self.use_blexmixv = bool(self.c.get("use_blexmixv", False))
        self.priv_drop_p = 0.0
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))
        self._ws_dirty = True
        if not _skip_init:
            self.init_weights(1337)

    def effective_bias(self):
        b = self.head_bias
        hp = self.head_prior
        if b is None:
            return hp if (hp is not None and hp.numel() > 0) else None
        g = self.disp_gate
        if g is None or g.numel() == 0:
            b_eff = b
        else:
            b_med = b.detach().median()
            diff = b - b_med
            if self.disp_mode == "full_center":
                b_eff = b_med + g * diff
            else:
                b_eff = b_med + g * torch.clamp(diff, min=0.0) + torch.clamp(diff, max=0.0)
        if hp is not None and hp.numel() > 0:
            return hp + b_eff
        return b_eff

    def mark_weights_dirty(self):
        self._ws_dirty = True

    def set_dropout(self, emb_p: float = 0.0):
        self.emb_drop_p = max(0.0, float(emb_p))

    @torch.no_grad()
    def init_weights(self, seed: int = 1337):
        dev = self.embed.weight.device
        if dev.type == "meta":
            return
        g = torch.Generator(device="cpu").manual_seed(int(seed))

        def tn(shape):
            t = torch.empty(shape, dtype=torch.float32)
            nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)
            return t.to(dev)

        D = self.c["hidden"]
        sconv_std = self.c.get("sconv_init_std", 0.02)
        z_emb = tn(self.embed.weight.shape)
        z_head = tn(self.lm_head.weight.shape) if bool(self.c.get("indep_head", True)) else z_emb
        emb_div = math.sqrt(D) if bool(self.c.get("emb_sqrtD", True)) else float(D)
        self.embed.weight.copy_(z_emb / emb_div)
        self.lm_head.weight.copy_(z_head / math.sqrt(D))
        if self.head_bias is not None:
            self.head_bias.zero_()

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()
        if self.smear_lambda is not None:
            self.smear_lambda.zero_()
            self.smear_w.zero_()
            self.smear_b.zero_()

        for li, blk in enumerate(self.layers):
            holo_set = set(blk.holo_projs) if blk.holo_projs is not None else set()
            for m in blk.modules():
                if (m in holo_set) or (m is blk.ve_proj):
                    continue
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            if blk.msar_w12 is not None:
                blk.msar_w12.zero_()
                for r in range(1, 12):
                    blk.msar_w12[r].fill_(0.5 ** r)
            if blk.ve_proj is not None:
                g_ve = torch.Generator(device="cpu").manual_seed(int(seed) + 9200 + li)
                ve_t = torch.empty(blk.ve_proj.weight.shape, dtype=torch.float32)
                nn.init.trunc_normal_(ve_t, 0.0, 1.0, -3.0, 3.0, generator=g_ve)
                blk.ve_proj.weight.copy_(ve_t.to(dev) / math.sqrt(blk.ve_proj.weight.shape[1]))
                blk.ve_gate.zero_()
                blk.ve_bias.fill_(-1.5)
            if blk.holo_projs is not None:
                blk.holo_gate.zero_()
                for hk, hm in enumerate(blk.holo_projs):
                    g_h = torch.Generator(device="cpu").manual_seed(int(seed) + 9091 + hk)
                    ht = torch.empty(hm.weight.shape, dtype=torch.float32)
                    nn.init.trunc_normal_(ht, 0.0, 1.0, -3.0, 3.0, generator=g_h)
                    hm.weight.copy_(ht.to(dev) / math.sqrt(4.0 * hm.weight.shape[1]))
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
            if blk.mlp_in_canon_sconv is not None:
                blk.mlp_in_canon_sconv.zero_()
            if blk.post_attn_scale is not None:
                blk.post_attn_scale.fill_(float(self.c.get("attn_scale_init", 2.0)))
            if blk.post_mlp_scale is not None:
                blk.post_mlp_scale.fill_(float(self.c.get("mlp_scale_init", 0.5)))
        self._ws_dirty = True

    reset_parameters = init_weights

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel() + (self.head_bias.numel() if self.head_bias is not None else 0)
        non_emb = total - emb - head
        loop_s, loop_e, n_passes = self.c["loop_start"], self.c["loop_end"], self.c["loop_num_passes"]
        if n_passes > 1:
            loop_layer_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
            msg_gate_params = sum(
                p.numel()
                for blk in self.layers[loop_s:loop_e]
                for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate)
                for p in g.parameters()
            )
            mq_params = self.message_queries.numel() if self.message_queries is not None else 0
            logical_non_emb = (
                (non_emb - msg_gate_params - mq_params)
                + max(0, n_passes - 1) * (loop_layer_params + mq_params)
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

    @torch.no_grad()
    def prepare_cuda_eval(self):
        """Score-time BF16 Linear precast strictly excluding FP32 `rel_proj`/sconv/gates/`lm_head`
        plus pre-concatenated packed WGMMA eval weights (`0` runtime `.to(bf16)` or `torch.cat` allocations)."""
        _FP32_EXCLUDE = ("rel_proj", "k_sconv_proj", "v_sconv_proj", "o_gate_proj")
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear) and (m is not self.lm_head) and (not name.endswith(_FP32_EXCLUDE)):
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
            elif blk.use_mlp_canon:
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

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] (`bf16` on CUDA, `fp32` on CPU)."""
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        n_toks = ids.numel()
        if n_toks == 0:
            out_dt = torch.bfloat16 if ids.is_cuda else torch.float32
            return torch.empty((0, int(self.c["hidden"])), dtype=out_dt, device=ids.device)
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, n_toks, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )

        if self.surface_rows is not None and self.surface_rows.numel() > 0:
            x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)
            if self.priv_drop_p > 0.0 and self.training and x_emb.shape[0] > 0:
                s1 = x_emb.shape[-1] // 2
                keep_p = 1.0 - float(self.priv_drop_p)
                mask = (
                    (torch.rand((x_emb.shape[0], 1), device=x_emb.device, dtype=torch.float32) < keep_p).to(x_emb.dtype)
                    * (1.0 / keep_p)
                )
                x_emb = torch.cat((x_emb[:, :s1] * mask, x_emb[:, s1:]), dim=-1)
        else:
            x_emb = self.embed(ids)
        if self.training and self.emb_drop_p > 0.0:
            x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)
        if self.smear_lambda is not None and n_toks > 1:
            x0_ve = _ar2.rms_norm_bf16(x_emb, self.embed_norm, eps, out_dtype=torch.bfloat16) if self.use_blexmixv else None
            ef = x_emb.float()
            prev_e = F.pad(ef[:-1] * same1, (0, 0, 1, 0))
            gate = torch.sigmoid((ef * self.smear_w.float()).sum(dim=-1, keepdim=True) + self.smear_b.float())
            x_emb = ef + self.smear_lambda.float() * gate * prev_e
            hidden_states = _ar2.rms_norm_bf16(x_emb, self.embed_norm, eps, out_dtype=torch.bfloat16)
        else:
            hidden_states = _ar2.rms_norm_bf16(x_emb, self.embed_norm, eps, out_dtype=torch.bfloat16)
            x0_ve = hidden_states if self.use_blexmixv else None
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, x0_ve)

        b0 = self.layers[0]
        if b0.holo_projs is not None:
            hb = holo_ema_bank(hidden_states, doc_start, doc_end, cu_seqlens)
            in_dt = hb.dtype
            if (not self.training) and (not torch.is_grad_enabled()) and (b0._eval_holo_cat is not None) and (b0._eval_holo_cat.dtype == in_dt):
                w_holo = b0._eval_holo_cat
            else:
                w_holo = torch.cat(
                    [hm.weight if hm.weight.dtype == in_dt else hm.weight.to(in_dt) for hm in b0.holo_projs], dim=1
                )
            hp = F.linear(hb, w_holo).float()
            hidden_states = (hidden_states.float() + b0.holo_gate.float() * hp).to(hidden_states.dtype)
            normed_blocks: list = [_ar2.unweighted_rms_norm_bf16(hp, eps, out_dtype=hidden_states.dtype)]
        else:
            normed_blocks = []

        def _append_nbr(nb_list: list, nbr):
            if nbr is None:
                return nb_list
            if isinstance(nbr, tuple):
                return [*nb_list, *nbr]
            return [*nb_list, nbr]

        use_ckpt_all = torch.is_grad_enabled() and bool(self.c.get("checkpoint_all", False))
        use_ckpt = torch.is_grad_enabled() and (bool(self.c.get("checkpoint_loop", False)) or use_ckpt_all)
        if n_passes <= 1 and not use_ckpt:
            for blk in self.layers:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
                normed_blocks = _append_nbr(normed_blocks, nbr)
                hidden_states = new_h
        elif n_passes <= 1 and use_ckpt_all:
            for blk in self.layers:
                new_h, nbr = split_block(blk, hidden_states, normed_blocks, None, meta)
                normed_blocks = _append_nbr(normed_blocks, nbr)
                hidden_states = new_h
        else:
            loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]
            for blk in self.layers[:loop_start]:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
                normed_blocks = _append_nbr(normed_blocks, nbr)
                hidden_states = new_h

            pre_loop_hidden = hidden_states
            pre_loop_blocks = list(normed_blocks)
            num_pre_loop_blocks = len(pre_loop_blocks)

            for blk in self.layers[loop_start:loop_end]:
                if use_ckpt:
                    new_h, nbr = split_block(blk, hidden_states, normed_blocks, None, meta)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
                normed_blocks = _append_nbr(normed_blocks, nbr)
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
                        new_h, nbr = split_block(blk, hidden_states, normed_blocks, msgs_i, meta)
                    else:
                        new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta)
                    normed_blocks = _append_nbr(normed_blocks, nbr)
                    hidden_states = new_h

            for blk in self.layers[loop_end:]:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
                normed_blocks = _append_nbr(normed_blocks, nbr)
                hidden_states = new_h

        out_dt = torch.bfloat16 if hidden_states.is_cuda else torch.float32
        return _ar2.block_attn_res_rms_norm(
            normed_blocks, hidden_states, self.final_input_query, self.norm, eps, out_dtype=out_dt
        )


MHGAU = Inkling2Mini


# ==============================================================================
# Spec 8.2 Stateless Causal Scorer Wrapper & Meta-Device Checkpoint Loader
# ==============================================================================
class _M:
    """Spec 8.2 pure-static causal LM wrapper (`Rule 1`: zero cross-window or cross-session state)."""

    def __init__(self, model: Inkling2Mini, tok, device, context: int, num_passes=None):
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.num_passes = num_passes
        self._is_custom = isinstance(tok, CopyTikTok)
        self._w_t_cache = None
        self._w_t_key = None
        self._mm_fp32_out = None

    def eval(self):
        self.model.eval()
        return self

    def _get_head_t(self, dtype: torch.dtype) -> torch.Tensor:
        W = self.model.lm_head.weight
        if self.model.head_surface_rows is not None and self.model.head_surface_rows.numel() > 0:
            W_comp = LEX.compose_vocab(W, self.model.head_surface_rows)
            return W_comp.to(dtype).t().contiguous()
        key = (W.data_ptr(), W._version, dtype, W.device)
        if self._w_t_cache is None or self._w_t_key != key:
            self._w_t_cache = W.detach().to(dtype).t().contiguous()
            self._w_t_key = key
        return self._w_t_cache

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
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        if B * T == 0:
            return torch.empty((B, T, int(self.model.c["vocab"])), dtype=torch.float32, device=self.device)
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        h = self.model.hidden(ids.reshape(-1), cu, mx, num_passes=self.num_passes)
        W_t = self._get_head_t(h.dtype)
        out = torch.empty((B * T, W_t.shape[1]), dtype=torch.float32, device=self.device)
        if self._mm_fp32_out is None:
            if h.is_cuda and h.dtype == torch.bfloat16:
                try:
                    torch.mm(h[:1], W_t, out=out[:1], out_dtype=torch.float32)
                    self._mm_fp32_out = True
                except Exception:
                    self._mm_fp32_out = False
            else:
                self._mm_fp32_out = False
        eb = self.model.effective_bias()
        bias_f = eb.detach().float() if eb is not None else None
        scale_flat = None
        if self.model.id_inv_tau is not None:
            scale_flat = self.model.id_inv_tau.float().index_select(0, ids.reshape(-1)).view(B, T)
        if self.model.id_inv_tau_prev is not None:
            prev_s = torch.ones((B, T), dtype=torch.float32, device=self.device)
            if T > 1:
                prev_s[:, 1:] = self.model.id_inv_tau_prev.float().index_select(
                    0, ids[:, :-1].reshape(-1)
                ).view(B, T - 1)
                if self.eos_id is not None:
                    prev_s[:, 1:].masked_fill_(ids[:, :-1] == self.eos_id, 1.0)
            scale_flat = prev_s if scale_flat is None else (scale_flat * prev_s)
        if scale_flat is not None:
            scale_flat = scale_flat.reshape(-1)
        for i in range(0, B * T, 4096):
            j = min(B * T, i + 4096)
            if self._mm_fp32_out:
                torch.mm(h[i:j], W_t, out=out[i:j], out_dtype=torch.float32)
            else:
                out[i:j] = (h[i:j] @ W_t).float()
            if bias_f is not None:
                out[i:j].add_(bias_f)
            if scale_flat is not None:
                out[i:j].mul_(scale_flat[i:j].unsqueeze(-1))
        return out.view(B, T, -1)


class _EnsembleM:
    """Spec 8.2 pure-static causal multi-member Inkling ensemble (`Rule 1`: zero cross-window state)."""

    def __init__(
        self,
        members: list,
        weights: list,
        tok,
        device,
        context: int,
        beta_geo: float = 0.0,
        tau_ens: float = 1.0,
        ens_bias: torch.Tensor | None = None,
        ens_id_inv_tau: torch.Tensor | None = None,
        ens_id_inv_tau_prev: torch.Tensor | None = None,
        num_passes=None,
        chunk_rows: int = 2048,
    ):
        assert len(members) >= 1 and len(members) == len(weights)
        w_sum = float(sum(max(0.0, float(w)) for w in weights))
        assert w_sum > 0.0, f"Invalid ensemble weights: {weights}"
        self.members = members
        self.weights = [max(0.0, float(w)) / w_sum for w in weights]
        self.beta_geo = min(1.0, max(0.0, float(beta_geo)))
        self.tau_ens = float(tau_ens)
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.eos_id = int(members[0].c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.num_passes = num_passes
        self.chunk_rows = int(max(128, chunk_rows))
        self._is_custom = isinstance(tok, CopyTikTok)
        self.ens_bias = ens_bias.to(self.device, dtype=torch.float32).contiguous() if ens_bias is not None else None
        self.ens_id_inv_tau = (
            ens_id_inv_tau.to(self.device, dtype=torch.float32).contiguous() if ens_id_inv_tau is not None else None
        )
        self.ens_id_inv_tau_prev = (
            ens_id_inv_tau_prev.to(self.device, dtype=torch.float32).contiguous()
            if ens_id_inv_tau_prev is not None
            else None
        )
        self._w_t_caches = [None] * len(members)
        self._w_t_keys = [None] * len(members)
        self._mm_fp32_out = None

    def eval(self):
        for m in self.members:
            m.eval()
        return self

    def _get_head_t(self, idx: int, dtype: torch.dtype) -> torch.Tensor:
        m = self.members[idx]
        W = m.lm_head.weight
        if m.head_surface_rows is not None and m.head_surface_rows.numel() > 0:
            W_comp = LEX.compose_vocab(W, m.head_surface_rows)
            return W_comp.to(dtype).t().contiguous()
        key = (W.data_ptr(), W._version, dtype, W.device)
        if self._w_t_caches[idx] is None or self._w_t_keys[idx] != key:
            self._w_t_caches[idx] = W.detach().to(dtype).t().contiguous()
            self._w_t_keys[idx] = key
        return self._w_t_caches[idx]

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

    def _member_scale_flat(self, id_inv_tau, id_inv_tau_prev, ids: torch.Tensor, base_scale: float = 1.0):
        B, T = ids.shape
        scale_flat = None
        if id_inv_tau is not None:
            scale_flat = id_inv_tau.float().index_select(0, ids.reshape(-1)).view(B, T)
        if id_inv_tau_prev is not None:
            prev_s = torch.ones((B, T), dtype=torch.float32, device=self.device)
            if T > 1:
                prev_s[:, 1:] = id_inv_tau_prev.float().index_select(
                    0, ids[:, :-1].reshape(-1)
                ).view(B, T - 1)
                if self.eos_id is not None:
                    prev_s[:, 1:].masked_fill_(ids[:, :-1] == self.eos_id, 1.0)
            scale_flat = prev_s if scale_flat is None else (scale_flat * prev_s)
        if base_scale != 1.0:
            if scale_flat is None:
                scale_flat = torch.full((B, T), float(base_scale), dtype=torch.float32, device=self.device)
            else:
                scale_flat = scale_flat * float(base_scale)
        return scale_flat.reshape(-1) if scale_flat is not None else None

    @torch.no_grad()
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        V = int(self.members[0].c["vocab"])
        N = B * T
        if N == 0:
            return torch.empty((B, T, V), dtype=torch.float32, device=self.device)
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        flat_ids = ids.reshape(-1)

        active = [(k, w) for k, w in enumerate(self.weights) if w > 0.0]
        hs = []
        W_ts = []
        biases = []
        scales = []
        for k, _ in active:
            m = self.members[k]
            h = m.hidden(flat_ids, cu, mx, num_passes=self.num_passes)
            hs.append(h)
            W_ts.append(self._get_head_t(k, h.dtype))
            eb = m.effective_bias()
            biases.append(eb.detach().float() if eb is not None else None)
            scales.append(self._member_scale_flat(m.id_inv_tau, m.id_inv_tau_prev, ids, base_scale=1.0))

        out = torch.empty((N, V), dtype=torch.float32, device=self.device)
        if self._mm_fp32_out is None:
            if hs[0].is_cuda and hs[0].dtype == torch.bfloat16:
                try:
                    torch.mm(hs[0][:1], W_ts[0], out=out[:1], out_dtype=torch.float32)
                    self._mm_fp32_out = True
                except Exception:
                    self._mm_fp32_out = False
            else:
                self._mm_fp32_out = False

        ens_inv_tau = (1.0 / self.tau_ens) if (self.tau_ens > 0.0 and self.tau_ens != 1.0) else 1.0
        ens_scale = self._member_scale_flat(self.ens_id_inv_tau, self.ens_id_inv_tau_prev, ids, base_scale=ens_inv_tau)
        bg = self.beta_geo
        log_1mbg = math.log(max(1e-12, 1.0 - bg)) if (0.0 < bg < 1.0) else 0.0
        log_bg = math.log(max(1e-12, bg)) if (0.0 < bg < 1.0) else 0.0

        C = self.chunk_rows
        logits_buf = torch.empty((min(N, C), V), dtype=torch.float32, device=self.device)
        for i in range(0, N, C):
            j = min(N, i + C)
            cur = logits_buf[: j - i]
            lp_lin = None
            logit_poe = None
            for ai, (_, wk) in enumerate(active):
                h_i = hs[ai][i:j]
                W_t = W_ts[ai]
                if self._mm_fp32_out and h_i.dtype == torch.bfloat16:
                    torch.mm(h_i, W_t, out=cur, out_dtype=torch.float32)
                else:
                    cur.copy_((h_i @ W_t).float())
                bf = biases[ai]
                if bf is not None:
                    cur.add_(bf)
                sf = scales[ai]
                if sf is not None:
                    cur.mul_(sf[i:j].unsqueeze(-1))
                lp_k = F.log_softmax(cur, dim=-1)
                if bg < 1.0:
                    term = lp_k + math.log(wk)
                    lp_lin = term if lp_lin is None else torch.logaddexp(lp_lin, term)
                if bg > 0.0:
                    if logit_poe is None:
                        logit_poe = lp_k * wk
                    else:
                        logit_poe.add_(lp_k, alpha=wk)
            if bg <= 0.0:
                mix = lp_lin
            elif bg >= 1.0:
                mix = F.log_softmax(logit_poe, dim=-1)
            else:
                lp_poe = F.log_softmax(logit_poe, dim=-1)
                mix = torch.logaddexp(lp_lin + log_1mbg, lp_poe + log_bg)
            if self.ens_bias is not None:
                mix = mix + self.ens_bias
            if ens_scale is not None:
                mix = mix * ens_scale[i:j].unsqueeze(-1)
            out[i:j].copy_(mix)
        return out.view(B, T, V)


def _load_single_member(model_cfg: dict, weights_path: str, dev: torch.device) -> Inkling2Mini:
    sd = torch.load(weights_path, map_location=dev, weights_only=True)
    for k, v in list(sd.items()):
        if torch.is_tensor(v) and (v.device != dev or v.dtype != torch.float32 or not v.is_contiguous()):
            sd[k] = v.to(device=dev, dtype=torch.float32).contiguous()
    try:
        with torch.device("meta"):
            model = Inkling2Mini(model_cfg, _skip_init=True)
        model.load_state_dict(sd, strict=True, assign=True)
        if any(p.is_meta for p in model.parameters()) or any(
            b is not None and b.is_meta for b in model.buffers()
        ):
            raise RuntimeError("meta tensor left after load_state_dict(assign=True)")
    except Exception:
        model = Inkling2Mini(model_cfg, _skip_init=True).to(dev)
        model.load_state_dict(sd, strict=True)
    if dev.type == "cuda":
        model.prepare_cuda_eval()
    model.eval()
    return model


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

    if "members" in cfg and isinstance(cfg["members"], list) and len(cfg["members"]) >= 1:
        ens_cfg = cfg.get("ensemble", {})
        members = []
        weights = []
        for idx, m_entry in enumerate(cfg["members"]):
            w_file = m_entry.get("weights", f"member_{idx}.pt")
            w_path = os.path.join(out_dir, w_file)
            members.append(_load_single_member(m_entry["model"], w_path, dev))
            weights.append(float(m_entry.get("weight", 1.0)))
        if "weights" in ens_cfg and len(ens_cfg["weights"]) == len(members):
            weights = [float(x) for x in ens_cfg["weights"]]
        beta_geo = float(ens_cfg.get("beta_geo", 0.0))
        tau_ens = float(ens_cfg.get("tau_ens", 1.0))
        ens_bias = ens_id_inv_tau = ens_id_inv_tau_prev = None
        cal_file = ens_cfg.get("ens_cal_file", None)
        if cal_file:
            cal_path = os.path.join(out_dir, cal_file)
            if os.path.isfile(cal_path):
                cal_sd = torch.load(cal_path, map_location=dev, weights_only=True)
                ens_bias = cal_sd.get("ens_bias", None)
                ens_id_inv_tau = cal_sd.get("id_inv_tau", None)
                ens_id_inv_tau_prev = cal_sd.get("id_inv_tau_prev", None)
        ctx = int(cfg.get("seq_len", cfg["members"][0]["model"]["seq_len"]))
        if (
            len(members) == 1
            and ens_bias is None
            and ens_id_inv_tau is None
            and ens_id_inv_tau_prev is None
            and tau_ens == 1.0
        ):
            return _M(members[0], tok, dev, ctx, num_passes=num_passes)
        return _EnsembleM(
            members=members,
            weights=weights,
            tok=tok,
            device=dev,
            context=ctx,
            beta_geo=beta_geo,
            tau_ens=tau_ens,
            ens_bias=ens_bias,
            ens_id_inv_tau=ens_id_inv_tau,
            ens_id_inv_tau_prev=ens_id_inv_tau_prev,
            num_passes=num_passes,
        )

    model = _load_single_member(cfg["model"], os.path.join(out_dir, "model.pt"), dev)
    return _M(model, tok, dev, int(cfg["model"]["seq_len"]), num_passes=num_passes)
