"""Inkling-2-Mini 1-Pass Wide-12L HoloDual-CRT-Fourier-SubScale (`sr-13` Group A `exp09`): Pure-Dense `12Lx1536` Trunk.

Builds on:
  - `/opt/start/arch/inkling_2_mini` (Thinking Machines Lab Inkling 2 Mini architecture, Apache-2.0)
  - `sr-06/exp05` (`Wide-12L x D=1536`, `BoundFull [L3, L9]`, `ar_reset_boundary=False`, `emb_sqrtD`, `HoloDual` 4-rate EMA bank on `layers[0]` giving `40` `(1536, 1536)` `MuonH` slices = `100.0%` 8-GPU occupancy)
  - `sr-72/d-inkling-fourier` (`inkling_attn_fourier`: exact near-band lags `<64` + 32-freq Orthonormal DCT-II mid-band on FA3 + plain FA3 far-band, `FP32` `rel_proj.weight`)
  - `sr-10/exp08..09` (`inkling_attnres_v2` row-tiled `<=128 MiB` scratch + `inkling_canond_swiglu` zero-copy packed `sr10::canond_swiglu_packed_fwd`)
  - `sr-64/exp10` (`CRT-K4 HydraOut234` 12-prime `<eos>`-isolated `{2,3,4}`-gram readout memory + `x0_mlp_gate` anchor)
  - `sr-54/d-inkling-static-sconv` & `sr-71/d-inkling-sconv` (zero-spill SM90 `static_sconv`, `canon_d_sconv`, and `dynamic_sconv`)

Architecture (`D=1536, I=4608, H=24, KV=4, hd=64`, `12` physical = `12` logical layers, `loop_num_passes=1`):
  - `BoundFull [L3, L9]` (`swa_period=6, full_attn_offset=3, n_layers_per_attn_res_block=3, ar_reset_boundary=False`):
    10 sliding-window (`1024`) layers + 2 full-32K causal attention layers (`3, 9`) placed directly on `BlockAttnRes` boundary deposits `[0, 3, 6, 9]`.
  - ZeRO-1 `PolarExpress-NorMuonH` canonical shape buckets on `world_size = 8`:
      * `(1536, 1536)`: `40` (`36` trunk + `4` `layers[0].holo_projs`, `5/GPU`, `100.0%` occ)
      * `(256, 1536)`:  `24` (`24` trunk K/V, `3/GPU`, `100.0%` occ)
      * `(1536, 4608)`: `36` (`36` MLP, `5/GPU`, `90.0%` occ)
  - Pure-static Spec 8.2 interface (`budget.json = {"test_time_adaptation": false}`, `0` hand-built copy/pointer/TTA modules):
    `load(out_dir, device) -> M` with `tokenize / detokenize / token_offsets / bos_id / context / logits`.
"""
import contextlib
import json
import math
import os
import pickle
import re
import sys
import tempfile

_local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}_{os.getpid()}"
os.makedirs(f"{_jit_root}/tmp", exist_ok=True)
os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
os.environ["TMPDIR"] = f"{_jit_root}/tmp"
tempfile.tempdir = f"{_jit_root}/tmp"

import numpy as np
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

try:
    import triton  # noqa: F401
    from inkling_attn_fused import InklingAttnFused, inkling_attn_fused
    InklingAttnFused.SPLIT_FAR = True
    InklingAttnFused.BIAS_MODE = "hyb"
    _HAS_FUSED_ATTN = True
except Exception:
    InklingAttnFused = None
    inkling_attn_fused = None
    _HAS_FUSED_ATTN = False

try:
    from inkling_attn_fourier import FourierCfg, inkling_attn_fourier, projected_rel_proj
    _HAS_FOURIER_ATTN = True
except Exception:
    FourierCfg = None
    inkling_attn_fourier = None
    projected_rel_proj = None
    _HAS_FOURIER_ATTN = False

try:
    from inkling_attnres_v2 import (
        block_attn_res_rms_norm as _fused_bar_rmsnorm,
        block_attn_res_rms_norm_3way as _fused_bar_rmsnorm_3way,
        rms_norm_bf16 as _fused_rms_norm_bf16,
        unweighted_rms_norm_bf16 as _fused_unweighted_rms_norm_bf16,
    )
    _HAS_FUSED_ATTNRES = True
except Exception:
    try:
        from inkling_attnres import (
            block_attn_res_rms_norm as _fused_bar_rmsnorm,
            block_attn_res_rms_norm_3way as _fused_bar_rmsnorm_3way,
            rms_norm_bf16 as _fused_rms_norm_bf16,
            unweighted_rms_norm_bf16 as _fused_unweighted_rms_norm_bf16,
        )
        _HAS_FUSED_ATTNRES = True
    except Exception:
        _fused_bar_rmsnorm = None
        _fused_bar_rmsnorm_3way = None
        _fused_rms_norm_bf16 = None
        _fused_unweighted_rms_norm_bf16 = None
        _HAS_FUSED_ATTNRES = False

try:
    from inkling_static_sconv import (
        canon_d_sconv as _cuda_canon_d_sconv,
        static_sconv as _cuda_static_sconv,
    )
    _HAS_STATIC_SCONV = True
except Exception:
    _cuda_canon_d_sconv = None
    _cuda_static_sconv = None
    _HAS_STATIC_SCONV = False

try:
    from inkling_sconv import dynamic_sconv as _cuda_dynamic_sconv
    _HAS_DYNAMIC_SCONV = True
except Exception:
    _cuda_dynamic_sconv = None
    _HAS_DYNAMIC_SCONV = False

try:
    from inkling_canond_swiglu import (
        canond_swiglu_packed as _canond_swiglu_packed,
        canond_swiglu_packed_ref as _canond_swiglu_packed_ref,
        self_check as _canond_swiglu_self_check,
        set_triton_ok as _set_canond_swiglu_triton_ok,
    )
    _HAS_CANON_SWIGLU = True
except Exception:
    _canond_swiglu_packed = None
    _canond_swiglu_packed_ref = None
    _canond_swiglu_self_check = None
    _set_canond_swiglu_triton_ok = None
    _HAS_CANON_SWIGLU = False

from inkling_holo_ema import holo_ema_bank

USE_FUSED_CANON_SWIGLU = _HAS_CANON_SWIGLU

BOS_ID, EOS_ID = 128000, 128001
SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>\n\n"

DEFAULT_CFG = dict(
    arch="inkling2_1pass_wide12_holo_crt_fourier",
    vocab=32768,
    bos_id=BOS_ID,
    eos_id=EOS_ID,
    hidden=1536,
    inter=4608,
    layers=12,
    heads=24,
    kv_heads=4,
    head_dim=64,
    swa_period=6,
    full_attn_offset=3,
    sliding_window_size=1024,
    d_rel=16,
    rel_extent=1024,
    use_fourier_attn=True,
    fourier_near=64,
    fourier_nfreq=32,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,
    rel_l2_clip_threshold=8.0,
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=3,
    ar_reset_boundary=False,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    logit_softcap_mode="none",
    softcap=0.0,
    loop_start=3,
    loop_end=9,
    loop_num_passes=1,
    loop_gate_rank=16,
    checkpoint_loop=False,
    split_ckpt_loop=False,
    emb_sqrtD=True,
    use_smear=True,
    smear_max=0.20,
    smear_bias_init=-2.0,
    use_holo=True,
    use_x0_mlp=True,
    use_hydra_mem=False,
    hydra_rows=8192,
    hydra_heads=2,
    hydra_head_dim=64,
    hydra_source0=True,
    use_hydra_out=True,
    hydra_out_rows=32768,
    hydra_out_heads=4,
    hydra_out_dim=24,
    hydra_gate_init=0.25,
    use_canon_ac=True,
    use_canon_d=True,
    indep_head=True,
    use_subscale=True,
    attn_subscale_init=2.0,
    mlp_subscale_init=0.5,
    down_r=1.0,
    use_id_inv_tau=True,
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
def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps)


def unweighted_rms_norm_f32(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps)


def rms_norm_cast(x: torch.Tensor, w: torch.Tensor, eps: float, out_dt: torch.dtype) -> torch.Tensor:
    if _HAS_FUSED_ATTNRES and x.is_cuda:
        return _fused_rms_norm_bf16(x, w, eps, out_dt)
    return rms_norm_f32(x, w, eps).to(out_dt)


def unweighted_rms_norm_cast(x: torch.Tensor, eps: float, out_dt: torch.dtype) -> torch.Tensor:
    if _HAS_FUSED_ATTNRES and x.is_cuda:
        return _fused_unweighted_rms_norm_bf16(x, eps, out_dt)
    return unweighted_rms_norm_f32(x, eps).to(out_dt)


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


def block_ar_rmsnorm_1way(
    normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, ln_w: torch.Tensor, eps: float, out_dt: torch.dtype
):
    if _HAS_FUSED_ATTNRES and partial.is_cuda:
        return _fused_bar_rmsnorm(normed_blocks, partial, query, ln_w, eps, out_dt)
    h = _block_attn_res_impl(normed_blocks, partial, query, eps)
    return rms_norm_f32(h, ln_w, eps).to(out_dt)


def block_ar_rmsnorm_3way(
    normed_blocks: list,
    partial: torch.Tensor,
    query: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    vw: torch.Tensor,
    eps: float,
    out_dt: torch.dtype,
):
    if _HAS_FUSED_ATTNRES and partial.is_cuda:
        return _fused_bar_rmsnorm_3way(normed_blocks, partial, query, qw, kw, vw, eps, out_dt)
    qh, kh, vh = _block_attn_res_impl(normed_blocks, partial, query, eps)
    return (
        rms_norm_f32(qh, qw, eps).to(out_dt),
        rms_norm_f32(kh, kw, eps).to(out_dt),
        rms_norm_f32(vh, vw, eps).to(out_dt),
    )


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


def apply_logit_softcap(raw_f32: torch.Tensor, mode: str, softcap_val: float = 30.0) -> torch.Tensor:
    """Applies pre-bias logit nonlinearity (`'none'`, `'tanh30'`, or `'asym23'`), identical in train CE, Newton & `_M.logits`."""
    m = (mode or "none").strip().lower()
    if m in ("none", "0", "off", "false", ""):
        return raw_f32
    if m == "asym23":
        return 23.0 * torch.sigmoid((raw_f32 + 5.0) * (1.0 / 7.5))
    if m in ("tanh30", "tanh"):
        cap = float(softcap_val) if float(softcap_val) > 0.0 else 30.0
        return cap * torch.tanh(raw_f32 * (1.0 / cap))
    raise ValueError(f"Unknown logit_softcap_mode={mode!r}; expected 'none' | 'tanh30' | 'asym23'")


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


def canon_d_sconv_ref(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """Reference 4-tap causal depthwise Canon conv + unit residual `conv(x) + x` (`0.0` identity at zero-init)."""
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


def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """4-tap causal depthwise conv (`sr-54` zero-spill SM90 Triton kernel on CUDA, exact PyTorch ref on CPU)."""
    if _HAS_STATIC_SCONV and x.is_cuda:
        return _cuda_static_sconv(x, w3, same1, same2, same3)
    return static_sconv_ref(x, w3, same1, same2, same3)


def canon_d_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """4-tap unit-residual Canon-AC/D conv (`sr-54` `sr54::canon_d_sconv` on CUDA, exact PyTorch ref on CPU)."""
    if _HAS_STATIC_SCONV and x.is_cuda:
        return _cuda_canon_d_sconv(x, w3, same1, same2, same3)
    return canon_d_sconv_ref(x, w3, same1, same2, same3)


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
    if _HAS_DYNAMIC_SCONV and x.is_cuda:
        return _cuda_dynamic_sconv(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads)
    return dynamic_sconv_ref(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads)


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
    """Exact differentiable FP32 query-chunked PyTorch reference (`O(H * BQ * N)` memory; guarded at >4K CUDA)."""
    N, H, hd = q.shape
    if N == 0:
        return q.new_empty((0, H, hd))
    assert not (q.is_cuda and N > 4096), (
        f"Refusing inkling_attn_ref on CUDA at N={N}; verify inkling_attn_fourier / inkling_attn_fused import!"
    )
    KV = k.shape[1]
    rep = H // KV
    scale = hd ** -0.5
    rel_w_f = rel_proj_w.float()
    idx = torch.arange(N, device=q.device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg]
    qs = q.float()
    ks = k.float().repeat_interleave(rep, dim=1)
    vs = v.float().repeat_interleave(rep, dim=1)
    sinks_f = sinks.float()
    bq_step = 256
    out_chunks = []
    for q0 in range(0, N, bq_step):
        q1 = min(N, q0 + bq_step)
        k0 = int(doc_start[q0].item())
        if is_sliding:
            k0 = max(k0, q0 - window + 1)
        q_idx = idx[q0:q1]
        k_idx = idx[k0:q1]
        bq = q1 - q0
        bk = q1 - k0
        scores = torch.einsum("qhd,khd->hqk", qs[q0:q1], ks[k0:q1]) * scale
        dist_m = q_idx[:, None] - k_idx[None, :]
        rl_q = F.linear(rel_states[q0:q1].float(), rel_w_f).permute(1, 0, 2)
        gather_idx = dist_m.clamp(0, rel_ext - 1).to(torch.int64).unsqueeze(0).expand(H, bq, bk)
        pos_bias = rl_q.gather(-1, gather_idx).masked_fill((dist_m < 0) | (dist_m >= rel_ext), 0.0)
        scores = scores + pos_bias
        invalid = (dist_m < 0) | (k_idx[None, :] < doc_start[q0:q1, None])
        if is_sliding:
            invalid = invalid | (dist_m >= window)
        scores = scores.masked_fill(invalid.unsqueeze(0), float("-inf"))
        s_col = sinks_f[q0:q1].transpose(0, 1).unsqueeze(-1)
        probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
        out_chunks.append(torch.einsum("hqk,khd->qhd", probs, vs[k0:q1]))
    return torch.cat(out_chunks, dim=0).to(q.dtype)


# ------------------------------------------------------------------ Hydra Lexical Memory, Smear, Block Pre/Post & SwiGLU
def _primes_below(n: int, k: int) -> list:
    out = []
    cand = max(2, int(n) - 1)
    while len(out) < k and cand >= 2:
        is_p = True
        d = 2
        while d * d <= cand:
            if cand % d == 0:
                is_p = False
                break
            d += 1
        if is_p:
            out.append(cand)
        cand -= 1
    while len(out) < k:
        out.append(max(2, int(n) - 1))
    return out


_HYDRA_MULTIPLIERS = (
    (1000003, 1000033, 1000037),
    (1000039, 1000081, 1000099),
    (1000117, 1000121, 1000133),
    (1000151, 1000159, 1000171),
    (1000183, 1000187, 1000193),
    (1000199, 1000211, 1000213),
    (1000231, 1000249, 1000253),
    (1000273, 1000289, 1000291),
)


_HYDRA_OUT_MULTIPLIERS = (
    (1000003, 1000033, 1000037, 1000039),
    (1000081, 1000099, 1000117, 1000121),
    (1000133, 1000151, 1000159, 1000171),
    (1000183, 1000187, 1000193, 1000199),
    (1000211, 1000213, 1000231, 1000249),
    (1000253, 1000273, 1000289, 1000291),
    (1000303, 1000313, 1000333, 1000357),
    (1000367, 1000381, 1000393, 1000397),
    (1000403, 1000409, 1000423, 1000427),
    (1000429, 1000453, 1000457, 1000507),
    (1000537, 1000541, 1000547, 1000577),
    (1000579, 1000589, 1000609, 1000619),
)


def _hydra_mem_fn(
    ids: torch.Tensor,
    doc_start: torch.Tensor,
    tables: list,
    norm_w: torch.Tensor,
    proj_w: torch.Tensor,
    scale,
    orders: tuple,
    heads: int,
    sizes: tuple,
    pad_id: int,
    eps: float,
    out_dt: torch.dtype,
) -> torch.Tensor:
    N = ids.shape[0]
    n_idx = torch.arange(N, device=ids.device, dtype=torch.int32)
    p1 = (n_idx - 1).clamp_min(0).long()
    p2 = (n_idx - 2).clamp_min(0).long()
    idx0 = ids.long()
    idx1 = torch.where((n_idx - 1) >= doc_start, idx0.index_select(0, p1), pad_id)
    idx2 = torch.where((n_idx - 2) >= doc_start, idx0.index_select(0, p2), pad_id)
    i1p = idx1 + 1
    i2p = idx2 + 1
    parts = []
    slot = 0
    for n_ord in orders:
        for _ in range(heads):
            m0, m1, m2 = _HYDRA_MULTIPLIERS[slot % len(_HYDRA_MULTIPLIERS)]
            code = idx0 * m0 + i1p * m1
            if n_ord >= 3:
                code = code + i2p * m2
            parts.append(F.embedding(torch.remainder(code, sizes[slot]), tables[slot]))
            slot += 1
    cat = torch.cat(parts, dim=-1)
    normed = rms_norm_cast(cat, norm_w, eps, out_dt)
    proj_bf = F.linear(normed, proj_w.to(out_dt))
    if scale is None:
        return unweighted_rms_norm_cast(proj_bf, eps, out_dt)
    return (proj_bf.float() * scale.float()).to(out_dt)


def _hydra_out_fn(
    ids: torch.Tensor,
    doc_start: torch.Tensor,
    tables: list,
    proj_w: torch.Tensor,
    orders: tuple,
    heads: int,
    sizes: tuple,
    eps: float,
    out_dt: torch.dtype,
) -> torch.Tensor:
    """CRT-K4 `{2, 3, 4}`-gram `<eos>`-isolated readout memory (`0` cross-doc leakage, `0` boundary collisions)."""
    N = ids.shape[0]
    n_idx = torch.arange(N, device=ids.device, dtype=torch.int32)
    s1 = ((n_idx - 1) >= doc_start).to(out_dt).unsqueeze(-1)
    s2 = ((n_idx - 2) >= doc_start).to(out_dt).unsqueeze(-1)
    s3 = ((n_idx - 3) >= doc_start).to(out_dt).unsqueeze(-1)
    t0 = ids.long()
    t1 = t0.index_select(0, (n_idx - 1).clamp_min(0).long())
    t2 = t0.index_select(0, (n_idx - 2).clamp_min(0).long())
    t3 = t0.index_select(0, (n_idx - 3).clamp_min(0).long())
    t1p = t1 + 1
    t2p = t2 + 1
    t3p = t3 + 1
    parts = []
    slot = 0
    for n_ord in orders:
        for _ in range(heads):
            m0, m1, m2, m3 = _HYDRA_OUT_MULTIPLIERS[slot % len(_HYDRA_OUT_MULTIPLIERS)]
            code = t0 * m0 + t1p * m1
            mask = s1
            if n_ord >= 3:
                code = code + t2p * m2
                mask = s2
            if n_ord >= 4:
                code = code + t3p * m3
                mask = s3
            emb = F.embedding(torch.remainder(code, sizes[slot]), tables[slot]).to(out_dt)
            parts.append(emb * mask)
            slot += 1
    cat = torch.cat(parts, dim=-1)
    proj = F.linear(cat, proj_w.to(out_dt))
    return unweighted_rms_norm_f32(proj, eps)


def _smear_fn(
    h: torch.Tensor,
    smear_proj: torch.Tensor,
    smear_bias: torch.Tensor,
    doc_start: torch.Tensor,
    ids: torch.Tensor,
    bos_id: int,
    eos_id: int,
    smear_max: float,
    eps: float,
) -> torch.Tensor:
    N = h.shape[0]
    if N <= 1:
        return h
    n_idx = torch.arange(N, device=h.device, dtype=torch.int32)
    prev_idx = (n_idx - 1).clamp_min(0).long()
    valid = (n_idx - 1) >= doc_start
    if eos_id >= 0:
        valid = valid & (ids.index_select(0, prev_idx) != eos_id)
    if bos_id >= 0:
        valid = valid & (ids != bos_id)
    g_sm = smear_max * torch.sigmoid(
        F.linear(h, smear_proj[0].to(h.dtype)).float() + smear_bias.float()
    )
    g_sm = torch.where(valid.unsqueeze(-1), g_sm, torch.zeros_like(g_sm))
    h_prev = h.index_select(0, prev_idx).float()
    return unweighted_rms_norm_cast((1.0 - g_sm) * h.float() + g_sm * h_prev, eps, h.dtype)


def _softcapped_swiglu_act(gate_f32: torch.Tensor, up_f32: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    return softcap(gate_f32, gate_cap) * torch.sigmoid(gate_f32) * softcap(up_f32, up_cap)


def _sliding_attn_pre(
    q_in: torch.Tensor,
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

    k_raw = F.linear(q_in, wk.to(dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(q_in, wv.to(dt))
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_cast(v_conv, eps, dt)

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
    v = unweighted_rms_norm_cast(v_conv, eps, dt)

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
    pa_scale,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
    out_f32 = static_sconv(proj, pa_sconv_w, same1, same2, same3).float()
    if pa_scale is not None:
        out_f32 = out_f32 * pa_scale.float()
    return out_f32


def _mlp_normed_and_sconv(
    h_normed: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    canon_c,
    canon_d,
    pm_sconv_w: torch.Tensor,
    pm_scale,
    x0_norm,
    x0_mlp_gate,
    doc_start: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
):
    dt = h_normed.dtype
    if x0_mlp_gate is not None and x0_norm is not None:
        h_in = (h_normed.float() + x0_mlp_gate.float() * x0_norm.float()).to(dt)
    else:
        h_in = h_normed
    m_in = canon_d_sconv(h_in, canon_c, same1, same2, same3) if canon_c is not None else h_in
    if canon_d is not None:
        w_gu = torch.cat((wg.to(dt), wu.to(dt)), dim=0)
        gu = F.linear(m_in, w_gu)
        if USE_FUSED_CANON_SWIGLU and _HAS_CANON_SWIGLU and gu.is_cuda:
            act = _canond_swiglu_packed(gu, canon_d, doc_start, gate_cap, up_cap).to(dt)
        elif _HAS_CANON_SWIGLU:
            act = _canond_swiglu_packed_ref(gu, canon_d, doc_start, gate_cap, up_cap).to(dt)
        else:
            gu_c = canon_d_sconv(gu, canon_d, same1, same2, same3)
            I = wg.shape[0]
            gate, up = gu_c.split(I, dim=-1)
            act = _softcapped_swiglu_act(gate.float(), up.float(), gate_cap, up_cap).to(dt)
    else:
        gate = F.linear(m_in, wg.to(dt)).float()
        up = F.linear(m_in, wu.to(dt)).float()
        act = _softcapped_swiglu_act(gate, up, gate_cap, up_cap).to(dt)
    out = F.linear(act, wd.to(dt))
    out_f32 = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    if pm_scale is not None:
        out_f32 = out_f32 * pm_scale.float()
    return out_f32


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_normed_and_sconv
_HYDRA_MEM = _hydra_mem_fn
_HYDRA_OUT = _hydra_out_fn
_SMEAR = _smear_fn
_BLOCKS_COMPILED = False


def verify_cuda_custom_ops(device) -> tuple[bool, str]:
    """Per-rank self-check for fused `sr10::canond_swiglu_packed`; returns `(ok, msg)` without collectives."""
    if not _HAS_CANON_SWIGLU or torch.device(device).type != "cuda":
        return False, "canond_swiglu_packed unavailable or non-CUDA"
    ok = bool(_canond_swiglu_self_check(device))
    return ok, ("ok" if ok else "canond_swiglu_packed parity check failed")


def set_fused_canon_swiglu(enabled: bool):
    global USE_FUSED_CANON_SWIGLU
    USE_FUSED_CANON_SWIGLU = bool(enabled) and _HAS_CANON_SWIGLU
    if _set_canond_swiglu_triton_ok is not None:
        _set_canond_swiglu_triton_ok(USE_FUSED_CANON_SWIGLU)


def compile_blocks(**kw):
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _HYDRA_MEM, _HYDRA_OUT, _SMEAR, _BLOCKS_COMPILED
    if _BLOCKS_COMPILED:
        return
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_normed_and_sconv, **kw)
    _HYDRA_MEM = torch.compile(_hydra_mem_fn, **kw)
    _HYDRA_OUT = torch.compile(_hydra_out_fn, **kw)
    _SMEAR = torch.compile(_smear_fn, **kw)
    _BLOCKS_COMPILED = True


@contextlib.contextmanager
def uncompiled_blocks():
    """Temporarily run eager helpers during variable-length in-run evaluation (`0` Inductor recompilations)."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _HYDRA_MEM, _HYDRA_OUT, _SMEAR
    saved = (_SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _HYDRA_MEM, _HYDRA_OUT, _SMEAR)
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_normed_and_sconv
    _HYDRA_MEM = _hydra_mem_fn
    _HYDRA_OUT = _hydra_out_fn
    _SMEAR = _smear_fn
    try:
        yield
    finally:
        (_SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _HYDRA_MEM, _HYDRA_OUT, _SMEAR) = saved


class HydraLexicalMemory(nn.Module):
    """Session-isolated hashed `{2, 3}`-gram trunk source-0 memory (`4` prime-modulus tables -> `RMSNorm` -> `Linear(256, D)`)."""

    def __init__(self, c: dict):
        super().__init__()
        D = int(c["hidden"])
        rows = max(64, int(c.get("hydra_rows", 8192)))
        hd = max(8, int(c.get("hydra_head_dim", 64)))
        heads = max(1, int(c.get("hydra_heads", 2)))
        self.orders = (2, 3)
        self.heads = heads
        n_tables = len(self.orders) * heads
        self.sizes = tuple(_primes_below(rows, n_tables))
        self.pad_id = int(c["vocab"])
        self.eps = float(c.get("eps", 1e-6))
        self.tables = nn.ModuleList([nn.Embedding(sz, hd) for sz in self.sizes])
        cat_dim = n_tables * hd
        self.norm = nn.Parameter(torch.ones(cat_dim))
        self.proj = nn.Linear(cat_dim, D, bias=False)
        self.source0 = bool(c.get("hydra_source0", True))
        if self.source0:
            self.register_parameter("scale", None)
        else:
            self.scale = nn.Parameter(torch.zeros(D))
            self.scale._fast_gate = True

    def forward(self, ids: torch.Tensor, doc_start: torch.Tensor, out_dt: torch.dtype) -> torch.Tensor:
        return _HYDRA_MEM(
            ids,
            doc_start,
            [t.weight for t in self.tables],
            self.norm,
            self.proj.weight,
            self.scale,
            self.orders,
            self.heads,
            self.sizes,
            self.pad_id,
            self.eps,
            out_dt,
        )


class HydraOutMemory(nn.Module):
    """CRT-K4 `<eos>`-isolated `{2, 3, 4}`-gram readout memory (`12` coprime prime tables `< 32768` -> `Linear(288, D)` -> `RMSNorm`)."""

    def __init__(self, c: dict):
        super().__init__()
        D = int(c["hidden"])
        rows = max(64, int(c.get("hydra_out_rows", 32768)))
        hd = max(8, int(c.get("hydra_out_dim", 24)))
        heads = max(1, int(c.get("hydra_out_heads", 4)))
        self.orders = (2, 3, 4)
        self.heads = heads
        n_tables = len(self.orders) * heads
        self.sizes = tuple(_primes_below(rows, n_tables))
        self.eps = float(c.get("eps", 1e-6))
        self.tables = nn.ModuleList([nn.Embedding(sz, hd) for sz in self.sizes])
        cat_dim = n_tables * hd
        self.ngram_proj = nn.Linear(cat_dim, D, bias=False)
        self.ngram_proj.weight._no_muon = True

    def forward(self, ids: torch.Tensor, doc_start: torch.Tensor, out_dt: torch.dtype) -> torch.Tensor:
        return _HYDRA_OUT(
            ids,
            doc_start,
            [t.weight for t in self.tables],
            self.ngram_proj.weight,
            self.orders,
            self.heads,
            self.sizes,
            self.eps,
            out_dt,
        )


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = int(layer_idx)
        if "swa_period" in c:
            swa_period = max(1, int(c["swa_period"]))
            raw_full_off = int(c.get("full_attn_offset", -1))
            full_off = (swa_period - 1) if raw_full_off < 0 else (raw_full_off % swa_period)
            self.is_sliding = ((layer_idx % swa_period) != full_off)
        else:
            stride = max(1, int(c.get("full_attn_stride", 4)))
            self.is_sliding = ((layer_idx + 1) % stride != 0)
        self.is_block_boundary = (layer_idx % int(c["n_layers_per_attn_res_block"]) == 0)
        self.ar_reset_boundary = bool(c.get("ar_reset_boundary", False))
        self.use_fourier_attn = bool(c.get("use_fourier_attn", True))
        self.fourier_near = int(c.get("fourier_near", 64))
        self.fourier_nfreq = int(c.get("fourier_nfreq", 32))

        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = int(c["sliding_window_size"])
        self.rel_ext = int(rel_ext)
        self.qk_clip = float(c["qk_l2_clip_threshold"])
        self.rel_clip = float(c["rel_l2_clip_threshold"])
        self.gate_cap = float(c["mlp_gate_softcap"])
        self.up_cap = float(c["mlp_up_softcap"])
        self.eps = float(c["eps"])

        has_source0 = (
            (bool(c.get("use_hydra_mem", False)) and bool(c.get("hydra_source0", True)))
            or bool(c.get("use_holo", True))
        )
        if layer_idx > 0 or has_source0:
            if self.is_sliding:
                self.attn_res_query = nn.Parameter(torch.zeros(D))
            else:
                self.attn_res_query = nn.Parameter(torch.zeros(3, 1, D))
        else:
            self.register_parameter("attn_res_query", None)
        self.mlp_res_query = nn.Parameter(torch.zeros(D))

        if layer_idx == 0 and bool(c.get("use_holo", True)):
            self.holo_projs = nn.ModuleList([nn.Linear(D, D, bias=False) for _ in range(4)])
            self.holo_gate = nn.Parameter(torch.zeros(D))
            self.holo_gate._fast_gate = True
        else:
            self.holo_projs = None
            self.register_parameter("holo_gate", None)

        if bool(c.get("use_x0_mlp", True)):
            self.x0_mlp_gate = nn.Parameter(torch.zeros(1))
            self.x0_mlp_gate._fast_gate = True
        else:
            self.register_parameter("x0_mlp_gate", None)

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
        self.rel_proj.weight._keep_fp32 = True

        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))

        if bool(c.get("use_canon_ac", True)):
            self.canon_a = nn.Parameter(torch.zeros(sconv, 1, D))
            self.canon_c = nn.Parameter(torch.zeros(sconv, 1, D))
            self.canon_a._fast_gate = True
            self.canon_c._fast_gate = True
        else:
            self.register_parameter("canon_a", None)
            self.register_parameter("canon_c", None)

        if bool(c.get("use_canon_d", True)):
            self.canon_d = nn.Parameter(torch.zeros(sconv, 1, 2 * I))
            self.canon_d._fast_gate = True
        else:
            self.register_parameter("canon_d", None)

        if bool(c.get("use_subscale", True)):
            self.post_attn_scale = nn.Parameter(torch.full((D,), float(c.get("attn_subscale_init", 2.0))))
            self.post_mlp_scale = nn.Parameter(torch.full((D,), float(c.get("mlp_subscale_init", 0.5))))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

    def _pre_attn(self, hidden_states: torch.Tensor, normed_blocks: list, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, _x0_norm = meta
        dtype = hidden_states.dtype

        if self.is_sliding:
            if self.attn_res_query is None:
                q_in = rms_norm_cast(hidden_states, self.input_layernorm, self.eps, dtype)
            else:
                q_in = block_ar_rmsnorm_1way(
                    normed_blocks, hidden_states, self.attn_res_query, self.input_layernorm, self.eps, dtype
                )
            if self.canon_a is not None:
                q_in = canon_d_sconv(q_in, self.canon_a, same1, same2, same3)
            q, k, v, rel_states, sinks = _SLIDE_PRE(
                q_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv,
                self.v_proj.weight, self.v_sconv,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
            )
        else:
            if self.attn_res_query is None:
                q_in = rms_norm_cast(hidden_states, self.q_input_layernorm, self.eps, dtype)
                k_in = rms_norm_cast(hidden_states, self.k_input_layernorm, self.eps, dtype)
                v_in = rms_norm_cast(hidden_states, self.v_input_layernorm, self.eps, dtype)
            else:
                q_in, k_in, v_in = block_ar_rmsnorm_3way(
                    normed_blocks, hidden_states, self.attn_res_query,
                    self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm, self.eps, dtype,
                )
            if self.canon_a is not None:
                q_in = canon_d_sconv(q_in, self.canon_a, same1, same2, same3)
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
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, _x0_norm = meta
        if self.use_fourier_attn and _HAS_FOURIER_ATTN:
            if q.is_cuda and q.dtype == torch.bfloat16:
                return inkling_attn_fourier(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                    near=self.fourier_near, nfreq=self.fourier_nfreq,
                )
            rel_w = projected_rel_proj(
                self.rel_proj.weight, self.rel_ext, self.window, self.is_sliding,
                near=self.fourier_near, nfreq=self.fourier_nfreq,
            )
            return inkling_attn_ref(
                q, k, v, rel_states, rel_w, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
            )
        if _HAS_FUSED_ATTN and q.is_cuda and q.dtype == torch.bfloat16:
            return inkling_attn_fused(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
            )
        return inkling_attn_ref(
            q, k, v, rel_states, self.rel_proj.weight, sinks,
            cu_seqlens, self.is_sliding, self.window, self.rel_ext,
        )

    def _post_attn_mlp(self, attn_out: torch.Tensor, q_in: torch.Tensor, hidden_states: torch.Tensor, normed_blocks: list, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, x0_norm = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states

        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, self.post_attn_scale, same1, same2, same3,
        )
        if self.is_block_boundary:
            normed_br = unweighted_rms_norm_cast(block_residual, self.eps, dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32 if self.ar_reset_boundary else (block_residual.float() + a_f32)
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        m_h = block_ar_rmsnorm_1way(
            mlp_blocks, residual, self.mlp_res_query, self.post_attention_layernorm, self.eps, dtype
        )
        m_f32 = _MLP_POST(
            m_h, self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
            self.canon_c, self.canon_d, self.post_mlp_sconv, self.post_mlp_scale,
            x0_norm, self.x0_mlp_gate, doc_start,
            same1, same2, same3, self.gate_cap, self.up_cap,
        )
        return (residual + m_f32).to(dtype), normed_br

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, meta):
        q, k, v, rel_states, sinks, q_in = self._pre_attn(hidden_states, normed_blocks, meta)
        attn_out = self._attn_only(q, k, v, rel_states, sinks, meta)
        return self._post_attn_mlp(attn_out, q_in, hidden_states, normed_blocks, meta)

    def forward_split_ckpt(self, hidden_states: torch.Tensor, normed_blocks: list, meta):
        q, k, v, rel_states, sinks, q_in = grad_ckpt(
            self._pre_attn, hidden_states, normed_blocks, meta, use_reentrant=False
        )
        attn_out = self._attn_only(q, k, v, rel_states, sinks, meta)
        return grad_ckpt(
            self._post_attn_mlp, attn_out, q_in, hidden_states, normed_blocks, meta, use_reentrant=False
        )


class Inkling2Mini(nn.Module):
    def __init__(self, c=DEFAULT_CFG):
        super().__init__()
        self.c = dict(DEFAULT_CFG)
        self.c.update(c)
        assert int(self.c["loop_num_passes"]) == 1, "Group A mandate requires 1-pass Inkling 2 Mini (loop_num_passes == 1)"

        D = int(self.c["hidden"])
        V = int(self.c["vocab"])
        self.embed = nn.Embedding(V, D)
        self.embed_norm = nn.Parameter(torch.ones(D))

        self.use_smear = bool(self.c.get("use_smear", True))
        if self.use_smear:
            self.smear_proj = nn.Parameter(torch.zeros(1, 1, D))
            self.smear_bias = nn.Parameter(torch.full((1,), float(self.c.get("smear_bias_init", -2.0))))
            self.smear_proj._fast_gate = True
            self.smear_bias._fast_gate = True
        else:
            self.register_parameter("smear_proj", None)
            self.register_parameter("smear_bias", None)

        self.use_hydra_mem = bool(self.c.get("use_hydra_mem", False))
        self.hydra_mem = HydraLexicalMemory(self.c) if self.use_hydra_mem else None

        self.use_hydra_out = bool(self.c.get("use_hydra_out", True))
        if self.use_hydra_out:
            self.hydra_out = HydraOutMemory(self.c)
            self.hydra_gate_out = nn.Parameter(torch.full((D,), float(self.c.get("hydra_gate_init", 0.25))))
            self.hydra_gate_out._fast_gate = True
        else:
            self.hydra_out = None
            self.register_parameter("hydra_gate_out", None)

        self.layers = nn.ModuleList([Block(self.c, i) for i in range(int(self.c["layers"]))])
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)
        self.register_buffer("head_bias", torch.zeros(V, dtype=torch.float32))
        self.register_buffer("id_inv_tau", torch.ones(V, dtype=torch.float32))
        self.surface_rows = None
        self.head_surface_rows = None
        self.drop_p = 0.0

    def set_surface_rows(self, rows, dual_head: bool = False):
        if rows is None:
            self.surface_rows = None
            self.head_surface_rows = None
        else:
            import lexical as LEX
            r_dev = rows.to(device=self.embed.weight.device, dtype=torch.long)
            self.surface_rows = r_dev
            LEX.zero_non_owner_(self.embed.weight, r_dev)
            if dual_head:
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
        pass

    @torch.no_grad()
    def prepare_bf16_eval(self):
        """Pre-cast pure-BF16-GEMM trunk weights once at CUDA `load()`, keeping `rel_proj.weight` in exact FP32."""
        if self.hydra_mem is not None:
            self.hydra_mem.proj.weight.data = self.hydra_mem.proj.weight.data.to(torch.bfloat16)
        if self.hydra_out is not None:
            self.hydra_out.ngram_proj.weight.data = self.hydra_out.ngram_proj.weight.data.to(torch.bfloat16)
        for blk in self.layers:
            if blk.holo_projs is not None:
                for hp in blk.holo_projs:
                    hp.weight.data = hp.weight.data.to(torch.bfloat16)
            for lin in (
                blk.q_proj, blk.k_proj, blk.v_proj, blk.o_gate_proj, blk.o_proj,
                blk.sink_proj, blk.rel_linear, blk.gate_proj, blk.up_proj, blk.down_proj,
            ):
                lin.weight.data = lin.weight.data.to(torch.bfloat16)
            if not blk.is_sliding:
                blk.k_sconv_proj.weight.data = blk.k_sconv_proj.weight.data.to(torch.bfloat16)
                blk.v_sconv_proj.weight.data = blk.v_sconv_proj.weight.data.to(torch.bfloat16)

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(int(seed))

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device, dtype=torch.float32)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = int(self.c["hidden"])
        sconv_std = float(self.c.get("sconv_init_std", 0.02))
        down_r = float(self.c.get("down_r", 1.0))
        pa_s0 = float(self.c.get("attn_subscale_init", 2.0))
        pm_s0 = float(self.c.get("mlp_subscale_init", 0.5))
        sm_b0 = float(self.c.get("smear_bias_init", -2.0))
        ho_g0 = float(self.c.get("hydra_gate_init", 0.25))

        z = tn(self.embed.weight.shape)
        emb_denom = math.sqrt(float(D)) if bool(self.c.get("emb_sqrtD", True)) else float(D)
        self.embed.weight.copy_(z / emb_denom)
        z_head = tn(self.lm_head.weight.shape) if bool(self.c.get("indep_head", True)) else z
        self.lm_head.weight.copy_(z_head / math.sqrt(float(D)))

        self.embed_norm.fill_(1.0)
        if self.use_smear and self.smear_proj is not None:
            self.smear_proj.zero_()
            self.smear_bias.fill_(sm_b0)
        if self.hydra_mem is not None:
            hm = self.hydra_mem
            cat_d = hm.proj.weight.shape[1]
            for tbl in hm.tables:
                tbl.weight.copy_(tn(tbl.weight.shape) / float(cat_d))
            hm.norm.fill_(1.0)
            hm.proj.weight.copy_(tn(hm.proj.weight.shape) / math.sqrt(float(cat_d)))
            if hm.scale is not None:
                hm.scale.zero_()
        if self.hydra_out is not None:
            ho = self.hydra_out
            for tbl in ho.tables:
                tbl.weight.copy_(tn(tbl.weight.shape) * 0.02)
            ho.ngram_proj.weight.copy_(tn(ho.ngram_proj.weight.shape) * 0.02)
            self.hydra_gate_out.fill_(ho_g0)

        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        self.head_bias.zero_()
        self.id_inv_tau.fill_(1.0)

        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(float(m.weight.shape[1])))
            if blk.holo_projs is not None:
                for hp in blk.holo_projs:
                    hp.weight.mul_(0.5)
                blk.holo_gate.zero_()
            if blk.x0_mlp_gate is not None:
                blk.x0_mlp_gate.zero_()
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
            if blk.canon_a is not None:
                blk.canon_a.zero_()
                blk.canon_c.zero_()
            if blk.canon_d is not None:
                blk.canon_d.zero_()
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_scale.fill_(1.0)
            blk.rel_scale.fill_(1.0)
            blk.post_attn_sconv.copy_(tn(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn(blk.post_mlp_sconv.shape) * sconv_std)
            if blk.post_attn_scale is not None:
                blk.post_attn_scale.fill_(pa_s0)
            if blk.post_mlp_scale is not None:
                blk.post_mlp_scale.fill_(pm_s0)

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        non_emb = total - emb - head
        return dict(
            total_params=total,
            active_params=total,
            logical_params=total,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
        )

    def get_visit_windows(self) -> list:
        """Attention window schedule across all layers (for `StageLoader` exact attention-area cost)."""
        return [blk.window if blk.is_sliding else -1 for blk in self.layers]

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes: int = None):
        """ids [N] -> final-normed hidden states [N, D] in bf16 (CUDA / CPU BF16 test) or fp32 (CPU default)."""
        N = ids.numel()
        D = int(self.c["hidden"])
        eps = float(self.c["eps"])
        use_bf16 = ids.is_cuda or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1"
        dt = torch.bfloat16 if use_bf16 else torch.float32
        if N == 0:
            return torch.empty((0, D), dtype=dt, device=ids.device)

        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, N, int(self.c["log_scaling_n_floor"]), float(self.c["log_scaling_alpha"])
        )

        raw = self.embed_tokens(ids)
        if self.training and self.drop_p > 0.0:
            raw = F.dropout(raw, p=self.drop_p, training=True)
        hidden_states = rms_norm_cast(raw, self.embed_norm, eps, dt)
        if self.use_smear and self.smear_proj is not None and N > 1:
            hidden_states = _SMEAR(
                hidden_states,
                self.smear_proj,
                self.smear_bias,
                doc_start,
                ids,
                int(self.c.get("bos_id", BOS_ID)),
                int(self.c.get("eos_id", EOS_ID)),
                float(self.c.get("smear_max", 0.20)),
                eps,
            )

        x0_norm = (
            unweighted_rms_norm_cast(hidden_states, eps, dt)
            if bool(self.c.get("use_x0_mlp", True))
            else None
        )

        normed_blocks = []
        b0 = self.layers[0] if len(self.layers) > 0 else None
        if b0 is not None and b0.holo_projs is not None:
            hb = holo_ema_bank(hidden_states, doc_start, doc_end, cu_seqlens)
            w_holo = torch.cat([p.weight.to(dt) for p in b0.holo_projs], dim=1)
            hp = F.linear(hb.to(dt), w_holo)
            normed_blocks.append(unweighted_rms_norm_cast(hp, eps, dt))
            hidden_states = (hidden_states.float() + b0.holo_gate.float() * hp.float()).to(dt)
        elif self.hydra_mem is not None:
            h_mem = self.hydra_mem(ids, doc_start, dt)
            if self.hydra_mem.source0:
                normed_blocks.append(h_mem)
            else:
                hidden_states = (hidden_states.float() + h_mem.float()).to(dt)

        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, x0_norm)

        use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_loop", False))
        use_split_ckpt = use_ckpt and bool(self.c.get("split_ckpt_loop", False))
        loop_s = int(self.c.get("loop_start", 3))
        loop_e = int(self.c.get("loop_end", 9))

        for li, blk in enumerate(self.layers):
            in_ckpt_band = loop_s <= li < loop_e
            if use_split_ckpt and in_ckpt_band:
                new_h, nbr = blk.forward_split_ckpt(hidden_states, normed_blocks, meta)
            elif use_ckpt and in_ckpt_band:
                new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, meta, use_reentrant=False)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        h_out = block_ar_rmsnorm_1way(normed_blocks, hidden_states, self.final_input_query, self.norm, eps, dt)
        if self.hydra_out is not None and self.hydra_gate_out is not None:
            hm_f32 = self.hydra_out(ids, doc_start, dt)
            h_out = (h_out.float() + hm_f32 * self.hydra_gate_out.float()).to(dt)
        return h_out


# Backward-compatible alias
Inkling2MoE = Inkling2Mini


# --------------------------------------------------------------------------------------------- Spec 8.2 Scoring Runner
class _strict_fp32_mm:
    """Disable TF32 during scoring FP32 GEMMs so `<eos>` mutations in `causal_check` never suffer tile-reduction drift."""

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

    def __init__(self, model: Inkling2Mini, tok, device, context: int = 32768, num_passes: int = None):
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
        V = int(self.model.c["vocab"])
        if N == 0:
            return torch.empty((B, 0, V), dtype=torch.float32, device=self.device)
        ids_flat = ids.reshape(-1)
        with _strict_fp32_mm():
            cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
            h = self.model.hidden(ids_flat, cu, mx, num_passes=self.num_passes)
            wh = self.model.lm_head.weight.float()
            hb = self.model.head_bias.float()
            sc_mode = str(self.model.c.get("logit_softcap_mode", "none")).strip().lower()
            cap = float(self.model.c.get("softcap", 30.0))
            has_hb = bool((hb.abs().max() > 0).item())
            id_tau = self.model.id_inv_tau
            use_id_tau = (
                bool(self.model.c.get("use_id_inv_tau", True))
                and id_tau is not None
                and id_tau.numel() == V
                and bool(((id_tau - 1.0).abs().max() > 1e-7).item())
            )
            post_tau = id_tau.float().index_select(0, ids_flat).unsqueeze(-1) if use_id_tau else None

            out = torch.empty((N, V), dtype=torch.float32, device=self.device)
            for a in range(0, N, 4096):
                b = min(a + 4096, N)
                if sc_mode in ("none", "0", "off", "false", ""):
                    if has_hb:
                        torch.addmm(hb, h[a:b].float(), wh.t(), out=out[a:b])
                    else:
                        torch.mm(h[a:b].float(), wh.t(), out=out[a:b])
                else:
                    torch.mm(h[a:b].float(), wh.t(), out=out[a:b])
                    out[a:b].copy_(apply_logit_softcap(out[a:b], sc_mode, cap))
                    if has_hb:
                        out[a:b].add_(hb)
                if post_tau is not None:
                    out[a:b].mul_(post_tau[a:b])
        return out.view(B, T, V)


@torch.inference_mode(False)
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
        model = Inkling2Mini(cfg)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev, weights_only=True)
    model.load_state_dict(sd, strict=True, assign=True)
    for mod in model.modules():
        for b_name, buf in list(mod.named_buffers(recurse=False)):
            if buf is not None and buf.is_meta:
                fill_v = 1.0 if b_name == "id_inv_tau" else 0.0
                mod._buffers[b_name] = torch.full(buf.shape, fill_v, dtype=buf.dtype, device=dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if dev.type == "cuda":
        ok_cs, _ = verify_cuda_custom_ops(dev)
        set_fused_canon_swiglu(ok_cs)
        model.prepare_bf16_eval()
    return _M(model, tok, dev, context=max(32768, int(cfg.get("seq_len", 32768))))
